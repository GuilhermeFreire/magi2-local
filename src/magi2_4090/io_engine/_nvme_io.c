#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

/*
 * High-throughput, memory-safe multi-drive O_DIRECT async NVMe reader for MAGI-2.
 * - Uses native Linux io_uring (1 MiB chunks, QD=16-32 per drive) directly into
 *   4 KiB-aligned CUDA pinned host buffers (zero OS page-cache pollution).
 * - Handles EINTR, partial io_uring_enter submissions, short reads / EOF, and
 *   drains all in-flight kernel SQEs on error before releasing buffers.
 * - Enforces bounded job/queue occupancy (no wrap-around overwrites) and unsigned
 *   64-bit queue indices.
 * - Automatically falls back to an 8-thread-per-drive O_DIRECT pread pool if
 *   io_uring_setup is blocked (e.g., restricted container/seccomp).
 */

#define MAX_DRIVES 8
#define MAX_JOBS   256
#define MAX_CHUNK_BYTES (256ULL << 20)
#define PREAD_THREADS_PER_DRIVE 8

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

typedef struct {
    int ring_fd;
    unsigned *sq_head, *sq_tail, *sq_mask, *sq_array;
    struct io_uring_sqe *sqes;
    unsigned *cq_head, *cq_tail, *cq_mask;
    struct io_uring_cqe *cqes;
    void *sq_ptr, *cq_ptr;
    size_t sq_sz, cq_sz, sqes_sz;
    unsigned entries;
} RawRing;

static int raw_ring_init(RawRing *r, unsigned entries) {
    memset(r, 0, sizeof(*r));
    r->ring_fd = -1;
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    r->ring_fd = sys_io_uring_setup(entries, &p);
    if (r->ring_fd < 0) return -errno;
    r->entries = p.sq_entries;
    r->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    r->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (r->cq_sz > r->sq_sz) r->sq_sz = r->cq_sz;
        r->cq_sz = r->sq_sz;
    }
    r->sq_ptr = mmap(NULL, r->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     r->ring_fd, IORING_OFF_SQ_RING);
    if (r->sq_ptr == MAP_FAILED) { close(r->ring_fd); r->ring_fd = -1; return -errno; }
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        r->cq_ptr = r->sq_ptr;
    } else {
        r->cq_ptr = mmap(NULL, r->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         r->ring_fd, IORING_OFF_CQ_RING);
        if (r->cq_ptr == MAP_FAILED) {
            munmap(r->sq_ptr, r->sq_sz);
            close(r->ring_fd);
            r->ring_fd = -1;
            return -errno;
        }
    }
    r->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(NULL, r->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   r->ring_fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) {
        if (r->cq_ptr != r->sq_ptr) munmap(r->cq_ptr, r->cq_sz);
        munmap(r->sq_ptr, r->sq_sz);
        close(r->ring_fd);
        r->ring_fd = -1;
        return -errno;
    }
    r->sq_head = (unsigned *)((char *)r->sq_ptr + p.sq_off.head);
    r->sq_tail = (unsigned *)((char *)r->sq_ptr + p.sq_off.tail);
    r->sq_mask = (unsigned *)((char *)r->sq_ptr + p.sq_off.ring_mask);
    r->sq_array = (unsigned *)((char *)r->sq_ptr + p.sq_off.array);

    r->cq_head = (unsigned *)((char *)r->cq_ptr + p.cq_off.head);
    r->cq_tail = (unsigned *)((char *)r->cq_ptr + p.cq_off.tail);
    r->cq_mask = (unsigned *)((char *)r->cq_ptr + p.cq_off.ring_mask);
    r->cqes = (struct io_uring_cqe *)((char *)r->cq_ptr + p.cq_off.cqes);
    return 0;
}

static void raw_ring_destroy(RawRing *r) {
    if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqes_sz);
    if (r->cq_ptr && r->cq_ptr != r->sq_ptr && r->cq_ptr != MAP_FAILED) munmap(r->cq_ptr, r->cq_sz);
    if (r->sq_ptr && r->sq_ptr != MAP_FAILED) munmap(r->sq_ptr, r->sq_sz);
    if (r->ring_fd >= 0) close(r->ring_fd);
    r->ring_fd = -1;
}

typedef struct {
    uint64_t job_id;
    int fd;
    uint64_t file_offset;
    uint8_t *dst;
    size_t nbytes;
    int in_use;
    int done;
    int status;
} IOJob;

typedef struct DriveWorker {
    int drive_idx;
    int use_uring;
    int qd;
    size_t chunk_bytes;
    RawRing ring;

    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    int shutdown;
    int thread_started;

    /* Bounded FIFO ring queue of pending jobs for this drive */
    IOJob *queue[MAX_JOBS];
    uint64_t q_head;
    uint64_t q_tail;

    pthread_t dispatcher_thread;
} DriveWorker;

typedef struct NVMeEngine {
    int num_drives;
    int use_uring;
    DriveWorker drives[MAX_DRIVES];

    pthread_mutex_t job_mu;
    uint64_t next_job_id;
    IOJob job_slots[MAX_JOBS];
} NVMeEngine;

typedef struct {
    size_t off;
    size_t len;
    size_t done;
} ChunkState;

static int execute_job_uring(DriveWorker *w, IOJob *job) {
    size_t chunk = w->chunk_bytes;
    size_t total = job->nbytes;
    if (total == 0 || chunk == 0) return -EINVAL;
    size_t nchunks = (total - 1) / chunk + 1;

    ChunkState *chunks = (ChunkState *)calloc(nchunks, sizeof(ChunkState));
    /* Queue capacity allows up to 4x retries on short reads */
    size_t q_cap = nchunks * 4 + 16;
    size_t *issue_q = (size_t *)malloc(q_cap * sizeof(size_t));
    if (!chunks || !issue_q) {
        free(chunks);
        free(issue_q);
        return -ENOMEM;
    }

    for (size_t i = 0; i < nchunks; i++) {
        size_t off = i * chunk;
        size_t len = total - off;
        if (len > chunk) len = chunk;
        chunks[i].off = off;
        chunks[i].len = len;
        chunks[i].done = 0;
        issue_q[i] = i;
    }

    size_t iq_head = 0, iq_tail = nchunks;
    size_t completed = 0;
    size_t inflight = 0;       /* SQEs queued/submitted not yet reaped via CQE */
    unsigned unsubmitted = 0;  /* SQEs written to SQ ring not yet accepted by kernel */
    int err = 0;

    while (completed < nchunks) {
        if (err == 0) {
            while (inflight < (size_t)w->qd && iq_head < iq_tail) {
                unsigned sq_head = __atomic_load_n(w->ring.sq_head, __ATOMIC_ACQUIRE);
                unsigned sq_tail = *w->ring.sq_tail;
                if ((sq_tail - sq_head) >= w->ring.entries) {
                    break;
                }
                size_t ci = issue_q[iq_head++];
                size_t off_in_job = chunks[ci].off + chunks[ci].done;
                size_t rem = chunks[ci].len - chunks[ci].done;

                unsigned idx = sq_tail & *w->ring.sq_mask;
                struct io_uring_sqe *sqe = &w->ring.sqes[idx];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode = IORING_OP_READ;
                sqe->fd = job->fd;
                sqe->off = job->file_offset + off_in_job;
                sqe->addr = (uint64_t)(uintptr_t)(job->dst + off_in_job);
                sqe->len = (uint32_t)rem;
                sqe->user_data = (uint64_t)ci;
                w->ring.sq_array[idx] = idx;
                __atomic_store_n(w->ring.sq_tail, sq_tail + 1, __ATOMIC_RELEASE);
                inflight++;
                unsubmitted++;
            }
        }

        if (err != 0 && inflight == 0) {
            break;
        }

        unsigned min_comp = (inflight > 0) ? 1u : 0u;
        unsigned enter_flags = (min_comp > 0) ? IORING_ENTER_GETEVENTS : 0u;
        int ret = sys_io_uring_enter(w->ring.ring_fd, unsubmitted, min_comp, enter_flags);
        if (ret < 0) {
            if (errno == EINTR) {
                /* Keep unsubmitted intact so SQEs are submitted on retry without deadlocking */
                continue;
            }
            if (err == 0) err = -errno;
            /* Unsubmitted SQEs were not accepted by the kernel; roll them back from inflight */
            if (inflight >= unsubmitted) {
                inflight -= unsubmitted;
            } else {
                inflight = 0;
            }
            /* Rewind sq_tail by unsubmitted so ring stays consistent */
            unsigned cur_tail = *w->ring.sq_tail;
            __atomic_store_n(w->ring.sq_tail, cur_tail - unsubmitted, __ATOMIC_RELEASE);
            unsubmitted = 0;
            if (inflight == 0) {
                break;
            }
            /* Drain remaining already-submitted kernel CQEs before returning so DMA cannot UAF */
            continue;
        }

        if ((unsigned)ret <= unsubmitted) {
            unsubmitted -= (unsigned)ret;
        } else {
            unsubmitted = 0;
        }

        unsigned c_head = *w->ring.cq_head;
        unsigned c_tail = __atomic_load_n(w->ring.cq_tail, __ATOMIC_ACQUIRE);
        while (c_head != c_tail) {
            struct io_uring_cqe *cqe = &w->ring.cqes[c_head & *w->ring.cq_mask];
            size_t ci = (size_t)cqe->user_data;
            if (inflight > 0) inflight--;

            if (cqe->res < 0) {
                if (err == 0) err = cqe->res;
            } else if (cqe->res == 0) {
                /* Unexpected EOF on fixed-size O_DIRECT shard */
                if (err == 0) err = -EIO;
            } else if (ci < nchunks) {
                chunks[ci].done += (size_t)cqe->res;
                if (chunks[ci].done >= chunks[ci].len) {
                    completed++;
                } else if (err == 0) {
                    /* Short read: O_DIRECT requires 4096-byte alignment to resubmit remainder */
                    if ((chunks[ci].done & 4095ULL) != 0 || iq_tail >= q_cap) {
                        err = -EIO;
                    } else {
                        issue_q[iq_tail++] = ci;
                    }
                }
            } else if (err == 0) {
                err = -EIO;
            }
            c_head++;
        }
        __atomic_store_n(w->ring.cq_head, c_head, __ATOMIC_RELEASE);
    }

    free(chunks);
    free(issue_q);
    return err;
}

typedef struct {
    IOJob *job;
    size_t chunk_bytes;
    int tid;
    int nthreads;
    int err;
} PreadSubTask;

static void *pread_sub_worker(void *arg) {
    PreadSubTask *t = (PreadSubTask *)arg;
    IOJob *job = t->job;
    size_t chunk = t->chunk_bytes;
    size_t nchunks = (job->nbytes - 1) / chunk + 1;
    for (size_t c = (size_t)t->tid; c < nchunks; c += (size_t)t->nthreads) {
        size_t off_in_job = c * chunk;
        size_t len = job->nbytes - off_in_job;
        if (len > chunk) len = chunk;
        size_t got = 0;
        while (got < len) {
            ssize_t n = pread(job->fd, job->dst + off_in_job + got, len - got,
                              (off_t)(job->file_offset + off_in_job + got));
            if (n < 0) {
                if (errno == EINTR) continue;
                t->err = -errno;
                return NULL;
            }
            if (n == 0) {
                t->err = -EIO;
                return NULL;
            }
            got += (size_t)n;
        }
    }
    return NULL;
}

static int execute_job_pread(DriveWorker *w, IOJob *job) {
    if (job->nbytes == 0) return -EINVAL;
    size_t chunk = 4ULL << 20; /* 4 MiB optimal for pread O_DIRECT */
    if (w->chunk_bytes > chunk) chunk = w->chunk_bytes;
    pthread_t th[PREAD_THREADS_PER_DRIVE];
    int created[PREAD_THREADS_PER_DRIVE];
    PreadSubTask tasks[PREAD_THREADS_PER_DRIVE];
    int err = 0;

    for (int i = 0; i < PREAD_THREADS_PER_DRIVE; i++) {
        created[i] = 0;
        tasks[i] = (PreadSubTask){job, chunk, i, PREAD_THREADS_PER_DRIVE, 0};
        int rc = pthread_create(&th[i], NULL, pread_sub_worker, &tasks[i]);
        if (rc == 0) {
            created[i] = 1;
        } else if (err == 0) {
            err = -rc;
        }
    }
    for (int i = 0; i < PREAD_THREADS_PER_DRIVE; i++) {
        if (created[i]) {
            pthread_join(th[i], NULL);
            if (tasks[i].err != 0 && err == 0) err = tasks[i].err;
        }
    }
    return err;
}

static void *drive_dispatcher_main(void *arg) {
    DriveWorker *w = (DriveWorker *)arg;
    for (;;) {
        pthread_mutex_lock(&w->mu);
        while (w->q_head == w->q_tail && !w->shutdown) {
            pthread_cond_wait(&w->cv_work, &w->mu);
        }
        if (w->shutdown) {
            /* Cancel any queued unstarted jobs so waiters never hang */
            while (w->q_head != w->q_tail) {
                IOJob *pending = w->queue[w->q_head % MAX_JOBS];
                w->q_head++;
                pending->status = -ECANCELED;
                __atomic_store_n(&pending->done, 1, __ATOMIC_RELEASE);
            }
            pthread_cond_broadcast(&w->cv_done);
            pthread_mutex_unlock(&w->mu);
            break;
        }
        IOJob *job = w->queue[w->q_head % MAX_JOBS];
        w->q_head++;
        pthread_mutex_unlock(&w->mu);

        int status = w->use_uring ? execute_job_uring(w, job) : execute_job_pread(w, job);

        pthread_mutex_lock(&w->mu);
        job->status = status;
        __atomic_store_n(&job->done, 1, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&w->cv_done);
        pthread_mutex_unlock(&w->mu);
    }
    return NULL;
}

/* ---- Exported C API ---- */

void nvme_engine_destroy(NVMeEngine *eng);

NVMeEngine *nvme_engine_create(int num_drives, int qd_per_drive, size_t chunk_bytes, int prefer_uring) {
    if (num_drives < 1 || num_drives > MAX_DRIVES) return NULL;
    if (qd_per_drive < 4) qd_per_drive = 16;
    if (qd_per_drive > 128) qd_per_drive = 128;
    if (chunk_bytes == 0) chunk_bytes = 1ULL << 20; /* 1 MiB optimal for io_uring */
    if ((chunk_bytes & 4095ULL) != 0 || chunk_bytes > MAX_CHUNK_BYTES) return NULL;

    NVMeEngine *eng = (NVMeEngine *)calloc(1, sizeof(NVMeEngine));
    if (!eng) return NULL;
    eng->num_drives = num_drives;
    eng->next_job_id = 1;
    pthread_mutex_init(&eng->job_mu, NULL);

    /* Probe io_uring availability once */
    int can_uring = 0;
    if (prefer_uring) {
        RawRing probe;
        if (raw_ring_init(&probe, 64) == 0) {
            can_uring = 1;
            raw_ring_destroy(&probe);
        }
    }

    int all_uring = can_uring;
    for (int d = 0; d < num_drives; d++) {
        DriveWorker *w = &eng->drives[d];
        w->drive_idx = d;
        w->use_uring = can_uring;
        w->qd = qd_per_drive;
        w->chunk_bytes = chunk_bytes;
        w->ring.ring_fd = -1;
        pthread_mutex_init(&w->mu, NULL);
        pthread_cond_init(&w->cv_work, NULL);
        pthread_cond_init(&w->cv_done, NULL);

        if (can_uring) {
            unsigned entries = (unsigned)(qd_per_drive * 2);
            if (entries < 64) entries = 64;
            if (raw_ring_init(&w->ring, entries) != 0) {
                w->use_uring = 0;
                all_uring = 0;
            }
        }
        int rc = pthread_create(&w->dispatcher_thread, NULL, drive_dispatcher_main, w);
        if (rc != 0) {
            eng->num_drives = d;
            if (w->use_uring) raw_ring_destroy(&w->ring);
            pthread_mutex_destroy(&w->mu);
            pthread_cond_destroy(&w->cv_work);
            pthread_cond_destroy(&w->cv_done);
            nvme_engine_destroy(eng);
            return NULL;
        }
        w->thread_started = 1;
    }
    eng->use_uring = all_uring;
    return eng;
}

int nvme_engine_using_uring(NVMeEngine *eng) {
    return eng ? eng->use_uring : 0;
}

int nvme_open_odirect(const char *path) {
    if (!path) return -EINVAL;
    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) return -errno;
    return fd;
}

int nvme_close_fd(int fd) {
    if (fd >= 0) return close(fd);
    return 0;
}

uint64_t nvme_submit_read(NVMeEngine *eng, int drive_idx, int fd,
                          uint64_t file_offset, void *dst_ptr, size_t nbytes) {
    if (!eng || drive_idx < 0 || drive_idx >= eng->num_drives || fd < 0) return 0;
    if (dst_ptr == NULL || nbytes == 0) return 0;
    if (((uintptr_t)dst_ptr & 4095ULL) != 0 || (file_offset & 4095ULL) != 0 || (nbytes & 4095ULL) != 0) {
        fprintf(stderr, "nvme_submit_read: O_DIRECT requires 4096-byte alignment (ptr=%p off=%llu len=%zu)\n",
                dst_ptr, (unsigned long long)file_offset, nbytes);
        return 0;
    }
    if (file_offset > UINT64_MAX - nbytes) return 0;

    pthread_mutex_lock(&eng->job_mu);
    uint64_t id = eng->next_job_id;
    IOJob *slot = &eng->job_slots[id % MAX_JOBS];
    if (slot->in_use) {
        pthread_mutex_unlock(&eng->job_mu);
        fprintf(stderr, "nvme_submit_read: job slot %llu still in use (exceeded MAX_JOBS=%d)\n",
                (unsigned long long)(id % MAX_JOBS), MAX_JOBS);
        return 0;
    }
    eng->next_job_id++;
    slot->job_id = id;
    slot->fd = fd;
    slot->file_offset = file_offset;
    slot->dst = (uint8_t *)dst_ptr;
    slot->nbytes = nbytes;
    slot->status = 0;
    slot->in_use = 1;
    __atomic_store_n(&slot->done, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&eng->job_mu);

    DriveWorker *w = &eng->drives[drive_idx];
    pthread_mutex_lock(&w->mu);
    if (w->shutdown || (w->q_tail - w->q_head) >= MAX_JOBS) {
        pthread_mutex_unlock(&w->mu);
        pthread_mutex_lock(&eng->job_mu);
        slot->in_use = 0;
        pthread_mutex_unlock(&eng->job_mu);
        return 0;
    }
    w->queue[w->q_tail % MAX_JOBS] = slot;
    w->q_tail++;
    pthread_cond_signal(&w->cv_work);
    pthread_mutex_unlock(&w->mu);
    return id;
}

int nvme_wait(NVMeEngine *eng, int drive_idx, uint64_t job_id) {
    if (!eng || job_id == 0 || drive_idx < 0 || drive_idx >= eng->num_drives) return -EINVAL;
    IOJob *slot = &eng->job_slots[job_id % MAX_JOBS];
    DriveWorker *w = &eng->drives[drive_idx];

    pthread_mutex_lock(&w->mu);
    if (slot->job_id != job_id) {
        pthread_mutex_unlock(&w->mu);
        return -EINVAL;
    }
    while (!__atomic_load_n(&slot->done, __ATOMIC_ACQUIRE)) {
        pthread_cond_wait(&w->cv_done, &w->mu);
    }
    int status = slot->status;
    pthread_mutex_unlock(&w->mu);

    pthread_mutex_lock(&eng->job_mu);
    if (slot->job_id == job_id) {
        slot->in_use = 0;
    }
    pthread_mutex_unlock(&eng->job_mu);
    return status;
}

int nvme_is_done(NVMeEngine *eng, uint64_t job_id) {
    if (!eng || job_id == 0) return 1;
    IOJob *slot = &eng->job_slots[job_id % MAX_JOBS];
    if (slot->job_id != job_id) return 1;
    return __atomic_load_n(&slot->done, __ATOMIC_ACQUIRE);
}

void nvme_engine_destroy(NVMeEngine *eng) {
    if (!eng) return;
    for (int d = 0; d < eng->num_drives; d++) {
        DriveWorker *w = &eng->drives[d];
        pthread_mutex_lock(&w->mu);
        w->shutdown = 1;
        pthread_cond_broadcast(&w->cv_work);
        pthread_mutex_unlock(&w->mu);
        if (w->thread_started) {
            pthread_join(w->dispatcher_thread, NULL);
            w->thread_started = 0;
        }
        if (w->use_uring) raw_ring_destroy(&w->ring);
        pthread_mutex_destroy(&w->mu);
        pthread_cond_destroy(&w->cv_work);
        pthread_cond_destroy(&w->cv_done);
    }
    pthread_mutex_destroy(&eng->job_mu);
    free(eng);
}
