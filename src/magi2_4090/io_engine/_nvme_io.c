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
 * High-throughput multi-drive O_DIRECT async NVMe reader for MAGI-2 weight streaming.
 * - Uses native Linux io_uring (1 MiB chunks, QD=16-32 per drive) directly into
 *   4 KiB-aligned CUDA pinned host buffers (zero OS page-cache pollution).
 * - Automatically falls back to an 8-thread-per-drive O_DIRECT pread pool if
 *   io_uring_setup is blocked (e.g., restricted container/seccomp).
 * - Supports 1 or N independent NVMe drives concurrently.
 */

#define MAX_DRIVES 8
#define MAX_JOBS   256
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
    r->entries = entries;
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

    /* Ring queue of pending jobs for this drive */
    IOJob *queue[MAX_JOBS];
    int q_head;
    int q_tail;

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

static int execute_job_uring(DriveWorker *w, IOJob *job) {
    size_t chunk = w->chunk_bytes;
    size_t total = job->nbytes;
    size_t nchunks = (total + chunk - 1) / chunk;
    size_t submitted = 0, completed = 0;
    int err = 0;

    while (completed < nchunks) {
        unsigned to_submit = 0;
        while ((submitted - completed) < (size_t)w->qd && submitted < nchunks) {
            size_t off_in_job = submitted * chunk;
            size_t len = total - off_in_job;
            if (len > chunk) len = chunk;

            unsigned tail = *w->ring.sq_tail;
            unsigned idx = tail & *w->ring.sq_mask;
            struct io_uring_sqe *sqe = &w->ring.sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = job->fd;
            sqe->off = job->file_offset + off_in_job;
            sqe->addr = (uint64_t)(uintptr_t)(job->dst + off_in_job);
            sqe->len = (uint32_t)len;
            sqe->user_data = submitted;
            w->ring.sq_array[idx] = idx;
            __atomic_store_n(w->ring.sq_tail, tail + 1, __ATOMIC_RELEASE);
            submitted++;
            to_submit++;
        }
        int ret = sys_io_uring_enter(w->ring.ring_fd, to_submit, 1, IORING_ENTER_GETEVENTS);
        if (ret < 0) {
            if (errno == EINTR) continue;
            err = -errno;
            break;
        }
        unsigned head = *w->ring.cq_head;
        unsigned tail = __atomic_load_n(w->ring.cq_tail, __ATOMIC_ACQUIRE);
        while (head != tail) {
            struct io_uring_cqe *cqe = &w->ring.cqes[head & *w->ring.cq_mask];
            if (cqe->res < 0 && err == 0) {
                err = cqe->res;
            }
            completed++;
            head++;
        }
        __atomic_store_n(w->ring.cq_head, head, __ATOMIC_RELEASE);
    }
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
    size_t nchunks = (job->nbytes + chunk - 1) / chunk;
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
    size_t chunk = 4ULL << 20; /* 4 MiB optimal for pread O_DIRECT */
    if (w->chunk_bytes > chunk) chunk = w->chunk_bytes;
    pthread_t th[PREAD_THREADS_PER_DRIVE];
    PreadSubTask tasks[PREAD_THREADS_PER_DRIVE];
    for (int i = 0; i < PREAD_THREADS_PER_DRIVE; i++) {
        tasks[i] = (PreadSubTask){job, chunk, i, PREAD_THREADS_PER_DRIVE, 0};
        pthread_create(&th[i], NULL, pread_sub_worker, &tasks[i]);
    }
    int err = 0;
    for (int i = 0; i < PREAD_THREADS_PER_DRIVE; i++) {
        pthread_join(th[i], NULL);
        if (tasks[i].err != 0 && err == 0) err = tasks[i].err;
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
        if (w->shutdown && w->q_head == w->q_tail) {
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

NVMeEngine *nvme_engine_create(int num_drives, int qd_per_drive, size_t chunk_bytes, int prefer_uring) {
    if (num_drives < 1 || num_drives > MAX_DRIVES) return NULL;
    if (qd_per_drive < 4) qd_per_drive = 16;
    if (chunk_bytes == 0) chunk_bytes = 1ULL << 20; /* 1 MiB optimal for io_uring */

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
    eng->use_uring = can_uring;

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
            }
        }
        pthread_create(&w->dispatcher_thread, NULL, drive_dispatcher_main, w);
    }
    return eng;
}

int nvme_engine_using_uring(NVMeEngine *eng) {
    return eng ? eng->use_uring : 0;
}

int nvme_open_odirect(const char *path) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return -errno;
    return fd;
}

int nvme_close_fd(int fd) {
    if (fd >= 0) return close(fd);
    return 0;
}

uint64_t nvme_submit_read(NVMeEngine *eng, int drive_idx, int fd,
                          uint64_t file_offset, void *dst_ptr, size_t nbytes) {
    if (!eng || drive_idx < 0 || drive_idx >= eng->num_drives) return 0;
    if (((uintptr_t)dst_ptr & 4095ULL) != 0 || (file_offset & 4095ULL) != 0 || (nbytes & 4095ULL) != 0) {
        fprintf(stderr, "nvme_submit_read: O_DIRECT requires 4096-byte alignment (ptr=%p off=%llu len=%zu)\n",
                dst_ptr, (unsigned long long)file_offset, nbytes);
        return 0;
    }

    pthread_mutex_lock(&eng->job_mu);
    uint64_t id = eng->next_job_id++;
    IOJob *slot = &eng->job_slots[id % MAX_JOBS];
    slot->job_id = id;
    slot->fd = fd;
    slot->file_offset = file_offset;
    slot->dst = (uint8_t *)dst_ptr;
    slot->nbytes = nbytes;
    slot->status = 0;
    __atomic_store_n(&slot->done, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&eng->job_mu);

    DriveWorker *w = &eng->drives[drive_idx];
    pthread_mutex_lock(&w->mu);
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
    while (!__atomic_load_n(&slot->done, __ATOMIC_ACQUIRE)) {
        pthread_cond_wait(&w->cv_done, &w->mu);
    }
    int status = slot->status;
    pthread_mutex_unlock(&w->mu);
    return status;
}

int nvme_is_done(NVMeEngine *eng, uint64_t job_id) {
    if (!eng || job_id == 0) return 1;
    IOJob *slot = &eng->job_slots[job_id % MAX_JOBS];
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
        pthread_join(w->dispatcher_thread, NULL);
        if (w->use_uring) raw_ring_destroy(&w->ring);
        pthread_mutex_destroy(&w->mu);
        pthread_cond_destroy(&w->cv_work);
        pthread_cond_destroy(&w->cv_done);
    }
    pthread_mutex_destroy(&eng->job_mu);
    free(eng);
}
