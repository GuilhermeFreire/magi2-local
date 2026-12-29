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
#include <time.h>
#include <unistd.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int sys_io_uring_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

/* Minimal raw io_uring reader (O_DIRECT, 4KiB aligned buffers) */
typedef struct {
    int ring_fd;
    unsigned *sq_head;
    unsigned *sq_tail;
    unsigned *sq_mask;
    unsigned *sq_array;
    struct io_uring_sqe *sqes;
    unsigned *cq_head;
    unsigned *cq_tail;
    unsigned *cq_mask;
    struct io_uring_cqe *cqes;
    void *sq_ptr;
    size_t sq_sz;
    void *cq_ptr;
    size_t cq_sz;
    size_t sqes_sz;
    unsigned entries;
} RawRing;

static int ring_init(RawRing *r, unsigned entries) {
    memset(r, 0, sizeof(*r));
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    r->ring_fd = sys_io_uring_setup(entries, &p);
    if (r->ring_fd < 0) {
        perror("io_uring_setup");
        return -1;
    }
    r->entries = entries;
    r->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    r->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (r->cq_sz > r->sq_sz) r->sq_sz = r->cq_sz;
        r->cq_sz = r->sq_sz;
    }
    r->sq_ptr = mmap(NULL, r->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     r->ring_fd, IORING_OFF_SQ_RING);
    if (r->sq_ptr == MAP_FAILED) { perror("mmap sq"); return -1; }
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        r->cq_ptr = r->sq_ptr;
    } else {
        r->cq_ptr = mmap(NULL, r->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         r->ring_fd, IORING_OFF_CQ_RING);
        if (r->cq_ptr == MAP_FAILED) { perror("mmap cq"); return -1; }
    }
    r->sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(NULL, r->sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                   r->ring_fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) { perror("mmap sqes"); return -1; }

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

static void ring_destroy(RawRing *r) {
    if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqes_sz);
    if (r->cq_ptr && r->cq_ptr != r->sq_ptr && r->cq_ptr != MAP_FAILED) munmap(r->cq_ptr, r->cq_sz);
    if (r->sq_ptr && r->sq_ptr != MAP_FAILED) munmap(r->sq_ptr, r->sq_sz);
    if (r->ring_fd >= 0) close(r->ring_fd);
}

/* Create a file of `total_bytes` filled with non-zero pattern (using O_DIRECT so we don't pollute page cache) */
static int create_test_file(const char *path, size_t total_bytes) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) {
        perror("open write O_DIRECT");
        return -1;
    }
    size_t chunk = 16ULL * 1024 * 1024;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, chunk) != 0) { close(fd); return -1; }
    memset(buf, 0xA5, chunk);
    size_t written = 0;
    while (written < total_bytes) {
        size_t to_write = total_bytes - written;
        if (to_write > chunk) to_write = chunk;
        ssize_t n = write(fd, buf, to_write);
        if (n < 0) { perror("write"); free(buf); close(fd); return -1; }
        written += (size_t)n;
    }
    fsync(fd);
    free(buf);
    close(fd);
    return 0;
}

typedef struct {
    const char *path;
    size_t file_size;
    size_t chunk_size;
    int qd;
    int repeats;
    double elapsed_s;
    size_t bytes_read;
    int err;
} UringJob;

static void *uring_worker(void *arg) {
    UringJob *j = (UringJob *)arg;
    int fd = open(j->path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open O_DIRECT"); j->err = -1; return NULL; }

    RawRing ring;
    unsigned ring_entries = (unsigned)(j->qd * 2);
    if (ring_entries < 64) ring_entries = 64;
    if (ring_init(&ring, ring_entries) < 0) { close(fd); j->err = -1; return NULL; }

    /* Allocate qd aligned buffers (simulating a pinned ring buffer) */
    void **bufs = calloc((size_t)j->qd, sizeof(void *));
    for (int i = 0; i < j->qd; i++) {
        if (posix_memalign(&bufs[i], 4096, j->chunk_size) != 0) {
            j->err = -1;
            return NULL;
        }
        memset(bufs[i], 0, j->chunk_size); /* fault pages */
    }

    size_t total_chunks = (j->file_size / j->chunk_size) * (size_t)j->repeats;
    size_t chunks_per_file = j->file_size / j->chunk_size;
    size_t submitted = 0, completed = 0;
    size_t bytes = 0;

    double t0 = now_sec();
    while (completed < total_chunks) {
        unsigned to_submit = 0;
        while ((submitted - completed) < (size_t)j->qd && submitted < total_chunks) {
            unsigned tail = *ring.sq_tail;
            unsigned idx = tail & *ring.sq_mask;
            struct io_uring_sqe *sqe = &ring.sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            size_t slot = submitted % (size_t)j->qd;
            size_t off = (submitted % chunks_per_file) * j->chunk_size;
            sqe->opcode = IORING_OP_READ;
            sqe->fd = fd;
            sqe->off = off;
            sqe->addr = (uint64_t)(uintptr_t)bufs[slot];
            sqe->len = (uint32_t)j->chunk_size;
            sqe->user_data = slot;
            ring.sq_array[idx] = idx;
            __atomic_store_n(ring.sq_tail, tail + 1, __ATOMIC_RELEASE);
            submitted++;
            to_submit++;
        }
        int ret = sys_io_uring_enter(ring.ring_fd, to_submit, 1, IORING_ENTER_GETEVENTS);
        if (ret < 0 && errno != EINTR) {
            perror("io_uring_enter");
            j->err = -1;
            break;
        }
        unsigned head = *ring.cq_head;
        unsigned tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
        while (head != tail) {
            struct io_uring_cqe *cqe = &ring.cqes[head & *ring.cq_mask];
            if (cqe->res < 0) {
                fprintf(stderr, "cqe error: %d (%s)\n", cqe->res, strerror(-cqe->res));
                j->err = -1;
            } else {
                bytes += (size_t)cqe->res;
            }
            completed++;
            head++;
        }
        __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
    }
    j->elapsed_s = now_sec() - t0;
    j->bytes_read = bytes;

    for (int i = 0; i < j->qd; i++) free(bufs[i]);
    free(bufs);
    ring_destroy(&ring);
    close(fd);
    return NULL;
}

typedef struct {
    int fd;
    size_t file_size;
    size_t chunk_size;
    int tid;
    int nthreads;
    int repeats;
    size_t bytes_read;
} PreadArg;

static void *pread_worker(void *arg) {
    PreadArg *a = (PreadArg *)arg;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, a->chunk_size) != 0) return NULL;
    memset(buf, 0, a->chunk_size);
    size_t nchunks = a->file_size / a->chunk_size;
    size_t bytes = 0;
    for (int r = 0; r < a->repeats; r++) {
        for (size_t c = (size_t)a->tid; c < nchunks; c += (size_t)a->nthreads) {
            ssize_t n = pread(a->fd, buf, a->chunk_size, (off_t)(c * a->chunk_size));
            if (n > 0) bytes += (size_t)n;
        }
    }
    a->bytes_read = bytes;
    free(buf);
    return NULL;
}

static void bench_pread(const char *label, const char *path, size_t file_size, size_t chunk_size, int nthreads, int repeats) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open pread"); return; }
    pthread_t *th = calloc((size_t)nthreads, sizeof(pthread_t));
    PreadArg *args = calloc((size_t)nthreads, sizeof(PreadArg));
    double t0 = now_sec();
    for (int i = 0; i < nthreads; i++) {
        args[i] = (PreadArg){fd, file_size, chunk_size, i, nthreads, repeats, 0};
        pthread_create(&th[i], NULL, pread_worker, &args[i]);
    }
    size_t total = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        total += args[i].bytes_read;
    }
    double dt = now_sec() - t0;
    printf("[pread O_DIRECT] %-24s | chunk=%2zuMiB threads=%2d | %.2f GiB in %.3fs -> %.2f GB/s\n",
           label, chunk_size >> 20, nthreads, (double)total / (1024.0 * 1024.0 * 1024.0), dt, (double)total / 1e9 / dt);
    free(th);
    free(args);
    close(fd);
}

static long get_mem_cached_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long cached = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "Cached:", 7) == 0) {
            sscanf(line + 7, "%ld", &cached);
            break;
        }
    }
    fclose(f);
    return cached;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file_drive_a> [file_drive_b] [size_gb=4] [repeats=2]\n", argv[0]);
        return 1;
    }
    const char *path_a = argv[1];
    const char *path_b = (argc >= 3 && strcmp(argv[2], "-") != 0) ? argv[2] : NULL;
    size_t size_gb = (argc >= 4) ? (size_t)atoi(argv[3]) : 4;
    int repeats = (argc >= 5) ? atoi(argv[4]) : 2;
    size_t file_size = size_gb * 1024ULL * 1024ULL * 1024ULL;

    printf("=== Preparing %zu GiB O_DIRECT test file(s) ===\n", size_gb);
    double tc = now_sec();
    if (create_test_file(path_a, file_size) != 0) return 1;
    printf("Created %s in %.2fs\n", path_a, now_sec() - tc);
    if (path_b) {
        tc = now_sec();
        if (create_test_file(path_b, file_size) != 0) { unlink(path_a); return 1; }
        printf("Created %s in %.2fs\n", path_b, now_sec() - tc);
    }

    long cached_before = get_mem_cached_kb();
    printf("\nLinux Page Cache before reads: %.2f GiB\n\n", cached_before / (1024.0 * 1024.0));

    size_t chunks[] = {1ULL << 20, 4ULL << 20, 8ULL << 20};
    int qds[] = {16, 32};

    printf("--- Single Drive A (%s) ---\n", path_a);
    for (int ci = 0; ci < 3; ci++) {
        for (int qi = 0; qi < 2; qi++) {
            UringJob ja = {path_a, file_size, chunks[ci], qds[qi], repeats, 0, 0, 0};
            uring_worker(&ja);
            printf("[io_uring O_DIRECT] %-21s | chunk=%2zuMiB QD=%2d      | %.2f GiB in %.3fs -> %.2f GB/s\n",
                   "Drive A", chunks[ci] >> 20, qds[qi],
                   (double)ja.bytes_read / (1024.0 * 1024.0 * 1024.0), ja.elapsed_s,
                   (double)ja.bytes_read / 1e9 / ja.elapsed_s);
        }
    }
    bench_pread("Drive A", path_a, file_size, 4ULL << 20, 8, repeats);

    if (path_b) {
        printf("\n--- Single Drive B (%s) ---\n", path_b);
        for (int ci = 1; ci < 3; ci++) {
            UringJob jb = {path_b, file_size, chunks[ci], 32, repeats, 0, 0, 0};
            uring_worker(&jb);
            printf("[io_uring O_DIRECT] %-21s | chunk=%2zuMiB QD=%2d      | %.2f GiB in %.3fs -> %.2f GB/s\n",
                   "Drive B", chunks[ci] >> 20, 32,
                   (double)jb.bytes_read / (1024.0 * 1024.0 * 1024.0), jb.elapsed_s,
                   (double)jb.bytes_read / 1e9 / jb.elapsed_s);
        }
        bench_pread("Drive B", path_b, file_size, 4ULL << 20, 8, repeats);

        printf("\n--- DUAL NVMe CONCURRENT (Drive A + Drive B) ---\n");
        for (int ci = 0; ci < 3; ci++) {
            for (int qi = 0; qi < 2; qi++) {
                UringJob ja = {path_a, file_size, chunks[ci], qds[qi], repeats, 0, 0, 0};
                UringJob jb = {path_b, file_size, chunks[ci], qds[qi], repeats, 0, 0, 0};
                pthread_t ta, tb;
                double t0 = now_sec();
                pthread_create(&ta, NULL, uring_worker, &ja);
                pthread_create(&tb, NULL, uring_worker, &jb);
                pthread_join(ta, NULL);
                pthread_join(tb, NULL);
                double dt = now_sec() - t0;
                size_t total = ja.bytes_read + jb.bytes_read;
                printf("[io_uring DUAL]     %-21s | chunk=%2zuMiB QD=%2d/drv  | %.2f GiB in %.3fs -> %.2f GB/s (A=%.2f, B=%.2f)\n",
                       "Drive A + Drive B", chunks[ci] >> 20, qds[qi],
                       (double)total / (1024.0 * 1024.0 * 1024.0), dt, (double)total / 1e9 / dt,
                       (double)ja.bytes_read / 1e9 / ja.elapsed_s,
                       (double)jb.bytes_read / 1e9 / jb.elapsed_s);
            }
        }
        {
            /* Also benchmark dual-drive pread O_DIRECT (8 threads per drive = 16 threads total) */
            int fda = open(path_a, O_RDONLY | O_DIRECT);
            int fdb = open(path_b, O_RDONLY | O_DIRECT);
            if (fda >= 0 && fdb >= 0) {
                int nt = 8;
                pthread_t th[16];
                PreadArg args[16];
                double t0 = now_sec();
                for (int i = 0; i < nt; i++) {
                    args[i] = (PreadArg){fda, file_size, 4ULL << 20, i, nt, repeats, 0};
                    args[nt + i] = (PreadArg){fdb, file_size, 4ULL << 20, i, nt, repeats, 0};
                    pthread_create(&th[i], NULL, pread_worker, &args[i]);
                    pthread_create(&th[nt + i], NULL, pread_worker, &args[nt + i]);
                }
                size_t total_a = 0, total_b = 0;
                for (int i = 0; i < nt; i++) { pthread_join(th[i], NULL); total_a += args[i].bytes_read; }
                for (int i = 0; i < nt; i++) { pthread_join(th[nt + i], NULL); total_b += args[nt + i].bytes_read; }
                double dt = now_sec() - t0;
                printf("[pread DUAL]        %-21s | chunk= 4MiB 8+8 thr    | %.2f GiB in %.3fs -> %.2f GB/s\n",
                       "Drive A + Drive B",
                       (double)(total_a + total_b) / (1024.0 * 1024.0 * 1024.0), dt,
                       (double)(total_a + total_b) / 1e9 / dt);
            }
            if (fda >= 0) close(fda);
            if (fdb >= 0) close(fdb);
        }
    }

    long cached_after = get_mem_cached_kb();
    printf("\nLinux Page Cache after reads:  %.2f GiB (delta = %+.2f MiB)\n",
           cached_after / (1024.0 * 1024.0), (cached_after - cached_before) / 1024.0);

    unlink(path_a);
    if (path_b) unlink(path_b);
    return 0;
}
