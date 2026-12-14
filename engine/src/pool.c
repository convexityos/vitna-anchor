/**
 * pool.c - Lock-free spin-then-sleep thread pool for sharing a job's tasks (pool.h).
 *
 * Workers claim tasks via a single atomic counter with zero mutex traffic in
 * the hot loop. Between jobs, workers spin briefly to absorb consecutive
 * barriers within a token step (~100 ns wakeup) before sleeping on a condition
 * variable so idle pools burn zero CPU. Every job completes with an exact
 * worker barrier before vitna_pool_run returns.
 */

#include "pool.h"
#include "compat.h"
#include <stdint.h>
#include <stdlib.h>

#if defined(_MSC_VER)
  #include <intrin.h>
  typedef volatile long long vitna_a64_t;
  typedef volatile long vitna_a32_t;
  static inline uint64_t a64_load_seq(const vitna_a64_t* p) {
      return (uint64_t)InterlockedCompareExchange64((vitna_a64_t*)p, 0, 0);
  }
  static inline void a64_store_seq(vitna_a64_t* p, uint64_t v) {
      InterlockedExchange64(p, (long long)v);
  }
  static inline uint64_t a64_fetch_add_seq(vitna_a64_t* p, uint64_t v) {
      return (uint64_t)InterlockedExchangeAdd64(p, (long long)v);
  }
  static inline int32_t a32_load_seq(const vitna_a32_t* p) {
      return (int32_t)InterlockedCompareExchange((vitna_a32_t*)p, 0, 0);
  }
  static inline void a32_store_seq(vitna_a32_t* p, int32_t v) {
      InterlockedExchange(p, (long)v);
  }
  static inline int32_t a32_fetch_add_seq(vitna_a32_t* p, int32_t v) {
      return (int32_t)InterlockedExchangeAdd(p, (long)v);
  }
  static inline void cpu_pause(void) { YieldProcessor(); }
#else
  typedef uint64_t vitna_a64_t;
  typedef int32_t vitna_a32_t;
  static inline uint64_t a64_load_seq(const vitna_a64_t* p) {
      return __atomic_load_n(p, __ATOMIC_SEQ_CST);
  }
  static inline void a64_store_seq(vitna_a64_t* p, uint64_t v) {
      __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
  }
  static inline uint64_t a64_fetch_add_seq(vitna_a64_t* p, uint64_t v) {
      return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
  }
  static inline int32_t a32_load_seq(const vitna_a32_t* p) {
      return __atomic_load_n(p, __ATOMIC_SEQ_CST);
  }
  static inline void a32_store_seq(vitna_a32_t* p, int32_t v) {
      __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
  }
  static inline int32_t a32_fetch_add_seq(vitna_a32_t* p, int32_t v) {
      return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
  }
  #if defined(__x86_64__) || defined(__i386__)
    #include <immintrin.h>
    static inline void cpu_pause(void) { _mm_pause(); }
  #elif defined(__aarch64__)
    static inline void cpu_pause(void) { __asm__ __volatile__("yield"); }
  #else
    static inline void cpu_pause(void) {}
  #endif
#endif

/* Brief spin count before yielding to the OS condition variable (~200-600 us). */
#define POOL_WORKER_SPINS 32768
#define POOL_CALLER_SPINS 32768

typedef struct {
    vitna_pool_t* pool;
    size_t worker;
} worker_arg_t;

struct vitna_pool {
    vitna_mutex_t lock;
    vitna_cond_t start, done;
    vitna_thread_t* threads; /* the threads started, the caller not among them */
    worker_arg_t* args;
    size_t n_started;
    size_t n_threads;        /* the caller counted */

    /* Read-only during an active job, published before incrementing job. */
    vitna_pool_task_t task;
    void* arg;
    size_t n;

    uint8_t pad0[64];
    vitna_a64_t job;          /* monotonically incremented to launch each job */
    vitna_a32_t stop;
    vitna_a32_t sleepers;     /* workers sleeping on start */

    uint8_t pad1[64];
    vitna_a64_t next;         /* next unclaimed task index */

    uint8_t pad2[64];
    vitna_a32_t done_workers; /* workers that finished the current job */
    vitna_a32_t caller_wait;  /* 1 while caller is waiting on done */
};

static void work_lockfree(vitna_pool_t* p, size_t worker) {
    const size_t n = p->n;
    vitna_pool_task_t task = p->task;
    void* arg = p->arg;
    for (;;) {
        const size_t i = (size_t)a64_fetch_add_seq(&p->next, 1);
        if (i >= n) break;
        task(arg, i, worker);
    }
}

static void worker_main(void* v) {
    const worker_arg_t* a = (const worker_arg_t*)v;
    vitna_pool_t* p = a->pool;
    const size_t worker = a->worker;
    const int32_t target = (int32_t)p->n_started;
    uint64_t seen = 0;

    for (;;) {
        uint64_t cur = a64_load_seq(&p->job);
        if (cur == seen) {
            int spins = 0;
            while (cur == seen && !a32_load_seq(&p->stop) && spins < POOL_WORKER_SPINS) {
                cpu_pause();
                cur = a64_load_seq(&p->job);
                spins++;
            }
            if (cur == seen && !a32_load_seq(&p->stop)) {
                vitna_mutex_lock(&p->lock);
                a32_fetch_add_seq(&p->sleepers, 1);
                while (!a32_load_seq(&p->stop) && (cur = a64_load_seq(&p->job)) == seen) {
                    vitna_cond_wait(&p->start, &p->lock);
                }
                a32_fetch_add_seq(&p->sleepers, -1);
                vitna_mutex_unlock(&p->lock);
            }
        }
        if (a32_load_seq(&p->stop)) break;
        seen = cur;
        work_lockfree(p, worker);
        if (a32_fetch_add_seq(&p->done_workers, 1) + 1 == target) {
            if (a32_load_seq(&p->caller_wait) > 0) {
                vitna_mutex_lock(&p->lock);
                vitna_cond_broadcast(&p->done);
                vitna_mutex_unlock(&p->lock);
            }
        }
    }
}

vitna_pool_t* vitna_pool_create(size_t threads) {
    if (threads == 0) return NULL;
    vitna_pool_t* p = (vitna_pool_t*)calloc(1, sizeof(*p));
    if (!p) return NULL;
    vitna_mutex_init(&p->lock);
    vitna_cond_init(&p->start);
    vitna_cond_init(&p->done);
    p->n_threads = threads;
    if (threads > 1) {
        p->threads = (vitna_thread_t*)calloc(threads - 1, sizeof(vitna_thread_t));
        p->args = (worker_arg_t*)calloc(threads - 1, sizeof(worker_arg_t));
        if (!p->threads || !p->args) {
            vitna_pool_free(p);
            return NULL;
        }
        /* Publish total worker count before starting threads so every worker sees
         * the final target in worker_main; if a start fails, vitna_pool_free stops all. */
        p->n_started = threads - 1;
        size_t started = 0;
        for (size_t i = 0; i + 1 < threads; i++) {
            p->args[i].pool = p;
            p->args[i].worker = i + 1;
            if (!vitna_thread_start(&p->threads[i], worker_main, &p->args[i], false)) {
                p->n_started = started;
                vitna_pool_free(p);
                return NULL;
            }
            started++;
        }
    }
    return p;
}

size_t vitna_pool_threads(const vitna_pool_t* p) {
    return p ? p->n_threads : 0;
}

void vitna_pool_run(vitna_pool_t* p, size_t n, vitna_pool_task_t task, void* arg) {
    if (n == 0) return;
    if (!p || p->n_started == 0 || n == 1) {
        for (size_t i = 0; i < n; i++) task(arg, i, 0);
        return;
    }
    const int32_t target = (int32_t)p->n_started;
    p->task = task;
    p->arg = arg;
    p->n = n;
    a64_store_seq(&p->next, 0);
    a32_store_seq(&p->done_workers, 0);
    a64_fetch_add_seq(&p->job, 1);

    if (a32_load_seq(&p->sleepers) > 0) {
        vitna_mutex_lock(&p->lock);
        vitna_cond_broadcast(&p->start);
        vitna_mutex_unlock(&p->lock);
    }

    work_lockfree(p, 0);

    int spins = 0;
    while (a32_load_seq(&p->done_workers) < target && spins < POOL_CALLER_SPINS) {
        cpu_pause();
        spins++;
    }
    if (a32_load_seq(&p->done_workers) < target) {
        vitna_mutex_lock(&p->lock);
        a32_fetch_add_seq(&p->caller_wait, 1);
        while (a32_load_seq(&p->done_workers) < target) {
            vitna_cond_wait(&p->done, &p->lock);
        }
        a32_fetch_add_seq(&p->caller_wait, -1);
        vitna_mutex_unlock(&p->lock);
    }
}

void vitna_pool_free(vitna_pool_t* p) {
    if (!p) return;
    vitna_mutex_lock(&p->lock);
    a32_store_seq(&p->stop, 1);
    vitna_cond_broadcast(&p->start);
    vitna_mutex_unlock(&p->lock);
    for (size_t i = 0; i < p->n_started; i++) vitna_thread_join(p->threads[i]);
    vitna_cond_destroy(&p->start);
    vitna_cond_destroy(&p->done);
    vitna_mutex_destroy(&p->lock);
    free(p->threads);
    free(p->args);
    free(p);
}
