/* fncpu_pool.c - the host pool of the C Qwen4 (qwen4exp) engine on a portable build (kindi/qwen4moe_c.py).
   Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.

   fncpu.c and fnmodel.c (FM_Q4) take the thread pool of moe_cpu.c on Linux: its own pthreads, futex sleep and NUMA
   node placement. That file is POSIX only (pthread.h, futex, syscalls), so a portable build links this file instead.
   It maps the same calls onto a plain thread group:

     moe_pool_run(fn, arg)   fn(t, n, arg) on each thread, then the call returns
     moe_pool_barrier()      a barrier of that group (fncpu.c's job_parts and the bench jobs)
     moe_pool_threads()      the group size
     moe_pool_node_of(t)     0: one node

   No OpenMP: a Python process on Windows commonly has the Intel OpenMP runtime loaded (MKL through NumPy), and a
   second OpenMP runtime in the same process is a hard error. The group is created per call: fnmodel.c calls it once
   per token (the repack at load calls it once per tensor), so the creation cost is not on the hot path. The
   two-level barrier inside fnmodel.c stays there and works with any threads, so the arithmetic and the thread
   slices are the same as the Linux build.

   The group size is KINDI_QWEN4_THREADS, else the physical core count (SMT pairs share the mixers' barrier spins:
   12 logical threads give 0.49 tok/s on the i7-8086K, its 6 cores 2.45). This file is not used on Linux. */
#define _CRT_SECURE_NO_WARNINGS 1
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

typedef void (*moe_pool_fn)(int t, int nact, void* arg);

static int pool_n = -1;

#ifdef _WIN32
/* the physical cores: one entry per core in the processor-core relation */
static int count_cores(void) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (len == 0) return 0;
    char* buf = malloc(len);
    if (!buf) return 0;
    int n = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
        for (DWORD o = 0; o < len;) {
            const PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX e =
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + o);
            if (e->Size == 0) break;
            n++; o += e->Size;
        }
    }
    free(buf);
    return n;
}
#endif

static int env_threads(void) {
    const char* v = getenv("KINDI_QWEN4_THREADS");
    if (v && *v) {
        const int n = atoi(v);
        if (n > 0) return n;
    }
#ifdef _WIN32
    int n = count_cores();
    if (n <= 0) n = (int)GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    return n > 0 ? n : 1;
#else
    const long n = sysconf(_SC_NPROCESSORS_ONLN);          /* (this file is not used on Linux) */
    return n > 0 ? (int)n : 1;
#endif
}

int moe_pool_init(const int* cpus, int n0, int n1, float share0) {
    (void)cpus; (void)n0; (void)n1; (void)share0;     /* one node: the CPU list does not apply */
    if (pool_n < 0) pool_n = env_threads();
    return 0;
}

int moe_pool_threads(void) {
    if (pool_n < 0) moe_pool_init(NULL, 0, 0, 1.0f);
    return pool_n;
}

int moe_pool_node_of(int t) { (void)t; return 0; }

/* ---- the barrier of one call's group (the calling thread's own barrier is the thread-local pointer) */
typedef struct {
#ifdef _WIN32
    CRITICAL_SECTION cs; CONDITION_VARIABLE cv;
#else
    pthread_mutex_t mu; pthread_cond_t cv;
#endif
    int n, count, gen;
} group_bar_t;

#ifdef _WIN32
static __declspec(thread) group_bar_t* t_bar;
static DWORD WINAPI group_thread(LPVOID p);
#else
static __thread group_bar_t* t_bar;
static void* group_thread(void* p);
#endif

typedef struct {
    moe_pool_fn fn;
    void* arg;
    int t, n;
    group_bar_t* bar;
    volatile int go;                 /* 0: wait, 1: run, -1: the group could not be created (do not run) */
#ifdef _WIN32
    HANDLE th;
#else
    pthread_t th;
#endif
} group_task;

static void bar_init(group_bar_t* b, int n) {
    b->n = n; b->count = 0; b->gen = 0;
#ifdef _WIN32
    InitializeCriticalSection(&b->cs);
    InitializeConditionVariable(&b->cv);
#else
    pthread_mutex_init(&b->mu, NULL);
    pthread_cond_init(&b->cv, NULL);
#endif
}

static void bar_done(group_bar_t* b) {
    (void)b;
}

/* the start gate: a task whose CreateThread/pthread_create failed must not run, or the others would wait
   forever at the first barrier for a thread that does not exist */
static void group_wait(volatile int* go) {
    for (int i = 0; !*go; i++) {
#ifdef _WIN32
        if (i < 1000) SwitchToThread(); else Sleep(1);
#else
        if (i < 1000) sched_yield(); else usleep(1000);
#endif
    }
}

#ifdef _WIN32
static DWORD WINAPI group_thread(LPVOID p) {
    group_task* k = p;
    group_wait(&k->go);
    if (k->go < 0) return 0;
    t_bar = k->bar;
    k->fn(k->t, k->n, k->arg);
    return 0;
}
#else
static void* group_thread(void* p) {
    group_task* k = p;
    group_wait(&k->go);
    if (k->go < 0) return NULL;
    t_bar = k->bar;
    k->fn(k->t, k->n, k->arg);
    return NULL;
}
#endif

void moe_pool_barrier(void) {
    group_bar_t* b = t_bar;
    if (!b || b->n <= 1) return;
#ifdef _WIN32
    EnterCriticalSection(&b->cs);
    const int g = b->gen;
    if (++b->count == b->n) { b->count = 0; b->gen++; WakeAllConditionVariable(&b->cv); }
    else while (b->gen == g) SleepConditionVariableCS(&b->cv, &b->cs, INFINITE);
    LeaveCriticalSection(&b->cs);
#else
    pthread_mutex_lock(&b->mu);
    const int g = b->gen;
    if (++b->count == b->n) { b->count = 0; b->gen++; pthread_cond_broadcast(&b->cv); }
    else while (b->gen == g) pthread_cond_wait(&b->cv, &b->mu);
    pthread_mutex_unlock(&b->mu);
#endif
}

int moe_pool_run(moe_pool_fn fn, void* arg) {
    const int n = moe_pool_threads();
    if (n <= 1) {
        group_bar_t b;
        bar_init(&b, 1);
        t_bar = &b;
        fn(0, 1, arg);
        t_bar = NULL;
        bar_done(&b);
        return 0;
    }
    group_task* k = calloc((size_t)n, sizeof(*k));
    if (!k) return -1;
    group_bar_t bar;                                /* one barrier object for the whole group */
    bar_init(&bar, n);
    for (int t = 0; t < n; t++) {
        k[t].fn = fn; k[t].arg = arg; k[t].t = t; k[t].n = n; k[t].bar = &bar;
    }
    t_bar = &bar;
    int ok = 1, created = 1;
#ifdef _WIN32
    for (int t = 1; t < n; t++) {
        if (!(k[t].th = CreateThread(NULL, 1 << 20, group_thread, &k[t], 0, NULL))) { ok = 0; break; }
        created++;
    }
#else
    for (int t = 1; t < n; t++) {
        if (pthread_create(&k[t].th, NULL, group_thread, &k[t]) != 0) { ok = 0; break; }
        created++;
    }
#endif
    if (!ok) {                                  /* release the created threads without running the job */
        for (int t = 1; t < created; t++) k[t].go = -1;
#ifdef _WIN32
        for (int t = 1; t < created; t++) { WaitForSingleObject(k[t].th, INFINITE); CloseHandle(k[t].th); }
#else
        for (int t = 1; t < created; t++) pthread_join(k[t].th, NULL);
#endif
        t_bar = NULL;
        bar_done(&bar);
        free(k);
        return -1;
    }
    for (int t = 1; t < n; t++) k[t].go = 1;
    k[0].fn(0, n, arg);
#ifdef _WIN32
    for (int t = 1; t < n; t++) { WaitForSingleObject(k[t].th, INFINITE); CloseHandle(k[t].th); }
#else
    for (int t = 1; t < n; t++) pthread_join(k[t].th, NULL);
#endif
    t_bar = NULL;
    bar_done(&bar);
    free(k);
    return 0;
}

void moe_pool_stop(void) {}
void moe_pool_set_spin(long pauses) { (void)pauses; }
int moe_pool_nthr_node(int nd) { (void)nd; return nd == 0 ? moe_pool_threads() : 0; }
float moe_pool_share0(void) { return 1.0f; }
