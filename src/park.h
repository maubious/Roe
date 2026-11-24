// park.h — spin-then-futex wait on a shared int.
#pragma once

#include <linux/futex.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#define PARK_PAUSE() _mm_pause()
#else
#define PARK_PAUSE() ((void)0)
#endif

#define PARK_SPIN_NS 20000

static inline uint64_t park_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

// Wait until *w != old; returns the new value. sleepers counts the threads
// asleep on w (one counter per int).
static inline int park_wait(volatile int* w, int old, volatile int* sleepers) {
    uint64_t t0 = park_now_ns();
    for (int spins = 1;; spins++) {
        int cur = __atomic_load_n(w, __ATOMIC_ACQUIRE);
        if (cur != old) return cur;
        if ((spins & 63) == 0 && park_now_ns() - t0 > PARK_SPIN_NS) break;
        PARK_PAUSE();
    }
    __atomic_fetch_add(sleepers, 1, __ATOMIC_SEQ_CST);
    int cur;
    while ((cur = __atomic_load_n(w, __ATOMIC_SEQ_CST)) == old)
        syscall(SYS_futex, (int*)w, FUTEX_WAIT_PRIVATE, old, NULL, NULL, 0);
    __atomic_fetch_sub(sleepers, 1, __ATOMIC_SEQ_CST);
    return cur;
}

// Call after a sequentially consistent write to *w: wakes up to n sleepers.
static inline void park_wake(volatile int* w, volatile int* sleepers, int n) {
    if (__atomic_load_n(sleepers, __ATOMIC_SEQ_CST) > 0)
        syscall(SYS_futex, (int*)w, FUTEX_WAKE_PRIVATE, n, NULL, NULL, 0);
}
