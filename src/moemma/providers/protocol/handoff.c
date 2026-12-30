#include "me04.h"
_Static_assert(sizeof(struct me04_config) == 28, "Unexpected config layout");
_Static_assert(sizeof(struct me04_order) == 16, "Unexpected order layout");
#include <errno.h>
#include <linux/futex.h>
#include <poll.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

_Static_assert(ATOMIC_INT_LOCK_FREE == 2 && sizeof(int) == 4, "Need lock-free futex words");

enum { SLEEPING = 2 };

static long long now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

void publish(_Atomic int *state, int owner) {
    int prior = atomic_exchange_explicit(state, owner, memory_order_release);
    if (prior & SLEEPING)
        syscall(SYS_futex, state, FUTEX_WAKE, 1, NULL, NULL, 0);
}

// A single producer and consumer exchange ownership of the entire slot.
int acquire_slot(_Atomic int *state, int owner, int peer, int spin_us) {
    long long deadline = now_ns() + 1000LL * spin_us;
    do {
        if (owner == ME04_WORKER && atomic_load(state + 1) == ME04_STOP) return 0;
        for (int i = 0; i < 64; ++i) {
            if ((atomic_load_explicit(state, memory_order_acquire) & 1) == owner) return 1;
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    } while (now_ns() < deadline);

    int other = 1 - owner;
    if (!atomic_compare_exchange_strong(state, &other, other | SLEEPING))
        return (other & 1) == owner ? 1 : -1;
    struct pollfd fd = { .fd = peer };
    const struct timespec interval = { .tv_nsec = 20000000 };
    while ((atomic_load_explicit(state, memory_order_acquire) & 1) != owner) {
        if (owner == ME04_WORKER && atomic_load(state + 1) == ME04_STOP) return 0;
        if (poll(&fd, 1, 0) > 0 && (fd.revents & (POLLERR | POLLHUP | POLLNVAL)))
            return (atomic_load_explicit(state, memory_order_acquire) & 1) == owner;
        long rc = syscall(SYS_futex, state, FUTEX_WAIT, other | SLEEPING, &interval, NULL, 0);
        if (rc < 0 && errno != EAGAIN && errno != ETIMEDOUT && errno != EINTR) return -1;
    }
    return 1;
}

void control(_Atomic int *state, int signal) {
    atomic_store_explicit(state + 1, signal, memory_order_release);
    syscall(SYS_futex, state, FUTEX_WAKE, 1, NULL, NULL, 0);
}

int read_control(_Atomic int *state) {
    return atomic_load_explicit(state + 1, memory_order_acquire);
}

// The producer replaces the wake word. The reader keeps its cursor privately.
int next_publication(_Atomic int *state, int previous, int peer) {
    struct pollfd fd = { .fd = peer };
    const struct timespec interval = { .tv_nsec = 20000000 };
    for (;;) {
        int value = atomic_load_explicit(state, memory_order_acquire);
        if (read_control(state) == ME04_STOP) return 0;
        if ((value & ~SLEEPING) != previous) return 1;
        if (poll(&fd, 1, 0) > 0 && (fd.revents & (POLLERR | POLLHUP | POLLNVAL))) return 0;
        if (!(value & SLEEPING) && !atomic_compare_exchange_strong(state, &value, value | SLEEPING))
            continue;
        long rc = syscall(SYS_futex, state, FUTEX_WAIT, value | SLEEPING, &interval, NULL, 0);
        if (rc < 0 && errno != EAGAIN && errno != ETIMEDOUT && errno != EINTR) return -1;
    }
}

void publish_vector(_Atomic uint32_t *flag) {
    atomic_store_explicit(flag, ME04_AVAILABLE, memory_order_release);
}

int take_vector(_Atomic uint32_t *flag, _Atomic int *state, int peer) {
    struct pollfd fd = { .fd = peer };
    while (!atomic_load_explicit(flag, memory_order_acquire)) {
        if (read_control(state) != ME04_RUN) return 0;
        if (poll(&fd, 1, 0) > 0 && (fd.revents & (POLLERR | POLLHUP | POLLNVAL))) return 0;
        for (int i = 0; i < 256; ++i) {
            if (atomic_load_explicit(flag, memory_order_relaxed)) break;
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
    atomic_store_explicit(flag, 0, memory_order_relaxed);
    return 1;
}
