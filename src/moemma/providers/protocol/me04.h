#ifndef MOEMMA_ME04_H
#define MOEMMA_ME04_H

#include <stdint.h>

#define MOEMMA_OWN_MAGIC "MA01"
#define MOEMMA_EXL3_MAGIC "MX01"
#define ME04_MAGIC "ME04"
#define ME04_MAX_ROWS 8u
#define ME04_EXPERT_ROWS UINT32_C(0x80000000)
#define ME04_BIND_BITMAP UINT32_C(0x40000000)
#define ME04_BITMAP UINT32_C(0x10000000)
#define ME04_AVAILABLE UINT32_C(0x3f800000)
#define ME04_CONTROL_OFFSET 36u
#define ME04_RUN 0
#define ME04_CANCEL 1
#define ME04_STOP 2
#define ME04_MAIN 0
#define ME04_WORKER 1
#define ME04_TRAILER_BYTES 64u
#define ME04_STATE_OFFSET 32u

/* Little-endian wire fields. Read by value, never as process pointers. */
struct me04_config {
    char magic[4];
    uint32_t layers, count, width, hidden, k, projections;
};

struct me04_order {
    uint64_t epoch;
    uint32_t layer, mode;
};

static inline uint64_t me04_slot_bytes(uint64_t width, uint64_t k) {
    uint64_t request = 8 * k + 2 * width;
    uint64_t reply = 4 * k * width;
    uint64_t size = ME04_MAX_ROWS * (request > reply ? request : reply);
    return ((size + 63) & ~UINT64_C(63)) + ME04_TRAILER_BYTES;
}

#endif
