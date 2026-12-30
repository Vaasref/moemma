#pragma once
#include <cstdint>
#include <cstring>

// The lookup is sorted by global priority. The shader consumes its private
// fixed-width input in the same order as the compact bank.
struct BitmapJob {
    void* layer;
    void* output;
    const uint8_t* orders;
    const uint32_t* lookup;
    uint32_t count;
    uint32_t stride;
    uint32_t maskOffset;
    uint32_t rows;
};

inline bool unpackOrders(const BitmapJob& job, void* dest, uint32_t width, uint32_t k,
                         uint32_t* counts = nullptr) {
    bool active = false;
    auto x = static_cast<uint16_t*>(dest);
    auto ids = reinterpret_cast<int64_t*>(x + job.rows * width);
    auto units = reinterpret_cast<uint16_t*>(ids + job.rows * k);
    for (uint32_t row = 0; row < job.rows; ++row) {
        auto order = job.orders + row * job.stride;
        auto words = reinterpret_cast<const uint32_t*>(order + job.maskOffset);
        uint32_t pick = row * k;
        uint32_t end = pick + k;
        for (uint32_t i = 0; i < job.count && pick < end; ++i) {
            uint32_t id = job.lookup[2*i];
            if (!(words[id/32] & (1u << (id%32)))) continue;
            ids[pick] = job.lookup[2*i+1];
            units[pick++] = 0x3c00;
        }
        if (counts) counts[row] = pick - row * k;
        if (pick > row * k) {
            std::memcpy(x + row * width, order, width * sizeof(uint16_t));
            active = true;
        }
        while (pick < end) {
            ids[pick] = -1;
            units[pick++] = 0;
        }
    }
    return active;
}
