#pragma once
#include "transport.h"

namespace moemma {

// Only the producer thread touches the ring cursor. A slot stays busy until
// the GPU publisher finishes reading it, including on an empty CPU order.
struct ReturnSlot {
    Address ready, done, consumed, x, ids, weights, out;
    uint64_t* released;
    int64_t seq;
    bool submitted = false;
    Tensor saved;

    ReturnSlot(std::array<Address,8> p, int64_t start, Tensor mass)
        : ready(p[0]), done(p[1]), consumed(p[2]), x(p[3]), ids(p[4]), weights(p[5]),
          out(p[6]), released(reinterpret_cast<uint64_t*>(p[7])), seq(start), saved(mass) {}
};

struct CpuOrder {
    int layer, split;
    Tensor ids, weights, mass;
    Kernel stamp;
    CpuOrder(int index, int first, std::array<Tensor,3> tensors, std::array<Address,3> code)
        : layer(index), split(first), ids(tensors[0]), weights(tensors[1]), mass(tensors[2]), stamp(code) {}
};

class CpuQueue {
    std::vector<ReturnSlot> slots;
    size_t cursor = 0;
    Address base, abort;
    Tensor output, state, counts, discard;
    Kernel publish;
    c10::cuda::CUDAStream worker;
    int last = -1;
    int64_t serial = 0;

    void send(const CpuOrder& order, const Tensor& x, ReturnSlot& slot, int index) {
        if (!exl3_moe_split_issue_fused(base, slot.seq, order.layer, x.size(0), order.ids.size(-1),
                index, 0, order.ids, {}, {}, x, order.weights, slot.ids, slot.x, slot.weights,
                counts, x.size(1), order.split, slot.ready, slot.consumed, abort))
            throw std::runtime_error("CPU handoff queue full");
    }

    void collect(ReturnSlot& slot, int index) {
        c10::cuda::CUDAStreamGuard guard(worker);
        exl3_moe_flag_wait(slot.done, slot.seq, abort);
        auto active = counts.data_ptr<int32_t>() + index;
        publish.launch(worker.stream(), slot.out, slot.saved.data_ptr(), output.data_ptr(),
                       state.data_ptr(), serial, active);
        exl3_moe_flag_write(slot.consumed, slot.seq);
    }

public:
    int64_t completed = 0, skipped = 0;

    CpuQueue(std::vector<ReturnSlot> buffers, Address host, Address stop,
             std::array<Tensor,4> tensors, std::array<Address,3> code, Address stream)
        : slots(std::move(buffers)), base(host), abort(stop), output(tensors[0]),
          state(tensors[1]), counts(tensors[2]), discard(tensors[3]), publish(code),
          worker(c10::hip::getStreamFromExternal(reinterpret_cast<Stream>(stream), output.get_device())) {
        if (slots.empty()) throw std::runtime_error("Missing CPU queue slots");
    }

    void submit(const CpuOrder& order, const Tensor& x, bool required) {
        auto main = c10::hip::getCurrentHIPStream(output.get_device()).stream();
        auto& slot = slots[cursor];
        bool busy = slot.submitted && __atomic_load_n(slot.released, __ATOMIC_ACQUIRE) < uint64_t(slot.seq);
        bool drop = busy && !required;
        if (busy && required) exl3_moe_flag_wait(slot.consumed, slot.seq, abort);
        ++serial;
        if (required || last < 0 || order.layer <= last) serial += int64_t{1} << 32;
        last = required ? -1 : order.layer;
        auto& saved = drop ? discard : slot.saved;
        order.stamp.launch(main, order.weights.data_ptr(), order.mass.data_ptr(), saved.data_ptr(),
                           state.data_ptr(), serial);
        if (drop) {
            ++skipped;
            return;
        }
        int index = counts.numel() - slots.size() + cursor;
        ++slot.seq;
        send(order, x, slot, index);
        collect(slot, index);
        slot.submitted = true;
        cursor = (cursor+1) % slots.size();
        ++completed;
    }

    void drain() {
        check(hipStreamSynchronize(worker.stream()));
        last = -1;
    }
};
}
