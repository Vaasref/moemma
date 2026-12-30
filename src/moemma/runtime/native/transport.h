#pragma once
#include <array>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include "libtorch/blocksparse_mlp_hip.h"
#include "cpu/moe_handoff.h"

namespace moemma {
using Address = uintptr_t;
using Tensor = at::Tensor;
using Stream = hipStream_t;

inline void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

struct Event {
    hipEvent_t handle;
    Event() { check(hipEventCreateWithFlags(&handle, hipEventDisableTiming)); }
    Event(const Event&) = delete;
    ~Event() { (void)hipEventDestroy(handle); }
    void record(Stream stream) { check(hipEventRecord(handle, stream)); }
    void wait(Stream stream) { check(hipStreamWaitEvent(stream, handle, 0)); }
    void recycle() {
        auto status = hipEventQuery(handle);
        if (status == hipErrorNotReady) check(hipEventSynchronize(handle));
        else check(status);
    }
};

// Triton entry points without global or profiling scratch.
struct Kernel {
    hipFunction_t code;
    unsigned threads, shared;
    Kernel(std::array<Address, 3> spec)
        : code(reinterpret_cast<hipFunction_t>(spec[0])), threads(spec[1]), shared(spec[2]) {}

    template<class... Args> void launch(Stream stream, Args... args) const {
        grid(stream, 1, args...);
    }

    template<class... Args> void grid(Stream stream, unsigned blocks, Args... args) const {
        void* scratch = nullptr;
        void* params[] = {static_cast<void*>(&args)..., &scratch, &scratch};
        check(hipModuleLaunchKernel(code, blocks, 1, 1, threads, 1, 1, shared, stream, params, nullptr));
    }
};

struct Packet {
    Tensor x, ids, weights, mass;
    Event ready, done;

    explicit Packet(std::array<Tensor, 4> t)
        : x(t[0]), ids(t[1]), weights(t[2]), mass(t[3]) {}
};

struct Route {
    Tensor ids, weights, mass, result;
    Kernel snapshot;
    int layer;
    Route(int index, std::array<Tensor, 4> tensors, std::array<Address, 3> kernel)
        : ids(tensors[0]), weights(tensors[1]), mass(tensors[2]), result(tensors[3]),
          snapshot(kernel), layer(index) {}
    virtual ~Route() = default;
    virtual void finish(const Kernel& publish, Stream stream, Packet& p, Tensor& output,
                        Tensor& state, int64_t serial) {
        publish.launch(stream, result.data_ptr(), p.mass.data_ptr(), output.data_ptr(),
                       state.data_ptr(), serial);
    }
    virtual void execute(Packet& packet, Stream stream) = 0;
};

struct CpuSlot {
    Address base, abort, data, done, consumed, x, ids, weights, out;
    int index;
    int64_t seq;
    Tensor counts;

    CpuSlot(std::array<Address, 9> p, int slot, int64_t start, Tensor counter)
        : base(p[0]), abort(p[1]), data(p[2]), done(p[3]), consumed(p[4]), x(p[5]),
          ids(p[6]), weights(p[7]), out(p[8]), index(slot), seq(start), counts(counter) {}
};

struct CpuRoute final : Route {
    std::shared_ptr<CpuSlot> slot;
    int split;
    CpuRoute(int index, std::array<Tensor, 4> tensors, std::array<Address, 3> kernel,
             std::shared_ptr<CpuSlot> shared, int first)
        : Route(index, tensors, kernel), slot(std::move(shared)), split(first) {}

    void execute(Packet& p, Stream stream) override {
        p.ready.wait(stream);
        auto& s = *slot;
        // A single transport stream orders input staging, CPU completion and return DMA.
        // Its slot is outside the native prefill and verification rotation.
        auto seq = ++s.seq;
        if (!exl3_moe_split_issue_fused(s.base, seq, layer, p.x.size(0), p.ids.size(1), s.index, 0,
                p.ids, {}, {}, p.x, p.weights, s.ids, s.x, s.weights, s.counts, p.x.size(1),
                split, s.data, s.consumed, s.abort))
            throw std::runtime_error("CPU handoff queue full");
        exl3_moe_flag_wait(s.done, seq, s.abort);
    }

    void finish(const Kernel& publish, Stream stream, Packet& p, Tensor& output,
                Tensor& state, int64_t serial) override {
        auto& s = *slot;
        if (p.x.size(0) > 1) {
            publish.launch(stream, s.out, p.mass.data_ptr(), output.data_ptr(),
                           state.data_ptr(), serial, p.weights.data_ptr());
            exl3_moe_flag_write(s.consumed, s.seq);
            return;
        }
        check(hipMemcpyAsync(result.data_ptr(), reinterpret_cast<void*>(s.out),
                             result.nbytes(), hipMemcpyHostToDevice, stream));
        exl3_moe_flag_write(s.consumed, s.seq);
        Route::finish(publish, stream, p, output, state, serial);
    }
};

struct PeerRoute final : Route {
    BC_BlockSparseMLP* block;
    std::unique_ptr<Event> returned;
    PeerRoute(int index, std::array<Tensor, 4> tensors, std::array<Address, 3> kernel,
              BC_BlockSparseMLP* expert)
        : Route(index, tensors, kernel), block(expert) {}

    void execute(Packet& p, Stream stream) override {
        {
            int device = p.x.get_device();
            c10::cuda::CUDAGuard guard(device);
            if (!returned) returned = std::make_unique<Event>();
            auto remote = c10::hip::getCurrentHIPStream(device).stream();
            p.ready.wait(remote);
            block->run_bszN(p.x, p.ids, p.weights, false, true);
            returned->record(remote);
        }
        returned->wait(stream);
    }
};
}
