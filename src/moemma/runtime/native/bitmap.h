#pragma once
#include "transport.h"
#include <ATen/core/CachingHostAllocator.h>

namespace moemma {
using Code = std::array<Address, 3>;
using Scratch = std::array<Tensor, 5>;

struct Span {
    Tensor orders, outputs, available;
    Event ready;
    int readers = 0;
    Span(Tensor packets, Tensor vectors, Tensor flags)
        : orders(packets), outputs(vectors), available(flags) {
        if (!available.is_cpu()) return;
        // The merge can still read mapped flags after the host releases the frame.
        auto stream = c10::hip::getCurrentHIPStream(orders.get_device());
        auto allocator = at::getHostAllocator(at::kCUDA);
        const auto& storage = available.storage();
        const auto& allocation = storage.data_ptr();
        auto context = allocation.get_context();
        if (!allocator->record_event(available.data_ptr(), context, stream.unwrap()))
            throw std::runtime_error("Cannot protect mapped slot flags during GPU reduction");
    }
};

struct BitmapEngine {
    Tensor table, x, ids, units, slots;
    Kernel decode, write;
    int first, mask, bank, rows, k;

    BitmapEngine(Scratch scratch, std::array<Code,2> kernels, std::array<int,5> shape)
        : table(scratch[0]), x(scratch[1]), ids(scratch[2]), units(scratch[3]),
          slots(scratch[4]), decode(kernels[0]), write(kernels[1]),
          first(shape[0]), mask(shape[1]), bank(shape[2]), rows(shape[3]), k(shape[4]) {}
    virtual ~BitmapEngine() = default;
    virtual void run(Span& frame, Stream stream) = 0;

    void read(Span& frame, Stream stream, int start) {
        auto input = reinterpret_cast<Address>(frame.orders.data_ptr()) + start * frame.orders.stride(0);
        int active = std::min<int>(rows, frame.orders.size(0) - start);
        decode.grid(stream, rows, input, input + mask, input + bank, table.data_ptr(),
                    x.data_ptr(), ids.data_ptr(), units.data_ptr(), slots.data_ptr(), active, first);
    }
};

struct CpuBitmap final : BitmapEngine {
    std::shared_ptr<CpuSlot> slot;
    int layer;
    CpuBitmap(Scratch scratch, std::array<Code,2> kernels, std::array<int,5> shape,
              std::shared_ptr<CpuSlot> channel, int index)
        : BitmapEngine(scratch, kernels, shape), slot(channel), layer(index) {}

    void post(Stream stream, int picks) {
        auto& s = *slot;
        // The two producer/consumer cache lines precede the EXL3 job ring.
        auto ring = s.base + MOE_CTRL_JOBS_OFFSET;
        auto head = reinterpret_cast<uint32_t*>(ring - 64);
        auto tail = reinterpret_cast<uint32_t*>(ring - 128);
        uint32_t next = *tail;
        if (next - __atomic_load_n(head, __ATOMIC_ACQUIRE) >= MOE_JOB_RING - 4) {
            check(hipStreamSynchronize(stream));
            if (next - __atomic_load_n(head, __ATOMIC_ACQUIRE) >= MOE_JOB_RING - 4)
                throw std::runtime_error("CPU handoff ring did not drain");
        }
        MoeJob& job = reinterpret_cast<MoeJob*>(ring)[next % MOE_JOB_RING];
        ++s.seq;
        job.seq = uint32_t(s.seq);
        job.seq_hi = uint32_t(uint64_t(s.seq) >> 32);
        job.layer = layer;
        job.rows = picks;
        job.topk = 1;
        job.slot = s.index;
        job.kind = MOE_JOB_KIND_COMPUTE_GATED;
        __atomic_store_n(tail, next + 1, __ATOMIC_RELEASE);
    }

    void run(Span& frame, Stream stream) override {
        auto& s = *slot;
        for (int start = 0; start < frame.orders.size(0); start += rows) {
            int active = std::min<int>(rows, frame.orders.size(0) - start);
            auto input = reinterpret_cast<Address>(frame.orders.data_ptr()) + start * frame.orders.stride(0);
            post(stream, active*k);
            decode.grid(stream, active, input, input + mask, input + bank, table.data_ptr(),
                        s.x, s.ids, s.weights, slots.data_ptr(), active, first);
            exl3_moe_flag_write(s.data, s.seq);
            exl3_moe_flag_wait(s.done, s.seq, s.abort);
            write.grid(stream, active*k, s.out, slots.data_ptr(), frame.outputs.data_ptr(),
                       frame.available.data_ptr());
        }
    }
};

struct HostBitmap final : BitmapEngine {
    using Status = int (*)(void*);
    hipHostFn_t execute;
    Status status;
    void *job, *worker, *source;
    Tensor orders;

    HostBitmap(Scratch scratch, std::array<Code,2> kernels, std::array<int,5> shape,
               Tensor host, std::array<Address,5> addresses)
        : BitmapEngine(scratch, kernels, shape),
          execute(reinterpret_cast<hipHostFn_t>(addresses[0])),
          status(reinterpret_cast<Status>(addresses[1])),
          job(reinterpret_cast<void*>(addresses[2])), worker(reinterpret_cast<void*>(addresses[3])),
          source(reinterpret_cast<void*>(addresses[4])), orders(host) {}

    void run(Span& frame, Stream stream) override {
        if (int error = status(worker))
            throw std::runtime_error("Worker callback failed with code " + std::to_string(error));
        auto stride = frame.orders.stride(0);
        auto data = frame.orders.data_ptr<uint8_t>();
        for (int start = 0; start < frame.orders.size(0); start += rows) {
            int count = std::min<int>(rows, frame.orders.size(0) - start);
            read(frame, stream, start);
            auto input = data + start*stride;
            if (count < rows) {
                auto padded = static_cast<uint8_t*>(x.data_ptr());
                check(hipMemcpyAsync(padded, input, count*stride, hipMemcpyDeviceToDevice, stream));
                check(hipMemsetAsync(padded + count*stride, 0, (rows-count)*stride, stream));
                input = padded;
            }
            check(hipMemcpyAsync(orders.data_ptr(), input, rows*stride,
                                 hipMemcpyDeviceToHost, stream));
            check(hipLaunchHostFunc(stream, execute, job));
            write.grid(stream, count*k, source, slots.data_ptr(), frame.outputs.data_ptr(),
                       frame.available.data_ptr());
        }
    }
};

struct PeerBitmap final : BitmapEngine {
    BC_BlockSparseMLP* block;
    Tensor vectors, receipts;
    Kernel release;
    Event cleared;
    std::unique_ptr<Event> returned;
    PeerBitmap(Scratch scratch, std::array<Code,2> kernels, std::array<int,5> shape,
               BC_BlockSparseMLP* expert, Tensor outputs, Code finish)
        : BitmapEngine(scratch, kernels, shape), block(expert), vectors(outputs), release(finish) {}

    void run(Span& frame, Stream stream) override {
        int count = frame.available.numel();
        if (!receipts.defined() || receipts.numel() < count) {
            receipts = at::empty({count}, frame.outputs.options().dtype(at::kInt));
            check(hipMemsetAsync(receipts.data_ptr(), 0, count*sizeof(int), stream));
        }
        cleared.record(stream);
        {
            int device = x.get_device();
            c10::cuda::CUDAGuard guard(device);
            auto remote = c10::hip::getCurrentHIPStream(device).stream();
            if (!returned) returned = std::make_unique<Event>();
            cleared.wait(remote);
            for (int start = 0; start < frame.orders.size(0); start += rows) {
                read(frame, remote, start);
                block->run_bszN(x, ids, units, false, true);
                write.grid(remote, rows*k, vectors.data_ptr(), slots.data_ptr(),
                           frame.outputs.data_ptr(), receipts.data_ptr());
            }
            returned->record(remote);
        }
        returned->wait(stream);
        release.grid(stream, (count+127)/128, receipts.data_ptr(), frame.available.data_ptr(), count);
    }
};
}
