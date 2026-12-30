#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <condition_variable>
#include <thread>
#include "transport.h"
#include "cpu_queue.h"
#include "readers.h"

namespace moemma {
struct Job {
    std::shared_ptr<Route> route;
    Packet* packet = nullptr;
    int64_t serial = 0;
    bool required = false;
};

// One pending packet is replaceable. The other two stay private until the
// stream passes the corresponding publication, even if the CPU runs ahead.
class Lane {
    std::array<std::unique_ptr<Packet>, 3> packets;
    int next = 0;
    int last = -1;
    int64_t serial = 0;
    int64_t submitted = 0;
    Job pending;
    bool active = false;
    bool stopping = false;
    std::exception_ptr error;
    std::mutex mutex;
    std::condition_variable changed;
    Tensor output, state;
    Kernel publish;
    Stream stream;
    std::thread thread;

    void check_error() const {
        if (error) std::rethrow_exception(error);
    }

    Job take() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&]{ return stopping || pending.route; });
        if (!pending.route) return {};
        active = true;
        next = (next+1) % packets.size();
        return std::exchange(pending, {});
    }

    void run() {
        try {
            int device = output.get_device();
            check(hipSetDevice(device));
            c10::hip::setCurrentHIPStream(c10::hip::getStreamFromExternal(stream, device));
            Packet* previous = nullptr;
            void* previous_result = nullptr;
            while (true) {
                auto job = take();
                if (!job.route) break;
                auto& packet = *job.packet;
                // Peer packets are independent. Consecutive orders for the same
                // result buffer must still serialize with its last publication.
                auto result = job.route->result.data_ptr();
                if (previous && result == previous_result) {
                    previous->done.recycle();
                    previous = nullptr;
                }
                previous_result = result;
                job.route->execute(packet, stream);
                job.route->finish(publish, stream, packet, output, state, job.serial);
                packet.done.record(stream);
                {
                    std::lock_guard lock(mutex);
                    submitted = job.serial;
                    ++completed;
                    if (job.required) changed.notify_all();
                }
                if (previous) previous->done.recycle();
                previous = &packet;
                {
                    std::lock_guard lock(mutex);
                    active = false;
                    changed.notify_all();
                }
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            error = std::current_exception();
            changed.notify_all();
        }
    }

    void stop() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
            changed.notify_all();
        }
        if (thread.joinable()) thread.join();
    }

public:
    std::atomic<int64_t> skipped{0}, completed{0};
    Lane(std::array<std::array<Tensor,4>,3> buffers, Tensor out, Tensor signal,
         std::array<Address,3> kernel, Address target)
        : output(out), state(signal), publish(kernel), stream(reinterpret_cast<Stream>(target)) {
        for (int i = 0; i < 3; ++i) packets[i] = std::make_unique<Packet>(buffers[i]);
        thread = std::thread([this]{ run(); });
    }

    ~Lane() {
        if (thread.joinable()) {
            stop();
            (void)hipStreamSynchronize(stream);
        }
    }

    void submit(std::shared_ptr<Route> route, Address input, Address main_stream, bool required) {
        auto main = reinterpret_cast<Stream>(main_stream);
        std::lock_guard lock(mutex);
        check_error();
        if (stopping || pending.required) throw std::runtime_error("Invalid worker order");
        if (pending.route) ++skipped;
        auto& p = *packets[next];
        ++serial;
        if (required || last < 0 || route->layer <= last) serial += int64_t{1} << 32;
        last = required ? -1 : route->layer;
        route->snapshot.launch(main, input, route->ids.data_ptr(), route->weights.data_ptr(),
                               route->mass.data_ptr(), p.x.data_ptr(), p.ids.data_ptr(),
                               p.weights.data_ptr(), p.mass.data_ptr(), state.data_ptr(), serial);
        p.ready.record(main);
        pending = {std::move(route), &p, serial, required};
        changed.notify_one();
    }

    void join() {
        std::unique_lock lock(mutex);
        if (!changed.wait_for(lock, std::chrono::seconds(30), [&]{return error || submitted == serial;}))
            throw std::runtime_error("Worker publication enqueue timed out");
        check_error();
    }

    void drain() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&]{ return error || (!pending.route && !active); });
        last = -1;
        lock.unlock();
        check(hipStreamSynchronize(stream));
        check_error();
    }

    void close() {
        stop();
        check(hipStreamSynchronize(stream));
        check_error();
    }
};
}

PYBIND11_MODULE(_moemma_dispatch, m) {
    using namespace moemma;
    using K = std::array<Address,3>;
    using T = std::array<Tensor,4>;
    using Release = py::call_guard<py::gil_scoped_release>;
    using Programs = std::array<Code,2>;
    using Shape = std::array<int,5>;
    py::class_<Span,std::shared_ptr<Span>>(m,"Span")
        .def(py::init<Tensor,Tensor,Tensor>());
    py::class_<BitmapEngine,std::shared_ptr<BitmapEngine>>(m,"BitmapEngine");
    py::class_<HostBitmap,BitmapEngine,std::shared_ptr<HostBitmap>>(m,"HostBitmap")
        .def(py::init<Scratch,Programs,Shape,Tensor,std::array<Address,5>>());
    py::class_<PeerBitmap,BitmapEngine,std::shared_ptr<PeerBitmap>>(m,"PeerBitmap")
        .def(py::init<Scratch,Programs,Shape,BC_BlockSparseMLP*,Tensor,Code>(), py::keep_alive<1,5>());
    py::class_<CpuBitmap,BitmapEngine,std::shared_ptr<CpuBitmap>>(m,"CpuBitmap")
        .def(py::init<Scratch,Programs,Shape,std::shared_ptr<CpuSlot>,int>());
    py::class_<Readers>(m,"Readers")
        .def(py::init<int>())
        .def("add",&Readers::add)
        .def("start",&Readers::start)
        .def("publish",&Readers::publish)
        .def("retire",&Readers::retire)
        .def("check_health",&Readers::check_health)
        .def("observe",&Readers::observe,Release())
        .def("close",&Readers::close,Release());
    py::class_<ReturnSlot>(m, "ReturnSlot")
        .def(py::init<std::array<Address,8>,int64_t,Tensor>());
    py::class_<CpuOrder>(m, "CpuOrder")
        .def(py::init<int,int,std::array<Tensor,3>,K>());
    py::class_<CpuQueue>(m, "CpuQueue")
        .def(py::init<std::vector<ReturnSlot>,Address,Address,T,K,Address>())
        .def("submit",&CpuQueue::submit)
        .def("drain",&CpuQueue::drain,Release())
        .def("close",&CpuQueue::drain,Release())
        .def_readonly("completed",&CpuQueue::completed)
        .def_readonly("skipped",&CpuQueue::skipped);
    py::class_<CpuSlot, std::shared_ptr<CpuSlot>>(m, "CpuSlot")
        .def(py::init<std::array<Address,9>, int, int64_t, Tensor>());
    py::class_<Route,std::shared_ptr<Route>>(m,"Route");
    py::class_<CpuRoute,Route,std::shared_ptr<CpuRoute>>(m,"CpuRoute")
        .def(py::init<int,T,K,std::shared_ptr<CpuSlot>,int>());
    py::class_<PeerRoute,Route,std::shared_ptr<PeerRoute>>(m,"PeerRoute")
        .def(py::init<int,T,K,BC_BlockSparseMLP*>(), py::keep_alive<1,5>());
    py::class_<Lane>(m,"Lane")
        .def(py::init<std::array<T,3>,Tensor,Tensor,K,Address>())
        .def("submit",&Lane::submit)
        .def("join",&Lane::join,Release())
        .def("drain",&Lane::drain,Release())
        .def("close",&Lane::close,Release())
        .def_property_readonly("skipped",[](Lane& lane){return lane.skipped.load();})
        .def_property_readonly("completed",[](Lane& lane){return lane.completed.load();});
}
