#pragma once
#include <pthread.h>
#include <c10/core/InferenceMode.h>
#include <ATen/ops/empty.h>
#include "bitmap.h"
#include "slot_wait.h"

namespace moemma {
struct Reader {
    Stream stream;
    std::unordered_map<int,std::shared_ptr<BitmapEngine>> engines;
    std::thread thread;
    explicit Reader(Address handle) : stream(reinterpret_cast<Stream>(handle)) {}
};

class Readers {
    SlotWait slot_wait;
    int device;
    std::vector<std::unique_ptr<Reader>> workers;
    std::mutex mutex;
    std::condition_variable changed;
    std::exception_ptr failure;
    bool stopping = false;
    std::shared_ptr<Span> current;
    uint64_t sequence = 0;
    int channel = 0;

    void validate() {
        if (failure) std::rethrow_exception(failure);
        if (stopping) throw std::runtime_error("Worker exchange closed");
    }

    void listen(Reader& reader, int cpu) {
        try {
            if (cpu >= 0 && cpu < CPU_SETSIZE) {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                CPU_SET(cpu, &mask);
                pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
            }
            c10::InferenceMode inference;
            check(hipSetDevice(device));
            c10::hip::setCurrentHIPStream(c10::hip::getStreamFromExternal(reader.stream, device));
            uint64_t seen = 0;
            while (true) {
                std::shared_ptr<Span> span;
                std::unique_lock lock(mutex);
                changed.wait(lock, [&]{ return stopping || failure || (current && seen != sequence); });
                if (stopping || failure) return;
                seen = sequence;
                auto it = reader.engines.find(channel);
                if (it == reader.engines.end()) continue;
                span = current;
                ++span->readers;
                lock.unlock();
                span->ready.wait(reader.stream);
                it->second->run(*span, reader.stream);
                // Only this reader owns its scratch. Sample the latest span once it is free.
                auto status = hipStreamQuery(reader.stream);
                while (status == hipErrorNotReady) {
                    std::this_thread::yield();
                    status = hipStreamQuery(reader.stream);
                }
                check(status);
                lock.lock();
                --span->readers;
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            failure = std::current_exception();
            changed.notify_all();
        }
    }

    void stop() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        changed.notify_all();
        for (auto& worker : workers)
            if (worker->thread.joinable()) worker->thread.join();
    }

public:
    explicit Readers(int index) : device(index) {}
    ~Readers() { stop(); }

    void add(size_t index, Address stream, int key, std::shared_ptr<BitmapEngine> engine) {
        if (index == workers.size()) workers.push_back(std::make_unique<Reader>(stream));
        auto& reader = workers.at(index);
        reader->engines.emplace(key, std::move(engine));
    }

    void start(const std::vector<int>& cpus) {
        for (size_t i = 0; i < workers.size(); ++i) {
            auto& worker = *workers[i];
            worker.thread = std::thread(&Readers::listen, this, std::ref(worker), cpus.at(i));
        }
    }

    void publish(int key, std::shared_ptr<Span> span, Address stream) {
        std::unique_lock lock(mutex);
        validate();
        if (span->readers) throw std::runtime_error("Order span still in use");
        span->ready.record(reinterpret_cast<Stream>(stream));
        current.swap(span);
        channel = key;
        sequence += current->orders.size(0);
        lock.unlock();
        changed.notify_all();
    }

    bool retire(const std::shared_ptr<Span>& span) {
        std::lock_guard lock(mutex);
        if (current == span) {
            current.reset();
        }
        return !span->readers;
    }

    void check_health() {
        std::lock_guard lock(mutex);
        validate();
    }

    void observe(const Span& span, const Tensor& expected) {
        if (!span.available.is_cpu() || !expected.is_cpu() ||
            expected.numel() != span.available.size(0))
            throw std::invalid_argument("Expected one mapped count per row");
        auto counts = expected.data_ptr<int32_t>();
        auto flags = span.available.data_ptr<float>();
        auto width = span.available.size(1);
        auto status = hipEventQuery(span.ready.handle);
        while (status == hipErrorNotReady) {
            std::this_thread::yield();
            status = hipEventQuery(span.ready.handle);
        }
        check(status);
        for (int row = 0; row < expected.numel(); ++row) {
            int count = counts[row];
            if (count < 0 || count > width) throw std::runtime_error("Invalid slot count");
            for (int pick = 0; pick < count; ++pick)
                slot_wait.wait(flags + row * width + pick, [this] { check_health(); });
        }
    }

    void close() {
        stop();
        for (auto& worker : workers) check(hipStreamSynchronize(worker->stream));
        if (failure) std::rethrow_exception(failure);
    }
};
}
