#pragma once
#include <thread>
#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace moemma {
class SlotWait {
    static constexpr unsigned spins = 128;
    static constexpr unsigned timeout_ticks = 65536;
    static constexpr unsigned enable_timer = 2;

#if defined(__x86_64__) || defined(__i386__)
    static bool supports_monitor() {
        unsigned eax, ebx, ecx, edx;
        return __get_cpuid(0x80000001, &eax, &ebx, &ecx, &edx) && (ecx & bit_MWAITX);
    }

    const bool can_monitor = supports_monitor();

    __attribute__((target("mwaitx"))) static void sleep_until_write(float* slot) {
        __builtin_ia32_monitorx(slot, 0, 0);
        // A write can arrive between the last spin and arming the monitor.
        if (*static_cast<volatile float*>(slot) != 1.f)
            __builtin_ia32_mwaitx(enable_timer, 0, timeout_ticks);
    }
#endif

public:
    template<class HealthCheck>
    void wait(float* slot, HealthCheck check_health) const {
        const volatile float* flag = slot;
        unsigned attempts = 0;
        while (*flag != 1.f) {
#if defined(__x86_64__) || defined(__i386__)
            if (can_monitor && attempts >= spins) {
                sleep_until_write(slot);
                if (++attempts % 64 == 0) check_health();
                continue;
            }
            __builtin_ia32_pause();
#endif
            if (++attempts % 4096 == 0) {
                check_health();
                std::this_thread::yield();
            }
        }
    }
};
}
