#include "../src/ds4/ds4_pcie.hpp"

#include <barrier>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>

int main() {
    namespace fs = std::filesystem;
    namespace pcie = maya::ds4::pcie;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("ds4_os_test-" + std::to_string(stamp));
    if (!fs::create_directory(dir)) return 1;

    const auto file = (dir / "lane-times.txt").string();
    constexpr int writes = 32;
    std::barrier start(2);
    const auto write = [&](const std::string& prefix) {
        for (int index = 0; index < writes; ++index) {
            start.arrive_and_wait();
            pcie::cal_put(file, prefix + std::to_string(index), std::to_string(index), maya::ds4::os::replace_file);
        }
    };
    std::thread first(write, "first-");
    std::thread second(write, "second-");
    first.join();
    second.join();

    bool ok = fs::exists(file + ".lock");
    for (const char* prefix : {"first-", "second-"}) {
        for (int index = 0; index < writes; ++index) {
            const auto key = prefix + std::to_string(index);
            if (pcie::cal_get(file, key) != std::to_string(index)) {
                std::fprintf(stderr, "ds4_os_test: lost record %s\n", key.c_str());
                ok = false;
            }
        }
    }
    fs::remove(file);
    fs::remove(file + ".lock");
    std::error_code cleanup_error;
    fs::remove(dir, cleanup_error);
    if (!ok || cleanup_error) return 1;
    std::puts("ds4_os_test: 64 concurrent calibration writes preserved");
    return 0;
}
