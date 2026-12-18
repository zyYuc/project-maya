// tests/ds4_env_guard_test.cpp - maya-ds4 启动期 DS4_* 环境变量防呆校验的轻量单测（纯 host C++，不依赖 GPU / CUDA / HIP）。
//
// 直接包含 src/ds4/ds4_env_guard.hpp 测试纯函数逻辑：白名单完整性（有序、无重复、前缀正确）、
// 已知/未知变量识别、MAYA_DS4_* 前缀归一化、DS4_EXL3_NT<dev> 动态后缀、编辑距离建议、逃生开关
// DS4_ALLOW_UNKNOWN_ENV 的各种取值以及边界环境表条目。
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ds4_env_guard.hpp"

#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

using maya::ds4::env_guard::check_env_table;
using maya::ds4::env_guard::closest_known;
using maya::ds4::env_guard::edit_distance;
using maya::ds4::env_guard::has_device_suffix;
using maya::ds4::env_guard::is_known;
using maya::ds4::env_guard::kKnownEnvCount;
using maya::ds4::env_guard::kKnownEnvNames;
using maya::ds4::env_guard::scan_env_table;

namespace {

// 构造一个假的 NULL 结尾环境表（"NAME=value"），用于驱动纯函数扫描
struct FakeEnv {
    std::vector<std::string> storage;
    std::vector<char*> table;

    explicit FakeEnv(std::initializer_list<const char*> entries) {
        storage.reserve(entries.size());
        for (const char* e : entries) storage.emplace_back(e);
        table.reserve(storage.size() + 1);
        for (std::string& s : storage) table.push_back(s.data());
        table.push_back(nullptr);
    }
    char* const* data() const { return table.data(); }
};

// 运行一次校验并抓取打印到 out 的文本，返回退出码（rc）与输出（out）
std::string run_check(const FakeEnv& env, int& rc) {
    std::FILE* f = std::tmpfile();
    assert(f != nullptr);
    rc = check_env_table(env.data(), f);
    std::rewind(f);
    std::string out;
    char buf[512];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return out;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

}  // namespace

int main() {
    // ---- 1. 白名单本身：前缀、数量、严格有序、关键动态读取变量在表内 ----
    assert(kKnownEnvCount >= 450);
    for (size_t i = 0; i < kKnownEnvCount; ++i) {
        assert(kKnownEnvNames[i].size() > 4);
        assert(kKnownEnvNames[i].compare(0, 4, "DS4_") == 0);
        if (i > 0) assert(kKnownEnvNames[i - 1] < kKnownEnvNames[i]);   // 严格升序 + 无重复
    }
    assert(is_known("DS4_ALLOW_UNKNOWN_ENV"));
    assert(is_known("DS4_REUSE_CHECK"));
    assert(is_known("DS4_HELPER_RECENT_FILLS"));   // ds4_env(k) 名字列表里的动态读取项
    assert(is_known("DS4_HELPER_RECENT_NEED"));
    assert(is_known("DS4_HELPER_RECENT_WIN"));
    assert(is_known("DS4_COPY_SWAP"));             // cs_env("COPY_SWAP") 前缀拼接项
    assert(is_known("DS4_COPY_SWAP_MARGIN"));
    assert(is_known("DS4_COPY_SWAP_EVERY"));
    assert(is_known("DS4_SLOT_RAM_GB"));           // k = "MAYA_DS4_SLOT_RAM_GB" 的归一化项
    assert(is_known("DS4_FAST_IQ1M"));             // iq1v_disabled_by_env() 封装读取项
    assert(is_known("DS4_VEC4_POST"));             // kern_prompt_fast() 封装读取项
    assert(is_known("DS4_EXL3_NT"));               // 设备后缀变量的基础名
    assert(!is_known("DS4_NOT_A_REAL_SETTING"));

    // ---- 2. 白名单每一项：裸名与 MAYA_ 前缀形式都必须放行 ----
    for (size_t i = 0; i < kKnownEnvCount; ++i) {
        const std::string bare(kKnownEnvNames[i]);
        // DS4_ALLOW_UNKNOWN_ENV 本身也在白名单里；这里用 "=0" 保持逃生开关关闭，其余用 "=1"
        const std::string val = bare == "DS4_ALLOW_UNKNOWN_ENV" ? "=0" : "=1";
        const std::string e1 = bare + val;
        const std::string e2 = "MAYA_" + bare + val;
        FakeEnv env{e1.c_str(), e2.c_str()};
        const auto r = scan_env_table(env.data());
        assert(r.unknown.empty());
        assert(!r.allow_unknown);
    }

    // ---- 3. DS4_EXL3_NT<dev> 动态设备后缀规则 ----
    assert(has_device_suffix("DS4_EXL3_NT0"));
    assert(has_device_suffix("DS4_EXL3_NT63"));
    assert(!has_device_suffix("DS4_EXL3_NT"));
    assert(!has_device_suffix("DS4_EXL3_NTX"));
    assert(!has_device_suffix("DS4_EXL3_NT2X"));
    assert(!has_device_suffix("DS4_EXL3_NT_2"));
    {
        FakeEnv env{"DS4_EXL3_NT=1", "DS4_EXL3_NT0=1", "DS4_EXL3_NT12=2", "MAYA_DS4_EXL3_NT63=3"};
        assert(scan_env_table(env.data()).unknown.empty());
    }
    {
        FakeEnv env{"DS4_EXL3_NTFOO=1", "MAYA_DS4_EXL3_NT2X=1", "DS4_EXL3_NT_2=1"};
        const auto r = scan_env_table(env.data());
        assert(r.unknown.size() == 3);
        assert(r.unknown[0].bare == "DS4_EXL3_NTFOO");
        assert(r.unknown[1].bare == "DS4_EXL3_NT2X");
        assert(r.unknown[2].bare == "DS4_EXL3_NT_2");
    }

    // ---- 4. 非 DS4_ 前缀变量一律跳过，不误伤 ----
    {
        FakeEnv env{"PATH=/usr/bin", "MAYA_MODEL=/models/x", "MAYA_HOST=192.168.5.227", "MAYA_PORT=8000",
                    "MAYA_MIXED_HELPER=1", "MAYA_MIXED_MARGIN_GB=2", "STRATA_DS4_REUSE_CHECK=1", "DS4=1",
                    "DS4X=1", "MAYA_DS4=1", "MAYA_DS4X=1", "ds4_reuse_check=1", "XDS4_FOO=1", "CUBLAS_WORKSPACE_CONFIG=:4096:8"};
        const auto r = scan_env_table(env.data());
        assert(r.unknown.empty());
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 0);
        assert(out.empty());
    }

    // ---- 5. 未知变量：完整收集、保留原始 key、裸名归一化、给出最近合法变量建议 ----
    {
        FakeEnv env{"DS4_REUSE_CHCEK=1", "MAYA_DS4_TOTALLY_BOGUS_VAR=1", "DS4_REUSE_CHECK=1", "PATH=/bin"};
        const auto r = scan_env_table(env.data());
        assert(r.unknown.size() == 2);
        assert(!r.allow_unknown);
        assert(r.unknown[0].key == "DS4_REUSE_CHCEK");
        assert(r.unknown[0].bare == "DS4_REUSE_CHCEK");
        assert(r.unknown[0].suggestion == "DS4_REUSE_CHECK");
        assert(r.unknown[1].key == "MAYA_DS4_TOTALLY_BOGUS_VAR");
        assert(r.unknown[1].bare == "DS4_TOTALLY_BOGUS_VAR");
        assert(r.unknown[1].suggestion.empty());

        int rc = 0;
        const std::string out = run_check(env, rc);
        assert(rc == 2);
        assert(contains(out, "unknown DS4_* / MAYA_DS4_* environment variable(s) detected"));
        assert(contains(out, "DS4_REUSE_CHCEK (did you mean DS4_REUSE_CHECK?)"));
        assert(contains(out, "MAYA_DS4_TOTALLY_BOGUS_VAR (no close match in the DS4_* whitelist)"));
        assert(contains(out, "startup aborted"));
        assert(contains(out, "DS4_ALLOW_UNKNOWN_ENV=1"));
    }

    // ---- 6. 逃生开关 DS4_ALLOW_UNKNOWN_ENV：非空且不为 "0" 才放行 ----
    {
        // "1"：只警告不终止
        FakeEnv env{"DS4_REUSE_CHCEK=1", "DS4_ALLOW_UNKNOWN_ENV=1"};
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 0);
        assert(contains(out, "DS4_REUSE_CHCEK (did you mean DS4_REUSE_CHECK?)"));
        assert(contains(out, "warning: continuing because DS4_ALLOW_UNKNOWN_ENV is set"));
        assert(!contains(out, "startup aborted"));
    }
    {
        // 任意非空且非 "0" 的值都放行（如 yes）
        FakeEnv env{"DS4_NOPE=1", "DS4_ALLOW_UNKNOWN_ENV=yes"};
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 0);
        assert(contains(out, "warning"));
    }
    {
        // "0"：视为关闭，终止
        FakeEnv env{"DS4_NOPE=1", "DS4_ALLOW_UNKNOWN_ENV=0"};
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 2);
        assert(contains(out, "startup aborted"));
    }
    {
        // 空串：视为关闭，终止
        FakeEnv env{"DS4_NOPE=1", "DS4_ALLOW_UNKNOWN_ENV="};
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 2);
        assert(contains(out, "startup aborted"));
    }
    {
        // MAYA_DS4_ALLOW_UNKNOWN_ENV 同样生效
        FakeEnv env{"DS4_NOPE=1", "MAYA_DS4_ALLOW_UNKNOWN_ENV=1"};
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 0);
        assert(contains(out, "warning"));
    }
    {
        // 两个名字都设时 MAYA_ 前缀优先（与 ds4_env 的查找顺序一致）：MAYA_=0 覆盖 DS4_=1 -> 终止
        FakeEnv env{"DS4_NOPE=1", "DS4_ALLOW_UNKNOWN_ENV=1", "MAYA_DS4_ALLOW_UNKNOWN_ENV=0"};
        int rc = 99;
        (void) run_check(env, rc);
        assert(rc == 2);
    }
    {
        // 反之 MAYA_=1 覆盖 DS4_=0 -> 放行
        FakeEnv env{"DS4_NOPE=1", "DS4_ALLOW_UNKNOWN_ENV=0", "MAYA_DS4_ALLOW_UNKNOWN_ENV=1"};
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 0);
        assert(contains(out, "warning"));
    }
    {
        // 没有未知变量时，即使设了逃生开关也不打印任何东西
        FakeEnv env{"DS4_REUSE_CHECK=1", "DS4_ALLOW_UNKNOWN_ENV=1"};
        int rc = 99;
        const std::string out = run_check(env, rc);
        assert(rc == 0);
        assert(out.empty());
    }

    // ---- 7. 边界条目：NULL 表、无 '='、空变量名、仅有前缀 ----
    {
        std::FILE* f = std::tmpfile();
        assert(f != nullptr);
        assert(check_env_table(nullptr, f) == 0);
        std::fclose(f);
    }
    {
        FakeEnv env{"NO_EQUALS_ENTRY", "=1", "DS4_=1", "MAYA_DS4_=1"};
        const auto r = scan_env_table(env.data());
        assert(r.unknown.size() == 2);
        assert(r.unknown[0].key == "DS4_");
        assert(r.unknown[0].bare == "DS4_");
        assert(r.unknown[1].key == "MAYA_DS4_");
        assert(r.unknown[1].bare == "DS4_");
    }

    // ---- 8. 编辑距离与建议辅助函数 ----
    assert(edit_distance("", "") == 0);
    assert(edit_distance("abc", "abc") == 0);
    assert(edit_distance("DS4_REUSE_CHCEK", "DS4_REUSE_CHECK") == 2);
    assert(edit_distance("DS4_HELPER_PROMPT_BACH", "DS4_HELPER_PROMPT_BATCH") == 1);
    assert(closest_known("DS4_REUSE_CHCEK") == "DS4_REUSE_CHECK");
    assert(closest_known("DS4_HELPER_PROMPT_BACH") == "DS4_HELPER_PROMPT_BATCH");
    assert(closest_known("DS4_TYPO").empty());   // 短名字距离阈值 2，避免给出毫不相干的建议
    assert(closest_known("DS4_ZZZZZZZZZZZZZZZZZZZZZZZZ").empty());

    std::printf("ds4_env_guard_test: all checks passed (%zu known DS4_* names)\n", kKnownEnvCount);
    return 0;
}
