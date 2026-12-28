// src/ds4/ds4_env_guard.hpp - maya-ds4 启动期的 DS4_* / MAYA_DS4_* 环境变量严格防呆校验（纯 host 头文件，无 GPU 依赖）。
//
// 目的：进程环境里一旦出现未知的 DS4_* 或 MAYA_DS4_* 变量，立刻明确报错并退出，避免拼错或版本升级后被剥离的
// 变量“悄悄不生效、跑完基准才发现白跑”。非 DS4_ 前缀的变量（如 MAYA_MODEL、MAYA_HOST、MAYA_PORT、
// MAYA_MIXED_HELPER 等）不在拦截范围内。
//
// 约定：
//   * 白名单按裸名 DS4_* 维护，与 ds4_env() 的查找顺序一致（ds4_env("DS4_FOO") 依次查 MAYA_DS4_FOO 和 DS4_FOO）。
//     校验时若环境变量名以 MAYA_DS4_ 开头，剥去 MAYA_ 前缀得到裸名后再查表；以 DS4_ 开头则直接查表。
//   * DS4_EXL3_NT<dev> 是代码里动态拼接的带设备序号后缀的变量（src/kernels/cuda/exl3.cu 的 exl3_nt()），
//     由 is_known() 按“DS4_EXL3_NT + 纯数字后缀”单独放行。
//   * 逃生开关 DS4_ALLOW_UNKNOWN_ENV：非空且不等于 "0" 时只打印 stderr 警告并继续启动；未设置、空串或 "0" 时
//     直接以非零退出码终止启动。它本身也在白名单里；MAYA_DS4_ALLOW_UNKNOWN_ENV 同样生效且优先。
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
// Windows：_environ 由 <cstdlib> 提供
#elif defined(__APPLE__)
#include <crt_externs.h>   // macOS：进程环境表通过 _NSGetEnviron() 取得
#else
#include <unistd.h>
extern "C" char** environ;   // POSIX：进程环境表
#endif

namespace maya::ds4::env_guard {

// 逃生开关（裸名；MAYA_ 前缀别名同样被接受）
inline constexpr std::string_view kAllowUnknownEnv = "DS4_ALLOW_UNKNOWN_ENV";

// 合法 DS4_* 变量白名单（裸名，严格按字典序升序排列；新增合法变量时必须同步加入此表并保持有序）。
// 来源：src/ds4/、src/kernels/、serve/ 中所有 ds4_env()/getenv()/封装读取函数及其动态拼接的名字。
inline constexpr std::string_view kKnownEnvNames[] = {
    "DS4_ACT_COPY", "DS4_AHEAD",
    "DS4_AHEAD_EXL3", "DS4_AHEAD_EXTRA",
    "DS4_AHEAD_ORDER", "DS4_AI_RUN",
    "DS4_ALLOW_UNKNOWN_ENV", "DS4_APU_DEDICATED_GB",
    "DS4_AR2", "DS4_AR2_DECODE",
    "DS4_AR2_SPLIT", "DS4_ARENA_THP",
    "DS4_AR_BACK_DMA", "DS4_AR_DMA",
    "DS4_AR_F16", "DS4_AR_HOST", "DS4_AR_HOST_PIECES",
    "DS4_AR_HOST_PIN", "DS4_AR_HOST_STATS",
    "DS4_AR_HOST_THREADS", "DS4_AR_OVERLAP",
    "DS4_AR_P2P", "DS4_AR_P2P_LOG",
    "DS4_AR_POST", "DS4_AR_ZC",
    "DS4_AR_ZC_BLOCKS", "DS4_ASYNC_T",
    "DS4_ATTN_BF16", "DS4_ATTN_HEADS",
    "DS4_ATTN_MMA", "DS4_ATTN_OL",
    "DS4_ATTN_PF", "DS4_ATTN_PF_BLOCKS",
    "DS4_ATTN_PRE", "DS4_ATTN_PRE1",
    "DS4_ATTN_SHARE",
    "DS4_ATTN_SLAB_MB", "DS4_ATTN_SPLIT",
    "DS4_ATTN_V7", "DS4_ATTN_WIN_MMA",
    "DS4_ATTN_WIN_SPLIT", "DS4_ATTN_WMMA",
    "DS4_ATTN_WMMA_DEC", "DS4_BAR1_GB",
    "DS4_BATCH_MARKED_TAIL", "DS4_BENCH_REPEAT",
    "DS4_BF16_ROWS", "DS4_BF16_TC",
    "DS4_BORROW", "DS4_CACHE_BONUS",
    "DS4_CACHE_DECAY", "DS4_CACHE_INFLIGHT",
    "DS4_CACHE_MARGIN", "DS4_CACHE_THREADS",
    "DS4_CHECK_LEND", "DS4_CHECK_SWAPS",
    "DS4_CHUNK", "DS4_CHUNK_AUTO",
    "DS4_CHUNK_AUTO_MIN", "DS4_CHUNK_GFX11",
    "DS4_CHUNK_MIN", "DS4_CHUNK_PER_GROUP",
    "DS4_COMMIT_CAP_GB", "DS4_COPY_ALL",
    "DS4_COPY_DIRECT", "DS4_COPY_DROP_CACHE",
    "DS4_COPY_FAIR", "DS4_COPY_GB",
    "DS4_COPY_HUGETLB", "DS4_COPY_IDLE",
    "DS4_COPY_NUMA", "DS4_COPY_PART_MIN",
    "DS4_COPY_PIN", "DS4_COPY_PIN_RO",
    "DS4_COPY_ROOM", "DS4_COPY_SWAP",
    "DS4_COPY_SWAP_EVERY", "DS4_COPY_SWAP_MARGIN",
    "DS4_CPU_FLOW", "DS4_CPU_FLOW_CHECK",
    "DS4_CPU_LANE", "DS4_CPU_LANE_CPUS",
    "DS4_CPU_LIGHT_ORDER", "DS4_CPU_LIGHT_PREFETCH",
    "DS4_CPU_PREPARE_ROWS", "DS4_CPU_SPLIT_COLS",
    "DS4_CPU_STATS", "DS4_CPU_W16",
    "DS4_CPU_W16_CHECK", "DS4_DEBUG_DROP_BEFORE_REQ",
    "DS4_DECODE_TRIM", "DS4_DENSE_REQ",
    "DS4_DENSE_REQ_MATCH", "DS4_DISK_SKIP_AUTO",
    "DS4_DISK_SKIP_BUDGET", "DS4_DISK_SKIP_FROM",
    "DS4_DISK_SKIP_SETTLE", "DS4_DISK_SKIP_TO",
    "DS4_DISK_SKIP_W", "DS4_DISK_SKIP_WINDOW",
    "DS4_DRAFT_COST", "DS4_DRAFT_DEV",
    "DS4_DRAFT_GPU", "DS4_DRAFT_SPREAD",
    "DS4_DRAFT_VRAM", "DS4_DSPARK_CONF",
    "DS4_DSPARK_CUM", "DS4_DSPARK_DUMP",
    "DS4_DSPARK_GROUP", "DS4_DSPARK_LAZY",
    "DS4_DSPARK_MAX", "DS4_DSPARK_QTEMP",
    "DS4_DSPARK_SAMPLE", "DS4_DUMP_ACC",
    "DS4_DUMP_H", "DS4_DUMP_L",
    "DS4_DUMP_LAST", "DS4_DUMP_R",
    "DS4_DUMP_Y", "DS4_EG_CHECK",
    "DS4_EG_DEDUP", "DS4_EG_DIRECT",
    "DS4_EG_LATE", "DS4_EG_PROFILE",
    "DS4_EG_RANDOM", "DS4_EG_SHARE",
    "DS4_EG_SORT_MODE", "DS4_EG_ZONE_KB",
    "DS4_ENGRAM_CACHE_MB", "DS4_ENGRAM_PREFETCH",
    "DS4_ENGRAM_PREFETCH_CHUNKS", "DS4_ENGRAM_RAM",
    "DS4_ENGRAM_THREADS", "DS4_EXL3_DIRECT_SWAPS",
    "DS4_EXL3_GU_SPLIT", "DS4_EXL3_GU_X16",
    "DS4_EXL3_LEND", "DS4_EXL3_MV1",
    "DS4_EXL3_NT", "DS4_EXL3_PACKED_HOST",
    "DS4_EXL3_WIN_PREROT", "DS4_EXPERT_MMQ", "DS4_EXPERT_MMQ_MIN",
    "DS4_FAST_IQ1M", "DS4_FAST_IQ1S",
    "DS4_FAST_IQ2XXS", "DS4_FAT_PIECE",
    "DS4_FAT_ROWS", "DS4_FAULT_RC_FILL",
    "DS4_FIN_FOLD", "DS4_FLOW",
    "DS4_FLOW_AR_DMA", "DS4_FLOW_BUFFERED",
    "DS4_FLOW_COPY_DMA", "DS4_FLOW_DOWN_PART",
    "DS4_FLOW_DOWN_SHARE", "DS4_FLOW_HELPER",
    "DS4_FLOW_HELPER_CHECK", "DS4_FLOW_HELPER_FAIL",
    "DS4_FLOW_PUMP_WAIT", "DS4_FLOW_STATS",
    "DS4_FLOW_TP", "DS4_FLY_MIN_P",
    "DS4_FLY_STATS", "DS4_FLY_TOPK",
    "DS4_FLY_WINDOW", "DS4_FUSED_MOE_ACC", "DS4_FUSE_AR_POST",
    "DS4_GATE_GEMM",
    "DS4_GRAPHS", "DS4_GRAPHS_DEBUG",
    "DS4_GRAPHS_FUSE", "DS4_GRAPHS_MAX_WIN",
    "DS4_HC_FUSE", "DS4_HC_MIX_FUSED",
    "DS4_HC_MIX_ROWS", "DS4_HC_MIX_SPLIT",
    "DS4_HC_MSN", "DS4_HC_STREAM",
    "DS4_HEAD_COLS", "DS4_HELPER",
    "DS4_HELPER_CHECK", "DS4_HELPER_DIRECT",
    "DS4_HELPER_DRAFT", "DS4_HELPER_EXL3",
    "DS4_HELPER_FAIL", "DS4_HELPER_GB", "DS4_HELPER_HOST_POOL",
    "DS4_HELPER_OVERLAP", "DS4_HELPER_PROMPT",
    "DS4_HELPER_PROMPT_BATCH", "DS4_HELPER_PROMPT_F16",
    "DS4_HELPER_RATES", "DS4_HELPER_RECENT",
    "DS4_HELPER_RECENT_FILLS", "DS4_HELPER_RECENT_NEED",
    "DS4_HELPER_RECENT_WIN", "DS4_HELPER_SHARED",
    "DS4_HELPER_SKIP_MAX_EXPERTS", "DS4_HELPER_SKIP_MIN_RANK",
    "DS4_HELPER_SKIP_PROTECT_LAYERS", "DS4_HELPER_SKIP_W",
    "DS4_HIP_ATTN_SWIZZLE", "DS4_HIP_PEER_AR",
    "DS4_HIP_PEER_AR_DECODE", "DS4_HIP_SPIN_SLEEP",
    "DS4_HOST_FREE",
    "DS4_HOST_FREE_TP", "DS4_INDEX_CHECK",
    "DS4_INDEX_SDOT4", "DS4_INDEX_TC",
    "DS4_INDEX_TC_GFX12", "DS4_INPLACE_TRIM_GB",
    "DS4_INPLACE_TRIM_MS", "DS4_IO_IOCP",
    "DS4_IO_QD", "DS4_IO_QD_PRE",
    "DS4_IQ1M_PDEP", "DS4_IQ1S_ROWS",
    "DS4_IQ1_COMPACT", "DS4_IQ1_FAST_FRAG",
    "DS4_IQ1_L1G", "DS4_IQ1_PDEP",
    "DS4_IQ1_RDNA_PF", "DS4_IQ2V",
    "DS4_IQ3SV", "DS4_IQ3V",
    "DS4_IQ4V", "DS4_IQ512",
    "DS4_IQ_AHEAD", "DS4_IQ_AVX2",
    "DS4_IQ_GATHER", "DS4_IQ_LIGHT_MAX",
    "DS4_IQ_OWN", "DS4_IQ_PERSIST",
    "DS4_IQ_PF_ALL", "DS4_IQ_Q4X",
    "DS4_IQ_Q8K", "DS4_IQ_RDNA_PF",
    "DS4_IQ_RP", "DS4_IQ_TC_RM",
    "DS4_IQ_VERBOSE", "DS4_KEEP_THINKING",
    "DS4_KV_ONE", "DS4_LAND",
    "DS4_LANE_CAL", "DS4_LANE_CHECK",
    "DS4_LANE_FREE", "DS4_LANE_JOBS",
    "DS4_LANE_LPT", "DS4_LANE_PARITY",
    "DS4_LANE_PARITY_DEBUG", "DS4_LANE_PARITY_SCALAR",
    "DS4_LANE_PAR_QUANT", "DS4_LANE_SPIN_US",
    "DS4_LANE_WAVE", "DS4_LANE_XQ",
    "DS4_LAST_WINDOW", "DS4_LATE_FILE",
    "DS4_LATE_MB", "DS4_LATE_POST",
    "DS4_LAYER_CACHE_MB", "DS4_LAYER_MAJOR",
    "DS4_LAYOUT_PROBE", "DS4_LEND_PREFETCH",
    "DS4_LENT_RAM_GB", "DS4_LIGHT_BATCH",
    "DS4_LIGHT_F16", "DS4_LIGHT_SKIP",
    "DS4_LIGHT_WIN", "DS4_LIGHT_X_ONCE",
    "DS4_LOAD_DROP_CACHE",
    "DS4_LOAD_INTERLEAVE", "DS4_LOAD_THREADS",
    "DS4_LOGPROBS_CHECK", "DS4_LOOKUP_TRUST",
    "DS4_LT", "DS4_LT_F16",
    "DS4_LT_STORE", "DS4_LT_VERBOSE",
    "DS4_MARKOV_Q8", "DS4_MARKS_DUMP",
    "DS4_MARKS_INSIDE", "DS4_MK_SPLIT", "DS4_MK_SPLIT_SAMPLE",
    "DS4_MODEL", "DS4_MOE_LATE_PART",
    "DS4_MOE_TOKEN", "DS4_MULTI_ATTN",
    "DS4_MX_FAST_FMA", "DS4_MX_FMA_UNGUARDED",
    "DS4_MX_FMA_VERIFY", "DS4_MX_PF",
    "DS4_MX_SSSE3", "DS4_MX_TIER",
    "DS4_NO_LIGHT", "DS4_NO_TC",
    "DS4_NUMA_BALANCE", "DS4_O_F16_FUSED",
    "DS4_PATH_PICK", "DS4_PDL",
    "DS4_PEER_AR_PROBE_MS", "DS4_PEER_AR_TIMEOUT_S",
    "DS4_PEER_VMM", "DS4_PF_ALL",
    "DS4_PIN_BY_NEED", "DS4_PIN_GB",
    "DS4_PIN_HEADROOM_GB", "DS4_PIN_LAST",
    "DS4_PIN_ROOM_GB", "DS4_PIN_VRAM_FLOOR_MIB",
    "DS4_PIPE", "DS4_PIPE_MIN",
    "DS4_PLACE_DEBUG", "DS4_PLACE_UNIFORM",
    "DS4_POOL_PROF", "DS4_PPL_STEP",
    "DS4_PREFILL_FUSED", "DS4_PREFILL_STATS",
    "DS4_PREFIX_GB", "DS4_PREFIX_KEEP",
    "DS4_PREFIX_MIN", "DS4_PREROT_DOWN", "DS4_PROF",
    "DS4_PROFILE", "DS4_PROFILE_HALFLIFE_H",
    "DS4_PROFILE_PREFILL_W", "DS4_PROFILE_PROMPT",
    "DS4_PROMPT_CPU_LIGHT", "DS4_PROMPT_CPU_LIGHT_CAP",
    "DS4_PROMPT_CPU_RESIDENT_ONLY", "DS4_PROMPT_EG_AHEAD",
    "DS4_PROMPT_F16",
    "DS4_PROMPT_F16_CHECK", "DS4_PROMPT_FAST",
    "DS4_PROMPT_KEEP_LEND", "DS4_PROMPT_LIGHT",
    "DS4_PROMPT_LIGHT_CAP", "DS4_PROMPT_LIGHT_SMALL",
    "DS4_PROMPT_LIGHT_SMALL_MAX", "DS4_PROMPT_PICK",
    "DS4_PROMPT_SKIP", "DS4_PROMPT_WARM",
    "DS4_PUB_FOLD", "DS4_Q4XV",
    "DS4_Q8MV_TC", "DS4_Q8_BATCH",
    "DS4_Q8_CHECK", "DS4_Q8_SHARE",
    "DS4_Q_F16", "DS4_RAM_MARGIN_GB",
    "DS4_RAM_SKIP_W", "DS4_RAM_TIER",
    "DS4_READAHEAD_MB", "DS4_READAHEAD_PICKED",
    "DS4_READERS", "DS4_READ_ORDER",
    "DS4_READ_PIECE", "DS4_READ_PROF",
    "DS4_READ_ROUNDS", "DS4_READ_SHARE",
    "DS4_READ_SLICE", "DS4_READ_SLICE_KB",
    "DS4_READ_SLOTS", "DS4_READ_TP_SHARE", "DS4_RECENT",
    "DS4_RECENT_FILLS", "DS4_RECENT_FIT",
    "DS4_RECENT_NEED", "DS4_RECENT_WIN",
    "DS4_REPLY_REUSE", "DS4_REQUIRE_ALL_RAM",
    "DS4_RESIDENT_SKIP_W", "DS4_RESIDENT_TOPK",
    "DS4_RESTORE_POINTS", "DS4_RESTORE_TAIL",
    "DS4_RESTORE_TAIL_AUTO", "DS4_REUSE_CHECK",
    "DS4_RHELPER", "DS4_RHELPER_CMP",
    "DS4_RHELPER_COLD", "DS4_RHELPER_DIRECT",
    "DS4_RHELPER_HOT", "DS4_RHELPER_LATE",
    "DS4_RHELPER_ONLY", "DS4_RHELPER_PMIN",
    "DS4_RHELPER_PPIECE", "DS4_RHELPER_PROMPT",
    "DS4_RHELPER_PSHARE", "DS4_RHELPER_SERVE",
    "DS4_RHELPER_SKIP_FILE", "DS4_RHELPER_SKIP_OUT",
    "DS4_RHELPER_TIME", "DS4_RING_FAST_LINK",
    "DS4_RING_MB", "DS4_ROUND_LOG",
    "DS4_ROUTER_BF16", "DS4_ROUTER_CHECK",
    "DS4_ROUTER_ROWS", "DS4_ROUTE_FUSE",
    "DS4_ROUTE_PRIOR", "DS4_ROUTE_TRACE",
    "DS4_ROUTE_WARP", "DS4_RUN_POLL_MS",
    "DS4_RUN_TRACE", "DS4_SAMPLER_FRESH",
    "DS4_SELF_ANSWER", "DS4_SERVE_DUMP",
    "DS4_SERVICE_DEEP_MS", "DS4_SERVICE_DEEP_S",
    "DS4_SERVICE_IDLE_MS", "DS4_SERVICE_NAP_US",
    "DS4_SERVICE_SLEEP_MS", "DS4_SETTLE_IDLE_MS",
    "DS4_SETTLE_MS", "DS4_SETTLE_POOL",
    "DS4_SETTLE_POOL_MS", "DS4_SETTLE_POOL_PROMPT",
    "DS4_SHORT_MARK", "DS4_SH_F16", "DS4_SKIP_KEEP_MIN",
    "DS4_SKIP_TOPP", "DS4_SKIP_UNPICKED",
    "DS4_SKIP_UNPICKED_ROWS", "DS4_SLOT_CAP",
    "DS4_SLOT_DAYS", "DS4_SLOT_DIR",
    "DS4_SLOT_GB", "DS4_SLOT_KEEP",
    "DS4_SLOT_MIN", "DS4_SLOT_PREFAULT", "DS4_SLOT_RAM_GB",
    "DS4_SPEC_HEAD", "DS4_SPEC_Q",
    "DS4_SPEC_WASTE", "DS4_SPLIT",
    "DS4_STORE_AHEAD", "DS4_STORE_FLOOR_GB",
    "DS4_STORE_FLOW", "DS4_STORE_GB",
    "DS4_STORE_GROW_GB", "DS4_STORE_PIN",
    "DS4_STORE_PIN_GB", "DS4_STORE_POLICY",
    "DS4_STORE_PRELOAD", "DS4_STORE_PUT",
    "DS4_STORE_ROOM_GB", "DS4_STORE_SPARE",
    "DS4_STORE_SPLIT", "DS4_STORE_THREADS",
    "DS4_STORE_UNBUFFERED", "DS4_STREAM",
    "DS4_STREAM_DIRECT", "DS4_STREAM_FORCE",
    "DS4_STREAM_ONE_WARM", "DS4_STREAM_PRIO",
    "DS4_STREAM_SLOTS", "DS4_STREAM_THREADS",
    "DS4_STREAM_TIE", "DS4_STREAM_TOKEN_AB",
    "DS4_STREAM_WIN", "DS4_STREAM_ZC",
    "DS4_STREAM_ZC_ALL", "DS4_STREAM_ZC_NOWAIT",
    "DS4_SYNC", "DS4_TEST_LEND_FAULT",
    "DS4_TEST_PIN_FAIL", "DS4_TIMER_MS",
    "DS4_TOPK_CHECK", "DS4_TP_BORROW",
    "DS4_TP_CHECK", "DS4_TP_ERROR",
    "DS4_TP_GGUF_UNEVEN", "DS4_TP_SHARES",
    "DS4_TP_UNEVEN_HEADS", "DS4_TRUNK_HOST_TIMING",
    "DS4_TURN_TRACE", "DS4_UMA_CAP",
    "DS4_UMA_FREE", "DS4_UMA_HEADROOM_GIB",
    "DS4_VEC4_POST", "DS4_VISION_LEND",
    "DS4_VISION_RESIDENT", "DS4_VISION_ROOM",
    "DS4_W16_MB", "DS4_WAIT_S",
    "DS4_WARM_CAP_GB", "DS4_WARM_GB",
    "DS4_WARM_MIN", "DS4_WATCHDOG_S",
    "DS4_WIN_SUBMIT", "DS4_WOA_CONTIG",
    "DS4_X_EARLY", "DS4_YOCO",
    "DS4_YOCO_CONE", "DS4_YOCO_FLOW",
    "DS4_YOCO_KEEP", "DS4_YOCO_TP",
};
inline constexpr size_t kKnownEnvCount = sizeof(kKnownEnvNames) / sizeof(kKnownEnvNames[0]);

// 编译期保证白名单严格有序且无重复（std::binary_search 的前提）
constexpr bool known_env_names_strictly_sorted() {
    for (size_t i = 1; i < kKnownEnvCount; ++i) {
        if (!(kKnownEnvNames[i - 1] < kKnownEnvNames[i])) return false;
    }
    return true;
}
static_assert(known_env_names_strictly_sorted(), "kKnownEnvNames 必须严格按字典序升序且无重复");

// 动态拼接的带设备序号后缀的变量前缀：DS4_EXL3_NT<dev>（dev 为 GPU 序号）
inline constexpr std::string_view kDeviceSuffixEnv = "DS4_EXL3_NT";

inline bool has_device_suffix(std::string_view bare) {
    if (bare.size() <= kDeviceSuffixEnv.size()) return false;
    if (bare.compare(0, kDeviceSuffixEnv.size(), kDeviceSuffixEnv) != 0) return false;
    for (size_t i = kDeviceSuffixEnv.size(); i < bare.size(); ++i) {
        if (bare[i] < '0' || bare[i] > '9') return false;
    }
    return true;
}

// bare 是否为合法的裸名 DS4_*：精确命中白名单，或命中 DS4_EXL3_NT<dev> 动态后缀规则
inline bool is_known(std::string_view bare) {
    if (std::binary_search(std::begin(kKnownEnvNames), std::end(kKnownEnvNames), bare)) return true;
    return has_device_suffix(bare);
}

// 从完整环境变量名提取受管裸名：MAYA_DS4_* 剥去 MAYA_ 前缀；DS4_* 原样；其余返回 false（不在拦截范围）
inline bool bare_name_of(std::string_view key, std::string_view& bare) {
    constexpr std::string_view kMayaPrefix = "MAYA_";
    constexpr std::string_view kDs4Prefix = "DS4_";
    if (key.size() >= kMayaPrefix.size() + kDs4Prefix.size() &&
        key.compare(0, kMayaPrefix.size(), kMayaPrefix) == 0 &&
        key.compare(kMayaPrefix.size(), kDs4Prefix.size(), kDs4Prefix) == 0) {
        bare = key.substr(kMayaPrefix.size());
        return true;
    }
    if (key.size() >= kDs4Prefix.size() && key.compare(0, kDs4Prefix.size(), kDs4Prefix) == 0) {
        bare = key;
        return true;
    }
    return false;
}

// 经典 Levenshtein 编辑距离（用于给出最接近的合法变量建议）
inline size_t edit_distance(std::string_view a, std::string_view b) {
    const size_t n = a.size(), m = b.size();
    std::vector<size_t> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = j;
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= m; ++j) {
            const size_t cost = a[i - 1] == b[j - 1] ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        prev.swap(cur);
    }
    return prev[m];
}

// 在白名单里找与 bare 编辑距离最近的合法变量名；超过阈值（短名 2、中名 3、长名 4）时返回空串
inline std::string closest_known(std::string_view bare) {
    const size_t limit = bare.size() >= 20 ? 4 : bare.size() >= 12 ? 3 : 2;
    size_t best_dist = limit + 1;
    std::string_view best;
    for (std::string_view name : kKnownEnvNames) {
        const size_t d = edit_distance(bare, name);
        if (d < best_dist || (d == best_dist && d <= limit && name < best)) {
            best_dist = d;
            best = name;
        }
    }
    return best_dist <= limit ? std::string(best) : std::string();
}

struct UnknownEnv {
    std::string key;         // 环境表中的原始变量名（如 MAYA_DS4_FOO）
    std::string bare;        // 归一化后的裸名（如 DS4_FOO）
    std::string suggestion;  // 最接近的合法裸名；无接近项时为空
};

struct ScanResult {
    std::vector<UnknownEnv> unknown;  // 所有未知变量（按环境表出现顺序）
    bool allow_unknown = false;       // 逃生开关是否开启
};

// 在给定环境表（NULL 结尾的 "NAME=value" 数组）上执行扫描；纯函数、不读全局 environ，便于单元测试
inline ScanResult scan_env_table(char* const* env) {
    ScanResult result;
    const char* allow_value = nullptr;        // DS4_ALLOW_UNKNOWN_ENV 的值
    const char* maya_allow_value = nullptr;   // MAYA_DS4_ALLOW_UNKNOWN_ENV 的值（优先）
    if (env != nullptr) {
        for (char* const* e = env; *e != nullptr; ++e) {
            const char* entry = *e;
            const char* eq = std::strchr(entry, '=');
            if (eq == nullptr || eq == entry) continue;   // 跳过无 '=' 或空变量名的条目
            const std::string_view key(entry, static_cast<size_t>(eq - entry));
            if (key == "MAYA_DS4_ALLOW_UNKNOWN_ENV") {
                if (maya_allow_value == nullptr) maya_allow_value = eq + 1;
                continue;
            }
            if (key == "DS4_ALLOW_UNKNOWN_ENV") {
                if (allow_value == nullptr) allow_value = eq + 1;
                continue;
            }
            std::string_view bare;
            if (!bare_name_of(key, bare)) continue;
            if (is_known(bare)) continue;
            UnknownEnv u;
            u.key.assign(key.data(), key.size());
            u.bare.assign(bare.data(), bare.size());
            u.suggestion = closest_known(bare);
            result.unknown.push_back(std::move(u));
        }
    }
    const char* v = maya_allow_value != nullptr ? maya_allow_value : allow_value;
    result.allow_unknown = v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    return result;
}

// 打印校验结果并返回进程退出码：0 = 通过（含逃生开关放行），2 = 存在未知变量且未开启逃生开关
inline int check_env_table(char* const* env, std::FILE* out) {
    const ScanResult result = scan_env_table(env);
    if (result.unknown.empty()) return 0;
    std::fprintf(out, "maya-ds4: unknown DS4_* / MAYA_DS4_* environment variable(s) detected:\n");
    for (const UnknownEnv& u : result.unknown) {
        if (!u.suggestion.empty())
            std::fprintf(out, "  %s (did you mean %s?)\n", u.key.c_str(), u.suggestion.c_str());
        else
            std::fprintf(out, "  %s (no close match in the DS4_* whitelist)\n", u.key.c_str());
    }
    if (result.allow_unknown) {
        std::fprintf(out,
                     "maya-ds4: warning: continuing because DS4_ALLOW_UNKNOWN_ENV is set "
                     "(the unknown variable(s) above are ignored)\n");
        return 0;
    }
    std::fprintf(out,
                 "maya-ds4: startup aborted: fix or unset the unknown variable(s) above, or set "
                 "DS4_ALLOW_UNKNOWN_ENV=1 to run anyway\n");
    return 2;
}

// 当前进程的环境表（Windows: _environ；macOS: *_NSGetEnviron()；其他 POSIX: environ）
inline char** process_environ() {
#if defined(_WIN32)
    return _environ;
#elif defined(__APPLE__)
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

// 对当前进程环境执行校验（由 ds4_main.cpp 的 main() 启动早期调用）
inline int check_process_envs(std::FILE* out) { return check_env_table(process_environ(), out); }

}  // namespace maya::ds4::env_guard
