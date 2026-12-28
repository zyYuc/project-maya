// src/ds4/ds4_draft_vram.hpp - HIP low-reserve cold-start headroom guard helpers (ported from mw00#2162).
#pragma once

#include <algorithm>
#include <cstddef>

namespace maya::ds4 {

inline size_t draft_round_up_step(size_t n, size_t step = (size_t) 32u << 20) {
    if (n == 0 || step == 0) return 0;
    return (n + step - 1u) / step * step;
}

// (#2162) Minimum post-plan late-allocation headroom floor on discrete HIP GPUs (e.g. RX 7900 XT/XTX)
// when --reserve-mib is below 512 MiB on a cold start (before vram-late.txt has measured late allocations).
inline size_t hip_cold_late_floor_bytes(size_t reserve_b, size_t total_vram_b, bool is_hip,
                                        bool is_integrated, bool fixed_override) {
    if (!is_hip || is_integrated || fixed_override) return 0u;
    constexpr size_t kHipMinTotalHeadroom = (size_t) 512u << 20;
    if (reserve_b >= kHipMinTotalHeadroom) return 0u;
    const size_t raw = draft_round_up_step(kHipMinTotalHeadroom - reserve_b);
    const size_t cap = total_vram_b > 0 ? std::min((size_t) 1024u << 20, total_vram_b / 4u) : raw;
    return std::min(raw, cap);
}

// (#2162) Startup safety check for discrete HIP GPUs after load + BLAS warmup finish:
//   2 = critical (< 192 MiB free with low reserve): refuse start cleanly;
//   1 = risky (< 384 MiB free with low reserve < 512 MiB): emit warning;
//   0 = safe (or non-HIP / integrated UMA).
inline int hip_post_load_headroom_risk(size_t free_b, size_t reserve_b, bool is_hip, bool is_integrated) {
    if (!is_hip || is_integrated) return 0;
    constexpr size_t kHipMinTotalHeadroom = (size_t) 512u << 20;
    if (reserve_b >= kHipMinTotalHeadroom) return 0;
    constexpr size_t kHipCritFree = (size_t) 192u << 20;
    constexpr size_t kHipWarnFree = (size_t) 384u << 20;
    if (free_b < kHipCritFree) return 2;
    if (free_b < kHipWarnFree) return 1;
    return 0;
}

}  // namespace maya::ds4
