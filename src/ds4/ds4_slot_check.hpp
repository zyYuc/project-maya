#pragma once

#include <cstdint>

namespace maya::ds4 {

inline bool slot_token_ok(int32_t token, int vocab) { return token >= 0 && token < vocab; }

inline bool slot_mark_ok(int64_t start, uint64_t len, uint64_t pos) {
    return start >= 0 && len > 0 && (uint64_t) start < pos && len <= pos - (uint64_t) start;
}

}
