#pragma once

#include <cstdint>

namespace maya::ds4 {

inline bool engram_header_ok(int64_t vocab, int64_t layers, int64_t ngram, int64_t heads, int64_t hd, int64_t pad,
                             uint64_t file_bytes, uint64_t& cols) {
    cols = 0;
    if (file_bytes < 28 || vocab <= 0 || vocab > (1ll << 30) || layers < 0 || layers > (1ll << 20) ||
        ngram < 2 || ngram > 8 || heads <= 0 || heads > (1ll << 16) || hd <= 0 || hd > (1ll << 16) ||
        pad < 0 || pad >= vocab)
        return false;
    cols = (uint64_t) (ngram - 1) * (uint64_t) heads;
    const uint64_t need = 28u + 4u * (uint64_t) vocab + 8u * (uint64_t) layers * (uint64_t) ngram +
                          16u * (uint64_t) layers * cols;
    return need == file_bytes;
}

}
