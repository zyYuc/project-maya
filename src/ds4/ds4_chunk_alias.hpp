#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>

namespace maya::ds4 {

struct ChunkAliasPolicy {
    bool requested = false;
    bool chunk_path = true;
    bool tp2 = false;
    bool exl3 = false;
    bool engram = false;
    bool diagnostics = false;
    bool host_reduce = false;
    bool fused_acc = false;
};

inline bool chunk_alias_requested(const char* value) {
    return value != nullptr && std::strcmp(value, "1") == 0;
}

inline const char* chunk_alias_fallback(const ChunkAliasPolicy& policy) {
    if (!policy.requested) return "switch off";
    if (!policy.chunk_path) return "no chunk path";
    if (policy.engram) return "Engram enabled";
    if (policy.diagnostics) return "diagnostic mode";
    if (!policy.tp2 || !policy.exl3) return "requires one TP2 EXL3 group";
    if (policy.host_reduce) return "host reduction uses y";
    if (!policy.fused_acc) return "requires supported DS4_FUSED_MOE_ACC=1";
    return nullptr;
}

inline bool chunk_alias_allowed(const ChunkAliasPolicy& policy) {
    return chunk_alias_fallback(policy) == nullptr;
}

struct ChunkRowShape {
    size_t rows, dim, hc, ff, q_lora, hd, index_hd, win, topk_stride, cand_stride, picks;
    bool has_first, parity;
    size_t engram_row_bytes;
};

enum class ChunkStage { entry, attention, shared, routed, persistent };
enum class ChunkPhase { embed, project, index, attend, route, shared, routed };

struct ChunkLifetime {
    ChunkPhase first, last;
};

inline constexpr ChunkLifetime kChunkLifetimes[] = {
    {ChunkPhase::embed, ChunkPhase::embed},
    {ChunkPhase::project, ChunkPhase::attend},
    {ChunkPhase::shared, ChunkPhase::shared},
    {ChunkPhase::routed, ChunkPhase::routed},
    {ChunkPhase::embed, ChunkPhase::routed},
};

struct ChunkRegion {
    size_t offset, bytes;
    ChunkStage stage;

    constexpr bool live(ChunkPhase phase) const {
        const auto span = kChunkLifetimes[static_cast<size_t>(stage)];
        return span.first <= phase && phase <= span.last;
    }
};

struct ChunkRowLayout {
    enum Field {
        h, x, acc, x16, qr, acc64, qr16, kvr, ckr, cgr, latent, lat16, ikr, ext, iw, topk, cand, mix,
        a_pre, a_post, a_comb, f_pre, f_post, f_comb, pre, glog, ridx, rw, row_tok, row_w, pos,
        sg, su, sh16, h16, y, emb, eg_rows, count
    };
    std::array<ChunkRegion, count> regions{};
    size_t original_bytes = 0, bytes = 0;
};

inline ChunkRowLayout chunk_row_layout(const ChunkRowShape& shape, bool alias) {
    using Field = ChunkRowLayout::Field;
    using Stage = ChunkStage;
    ChunkRowLayout layout;
    const size_t rows = shape.rows, dim = shape.dim, width = shape.ff, hd = shape.hd;
    const size_t picks = rows * shape.picks;
    alias = alias && !shape.parity && !shape.engram_row_bytes && rows && dim && width && shape.q_lora && hd &&
            shape.index_hd && shape.hc && shape.picks && shape.topk_stride && shape.cand_stride;
    std::array<size_t, static_cast<size_t>(Stage::persistent) + 1> cursors{};
    const auto put = [&](Field field, size_t bytes, Stage stage = Stage::persistent) {
        const size_t aligned = (bytes + 255) & ~size_t{255};
        size_t& cursor = cursors[static_cast<size_t>(alias ? stage : Stage::persistent)];
        layout.regions[field] = {cursor, aligned, stage};
        cursor += aligned;
        layout.original_bytes += aligned;
    };
    put(Field::h, rows * shape.hc * dim * 4);
    put(Field::x, rows * dim * 4);
    put(Field::acc, rows * dim * 4);
    put(Field::x16, rows * dim * 2);
    put(Field::qr, rows * shape.q_lora * 4, Stage::attention);
    put(Field::acc64, shape.parity ? rows * dim * 8 : 0);
    put(Field::qr16, rows * shape.q_lora * 2, Stage::attention);
    put(Field::kvr, rows * hd * 4, Stage::attention);
    put(Field::ckr, rows * hd * 4, Stage::attention);
    put(Field::cgr, rows * hd * 4, Stage::attention);
    put(Field::latent, (rows + 2) * hd * 4, Stage::attention);
    put(Field::lat16, (rows + 2) * hd * 2, Stage::attention);
    put(Field::ikr, (rows + 2) * shape.index_hd * 4, Stage::attention);
    put(Field::ext, (shape.win + rows) * hd * 2, Stage::attention);
    put(Field::iw, rows * 64 * 4, Stage::attention);
    put(Field::topk, rows * shape.topk_stride * 4);
    put(Field::cand, rows * shape.cand_stride * 4);
    put(Field::mix, rows * 32 * 4);
    put(Field::a_pre, rows * 8 * 4);
    put(Field::a_post, rows * 8 * 4);
    put(Field::a_comb, rows * 64 * 4);
    put(Field::f_pre, rows * 8 * 4);
    put(Field::f_post, rows * 8 * 4);
    put(Field::f_comb, rows * 64 * 4);
    put(Field::pre, rows * 8 * 4);
    put(Field::glog, rows * 1024 * 4);
    put(Field::ridx, picks * 4);
    put(Field::rw, picks * 4);
    put(Field::row_tok, picks * 4);
    put(Field::row_w, picks * 4);
    put(Field::pos, picks * 4);
    put(Field::sg, rows * width * 4, Stage::shared);
    put(Field::su, rows * width * 4, Stage::shared);
    put(Field::sh16, rows * width * 2, Stage::shared);
    put(Field::h16, rows * width * 2, Stage::routed);
    put(Field::y, (rows * dim + 32) * 4, Stage::routed);
    put(Field::emb, shape.has_first ? rows * dim * 2 : 0, Stage::entry);
    put(Field::eg_rows, rows * shape.engram_row_bytes);
    layout.bytes = cursors.back();
    if (alias) {
        for (auto& region : layout.regions)
            if (region.stage != Stage::persistent) region.offset += layout.bytes;
        layout.bytes += *std::max_element(cursors.begin(), cursors.end() - 1);
    }
    return layout;
}

}
