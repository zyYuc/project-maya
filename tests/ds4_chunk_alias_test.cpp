#include "../src/ds4/ds4_chunk_alias.hpp"

#include <cstring>
#include <cstdio>

using namespace maya::ds4;
using Row = ChunkRowLayout;
using Stage = ChunkStage;
using Phase = ChunkPhase;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

static bool original_offsets(const ChunkRowShape& shape, const Row& layout) {
    const size_t rows = shape.rows, dim = shape.dim, ff = shape.ff, hd = shape.hd;
    const size_t query = rows * shape.q_lora, picks = rows * shape.picks;
    const size_t sizes[] = {
        rows * shape.hc * dim * 4, rows * dim * 4, rows * dim * 4, rows * dim * 2, query * 4,
        shape.parity ? rows * dim * 8 : 0, query * 2, rows * hd * 4, rows * hd * 4, rows * hd * 4,
        (rows + 2) * hd * 4, (rows + 2) * hd * 2, (rows + 2) * shape.index_hd * 4, (shape.win + rows) * hd * 2,
        rows * 256, rows * shape.topk_stride * 4, rows * shape.cand_stride * 4, rows * 128,
        rows * 32, rows * 32, rows * 256, rows * 32, rows * 32, rows * 256, rows * 32, rows * 4096,
        picks * 4, picks * 4, picks * 4, picks * 4, picks * 4, rows * ff * 4, rows * ff * 4,
        rows * ff * 2, rows * ff * 2, (rows * dim + 32) * 4, shape.has_first ? rows * dim * 2 : 0,
        rows * shape.engram_row_bytes
    };
    static_assert(sizeof(sizes) / sizeof(*sizes) == Row::count);
    size_t offset = 0;
    for (size_t index = 0; index < Row::count; ++index) {
        const auto& field = layout.regions[index];
        const size_t bytes = (sizes[index] + 255) / 256 * 256;
        if (field.offset != offset || field.bytes != bytes) return false;
        offset += bytes;
    }
    return layout.bytes == offset && layout.original_bytes == offset;
}

static bool disjoint(const Row& layout, const Row& original) {
    for (size_t index = 0; index < Row::count; ++index) {
        const auto& field = layout.regions[index];
        if (field.offset % 256 || field.bytes != original.regions[index].bytes ||
            field.offset > layout.bytes || field.bytes > layout.bytes - field.offset) return false;
        if (!field.bytes) continue;
        for (size_t other = 0; other < index; ++other) {
            const auto& prior = layout.regions[other];
            if (!prior.bytes || field.offset >= prior.offset + prior.bytes || prior.offset >= field.offset + field.bytes)
                continue;
            for (const auto phase : {Phase::embed, Phase::project, Phase::index, Phase::attend, Phase::route,
                                     Phase::shared, Phase::routed})
                if (field.live(phase) && prior.live(phase)) return false;
        }
    }
    return true;
}

int main() {
    CHECK(!chunk_alias_requested(nullptr) && !chunk_alias_requested("0") && chunk_alias_requested("1"));
    for (const auto value : {"", "-1", "2", "1bad"}) CHECK(!chunk_alias_requested(value));
    const ChunkAliasPolicy supported{true, true, true, true, false, false, false, true};
    CHECK(chunk_alias_allowed(supported));
    for (auto flag : {&ChunkAliasPolicy::requested, &ChunkAliasPolicy::chunk_path, &ChunkAliasPolicy::tp2,
                      &ChunkAliasPolicy::exl3,
                      &ChunkAliasPolicy::engram, &ChunkAliasPolicy::diagnostics, &ChunkAliasPolicy::host_reduce,
                      &ChunkAliasPolicy::fused_acc}) {
        auto policy = supported;
        policy.*flag = !(policy.*flag);
        CHECK(!chunk_alias_allowed(policy) && chunk_alias_fallback(policy) != nullptr);
    }
    auto fallback = supported;
    fallback.chunk_path = false;
    CHECK(std::strcmp(chunk_alias_fallback(fallback), "no chunk path") == 0);
    fallback = supported;
    fallback.engram = true;
    CHECK(std::strcmp(chunk_alias_fallback(fallback), "Engram enabled") == 0);
    fallback = supported;
    fallback.diagnostics = true;
    CHECK(std::strcmp(chunk_alias_fallback(fallback), "diagnostic mode") == 0);
    fallback = supported;
    fallback.tp2 = false;
    CHECK(std::strcmp(chunk_alias_fallback(fallback), "requires one TP2 EXL3 group") == 0);
    fallback = supported;
    fallback.host_reduce = true;
    CHECK(std::strcmp(chunk_alias_fallback(fallback), "host reduction uses y") == 0);
    fallback = supported;
    fallback.fused_acc = false;
    CHECK(std::strcmp(chunk_alias_fallback(fallback), "requires supported DS4_FUSED_MOE_ACC=1") == 0);

    const ChunkRowShape target{16384, 5120, 4, 1152, 1280, 512, 128, 128, 512, 32, 8, true, false, 0};
    for (const size_t rows : {1, 7, 16, 257, 1024, 8191, 16384, 32768}) {
        for (const bool first : {false, true}) {
            auto shape = target;
            shape.rows = rows;
            shape.has_first = first;
            const auto original = chunk_row_layout(shape, false);
            CHECK(original_offsets(shape, original));
            const auto compact = chunk_row_layout(shape, true);
            CHECK(compact.bytes < original.bytes && compact.original_bytes == original.bytes);
            CHECK(disjoint(compact, original));
            for (const auto field : {Row::h, Row::pre, Row::topk, Row::cand, Row::acc, Row::x, Row::x16, Row::rw,
                                     Row::pos, Row::row_tok, Row::row_w, Row::ridx})
                CHECK(compact.regions[field].stage == Stage::persistent);
            for (const auto field : {Row::qr, Row::qr16, Row::kvr, Row::ckr, Row::cgr, Row::latent, Row::lat16,
                                     Row::ikr, Row::ext, Row::iw}) CHECK(compact.regions[field].stage == Stage::attention);
            for (const auto field : {Row::sg, Row::su, Row::sh16}) CHECK(compact.regions[field].stage == Stage::shared);
            CHECK(compact.regions[Row::y].stage == Stage::routed && compact.regions[Row::emb].stage == Stage::entry);
            CHECK(compact.regions[Row::h16].stage == Stage::routed);
            CHECK(compact.regions[Row::emb].live(Phase::embed) && compact.regions[Row::qr].live(Phase::project));
            CHECK(compact.regions[Row::iw].live(Phase::index) && compact.regions[Row::ext].live(Phase::attend));
            CHECK(compact.regions[Row::sh16].live(Phase::shared) && compact.regions[Row::y].live(Phase::routed));
            shape.parity = true;
            CHECK(original_offsets(shape, chunk_row_layout(shape, true)));
            shape.parity = false;
            shape.engram_row_bytes = 24 * (128 + 4);
            CHECK(original_offsets(shape, chunk_row_layout(shape, true)));
        }
    }
    for (auto field : {&ChunkRowShape::rows, &ChunkRowShape::dim, &ChunkRowShape::q_lora, &ChunkRowShape::ff}) {
        auto shape = target;
        shape.*field = 0;
        CHECK(original_offsets(shape, chunk_row_layout(shape, true)));
    }
    const auto layout = chunk_row_layout(target, true);
    const size_t saved = layout.original_bytes - layout.bytes;
    constexpr size_t half_expert = 5567232;
    CHECK(saved == 662838272 && saved / half_expert == 119);
    std::printf("TP2 C=16384 D=5120 FF=1152 q_lora=1280: %zu -> %zu B, saved %zu B (%.3f MiB), %.3f K2=5 half-slots/GPU\n",
                layout.original_bytes, layout.bytes, saved, saved / 1048576.0, double(saved) / half_expert);
    std::puts("ds4_chunk_alias_test: OK");
}
