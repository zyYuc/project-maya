# AMD downstream of project-maya (aimax395: 2 × RX 7900 XT TP2 + Radeon 8060S helper, DeepSeek-V4.1-Flash-1214 EXL3-2.5)

## Branches
| ref | meaning |
|---|---|
| `upstream/*`, `v1.2.x` tags | mw00/project-maya, never modified |
| `main` | **what production runs** (started 2026-12-17 from upstream v1.2.21 + the downstream delta below, tag `amd-v1.2.21`). Only fast-forwarded to a port/topic branch after an A/B against the current production build shows it is faster (or equal and needed for a fix). The measurement and its numbers go in the merge message and in `docs/amd-measurements.md` |
| `port/v<x>-amd` | a new upstream release + the downstream delta, being built and measured; not production until merged to `main` |
| `exp/<topic>` | one experiment; measured alone; merged only if it wins |
| `archive/*` tags | rejected or superseded work, kept for reference, never merged |

## Rule
Nothing reaches `main` without a measured win on this machine (method: production server.json env/args, frozen expert profile and lt-picks, ABBA order, n ≥ 5 per arm, mean ± 95% CI; see the harness in `aimax395/results/ab-20261217-dspark-measure/`). Correctness fixes need a reproducer instead.

## Downstream delta in `main` (tag `amd-v1.2.21`) (on top of v1.2.21)
Kept:
- pepuscz/project-maya fork (Josef Gattermayer, tag `maya-ds4-exl3-1m-20261202`) features not upstream: `DS4_PROMPT_LIGHT`/`LIGHT_WIN`/`LIGHT_X_ONCE`/`LIGHT_F16`, `DS4_PROMPT_LIGHT_SMALL`, `DS4_HC_MIX_ROWS`, `DS4_SETTLE_IDLE_MS`/`SETTLE_POOL`, `DS4_EXL3_NT`, `DS4_ATTN_SPLIT`/`ATTN_PRE`/`ATTN_HEADS`, HIP EXL3 kernel work in `exl3.cu`. All opt-in by env; each still needs its own on/off A/B (production turns most on).
- #1754 bounded host waits + adaptive 100 µs poll backoff (fd9669b3) - fix (a hang turned into a restart).
- Responses API optional fields (1748cef6) - fix for Codex clients.
- `--ablate` fused-kernel gate fix (in 2d52f765) - fix.
Stripped (tags `archive/*`):
- #1072 `DS4_AR_P2P` on HIP: measured flat (41.73 vs 41.69 ms/step).
- #1194 `DS4_ATTN_WIN_MMA` gfx11 port: verify −3.8 %, end-to-end −0.2 % (not a win); v1.2.21 reworked the same kernel.
- mixed-format EXL3 / GGML DSpark stack and the `<｜deepseek_image｜>` literal fix: upstream v1.2.20 (#1740, #1770).
- `DS4_HELPER_PF` (helper prefetch): +3.7 % slower, default path regressed. hipGraph decode port: slower than eager.

## Baseline of `main` (amd-v1.2.21), 5-tier vs previous production v1.2.19 (2026-12-17, warm, 2 rounds each, ABBA)
Prefill median 1357.6 -> 1379.5 tok/s (+1.6 %; 2K +10.7 %, 5K +2.6 %, 8K +3.9 %, 20K +1.2 %, 60K +0.2 %).
Decode median 62.63 -> 61.12 tok/s (-2.4 %, 128-token outputs, round means lower in both rounds: open item).
Adopted as main by the owner's decision; every later change must beat this baseline.
Build: `tools/amd/build-hip.sh [jobs]`.

## 2026-12-17 restored #1194 DS4_ATTN_WIN_MMA (83c516a4)
Stripping #1194 when building main was the source of v1.2.21's decode regression: prod server.json sets DS4_ATTN_WIN_MMA=1 / DS4_ATTN_WIN_SPLIT=8, but main didn't recognise it, so verify-window attention fell back to the plain kernel.
DS4_PROF 20K: attention core 8.50 -> 6.18 ms/window (v1.2.19: 5.97). Measured decode 20K+60K: 56.23 -> 60.67 tok/s (+7.9%), prefill unchanged.
Ruled out: DS4_KV_ONE, DS4_FIN_FOLD, #1743 (reverting each changed nothing); upstream's DS4_ATTN_WMMA_DEC=1 is worse (core 10.11).
Data: aimax /home/zyyu/experiments/ab-20261217-decode/results/{q1743,qdec,qwin,confirm}.md
