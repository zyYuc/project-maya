# AMD downstream of project-maya (aimax395: 2 × RX 7900 XT TP2 + Radeon 8060S helper, DeepSeek-V4.1-Flash-1214 EXL3-2.5)

## Branches
| ref | meaning |
|---|---|
| `upstream/*`, `v1.2.x` tags | mw00/project-maya, never modified |
| `main` | **what production runs** (started 2026-12-17 from upstream v1.2.21 + the downstream delta below, tag `amd-v1.2.21`). Only fast-forwarded to a port/topic branch after an A/B against the current production build shows it is faster (or equal and needed for a fix). The measurement and its numbers go in the merge message and in `DOWNSTREAM-AMD.md`. |
| `port/v<x>-amd` | a new upstream release + the downstream delta, being built and measured; not production until merged to `main` |
| `exp/<topic>` | one experiment; measured alone; merged only if it wins |
| `archive/*` tags | rejected or superseded work, kept for reference, never merged |

## Rule
Nothing reaches `main` without a measured win on this machine (method: production server.json env/args, frozen expert profile and lt-picks, ABBA order, n ≥ 5 per arm, mean ± 95% CI; see the harness in `aimax395/results/ab-20261217-dspark-measure/`). Correctness fixes need a reproducer instead. Before stripping or reverting any commit, grep every `DS4_*` / `MAYA_DS4_*` variable in production `server.json` against `src/` + `serve/` to verify nothing active becomes silently ignored.

## Downstream delta in `main` (on top of upstream v1.2.21)
Kept:
- pepuscz/project-maya fork (Josef Gattermayer, tag `maya-ds4-exl3-1m-20261202`) features not upstream: `DS4_PROMPT_LIGHT`/`LIGHT_WIN`/`LIGHT_X_ONCE`/`LIGHT_F16`, `DS4_PROMPT_LIGHT_SMALL`, `DS4_HC_MIX_ROWS`, `DS4_SETTLE_IDLE_MS`/`SETTLE_POOL`, `DS4_EXL3_NT`, `DS4_ATTN_SPLIT`/`ATTN_PRE`/`ATTN_HEADS`, HIP EXL3 kernel work in `exl3.cu`. All opt-in by env; each still needs its own on/off A/B (production turns most on).
- #1194 `DS4_ATTN_WIN_MMA` / `DS4_ATTN_WIN_SPLIT` gfx11 split-K WMMA verify-window attention (`83c516a4`, gated behind dedicated `kAttnWinWmma` in `47a75464` so it does not intercept upstream `DS4_ATTN_WMMA_DEC`).
- #1754 bounded host waits + adaptive 100 µs poll backoff (`fd9669b3`) - fix (a hang turned into a restart).
- Responses API optional fields (`1748cef6`) - fix for Codex clients.
- `--ablate` fused-kernel gate fix (in `2d52f765`) - fix.

Stripped (tags `archive/*`):
- #1072 `DS4_AR_P2P` on HIP: measured flat (41.73 vs 41.69 ms/step).
- mixed-format EXL3 / GGML DSpark stack and the `<｜deepseek_image｜>` literal fix: superseded by upstream v1.2.20 (#1740, #1770).
- `DS4_HELPER_PF` (helper prefetch): +3.7 % slower, default path regressed.
- hipGraph decode port: slower than eager on ROCm 7.2.4 / RDNA3.

## Baseline of `main` (amd-v1.2.21), 5-tier vs previous production v1.2.19 (2026-12-17, warm, 2 rounds each, ABBA)
- Initial `ac729c40` (before #1194 restore): Prefill median 1357.6 -> 1379.5 tok/s (+1.6 %; 2K +10.7 %, 5K +2.6 %, 8K +3.9 %, 20K +1.2 %, 60K +0.2 %); Decode median 62.63 -> 61.12 tok/s (-2.4 %, later traced to stripping #1194).
- Adopted as `main` by the owner's decision; every later change must beat this baseline.
- Build: `tools/amd/build-hip.sh [jobs]`.

## 2026-12-17 #1194 `DS4_ATTN_WIN_MMA` restore & verification (`83c516a4` + `47a75464`)
- Root cause of v1.2.21 decode regression: stripping #1194 when building `ac729c40` left production `server.json`'s `DS4_ATTN_WIN_MMA=1` / `DS4_ATTN_WIN_SPLIT=8` silently ignored, causing verify-window attention to fall back to the plain kernel.
- Ruled out: `DS4_KV_ONE`, `DS4_FIN_FOLD`, `#1743` (reverting each changed nothing); upstream `DS4_ATTN_WMMA_DEC=1` is worse (`core 10.11 ms/window`).
- `DS4_PROF` (20K): attention core `8.50 -> 6.18 ms/window` (v1.2.19: `5.97 ms/window`).
- Note on earlier quick check (`cf.sh`, `n=1` at 20K+60K): `56.23 -> 60.67 tok/s (+7.9%)` was inflated by draft acceptance luck on the 60K run (65% vs 75% pos-1 hit rate); per-round verify time dropped `-3.8%` (20K) and `-1.5%` (60K).
- Rigorous verification on `47a75464` (`aimax:/home/zyyu/experiments/ab-20261217-winmma-verify/results/summary.md`, 5,426-tok technical prompt with needle `PASSKEY-WINMMA-47A7`):
  - Determinism & correctness (`--no-expert-cache`, greedy, 256 tok): `WIN_MMA=1` repeat runs are **256/256 tokens bit-identical** (`md5 4a2c215d1504`); vs `WIN_MMA=0` exact match for first 82/256 tokens before normal BF16/FP32 rounding divergence; decoded passkey hit **14/14** across all runs.
  - Production-env ABBA (`n=5` per arm, 400 tok, greedy, `DS4_DSPARK_SAMPLE=0`): raw `verify_ms_round` `51.570 ± 5.104 -> 48.296 ± 2.621 ms` (`-6.35%`); controlling for verified rows/round (`verify_ms_round = 16.95 + 7.20 * rows_per_round - 1.34 * WIN_MMA`, residual SD `0.30 ms`), **`WIN_MMA=1` saves `-1.34 ± 0.48 ms/round` (`t = -6.62`, df=7, p < 0.01)**; raw `tok/s` (`68.66 ± 4.34` vs `68.86 ± 5.27`, `+0.29%`) is masked by dynamic expert-cache path variance (`tok/round` 3.39–4.44); CLI 16-row prompt windows also improved `+3.04%` (`104.64 -> 107.82 tok/s`, `t = +11.74`).
