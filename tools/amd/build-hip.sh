#!/usr/bin/env bash
# aimax395 HIP build of maya-ds4 (gfx1100 RX 7900 XT + gfx1151 Radeon 8060S), same toolchain as production v12-1219:
# ROCm 7.2.4 + include-overlay from the v12 release, cmake from its venv, pinned llama.cpp 3cf03257 (fingerprint checked).
# usage: tools/amd/build-hip.sh [jobs]   (run inside a memory-capped systemd scope while production serves)
set -Eeuo pipefail
here=$(cd "$(dirname "$0")/../.." && pwd); jobs=${1:-3}
V12=/opt/strix-halo/releases/maya-ds4-exl3-dual-xtx-1m-v12
rt=$V12/rocm; compat=$V12/rocm-compat/usr/lib/x86_64-linux-gnu; ov=$V12/include-overlay; cmake=$V12/source/.venv/bin/cmake
cd "$here"
if [[ ! -d third_party/llama.cpp ]]; then cp -a /opt/strix-halo/releases/maya-ds4-exl3-dual-xtx-1m-v12-1219/source/third_party/llama.cpp third_party/; fi
fp=$(cd third_party/llama.cpp && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')
[[ $fp == 8053cd007a594545d97657e1d5db2e944277a8252fe7670ae0b1ecee407acc47 ]] || { echo "llama.cpp fingerprint $fp"; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "tree not clean"; git status --short; exit 1; }
export ROCM_PATH=$rt HIP_PATH=$rt HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr
export PATH=$rt/bin:$rt/lib/llvm/bin:$PATH LD_LIBRARY_PATH=$compat:$rt/lib:$rt/lib64:$rt/lib/llvm/lib
"$cmake" -S . -B build-hip -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON \
  -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON "-DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1151" \
  -DCMAKE_HIP_COMPILER=$rt/llvm/bin/clang++ "-DCMAKE_HIP_FLAGS=-I$ov" "-DCMAKE_CXX_FLAGS=-I$ov" \
  -DMAYA_GGML_DIR="$here/third_party/llama.cpp" -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DMAYA_BUILD_ID="$(git describe --tags --always)" > build-hip.configure.log
"$cmake" --build build-hip -j "$jobs" --target maya-ds4 ds4_wait_test exl3_test > build-hip.build.log 2>&1
echo "BUILT $(git describe --tags --always) $(sha256sum build-hip/maya-ds4 | cut -c1-16)"
