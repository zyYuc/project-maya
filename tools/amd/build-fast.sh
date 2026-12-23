#!/usr/bin/env bash
# aimax395 单目标增量快编脚本（实验开发专用，不替代正式发版的 tools/amd/build-hip.sh）
# 相比 build-hip.sh：跳过 llama.cpp 全目录 sha256 扫描、跳过重复 cmake 配置、允许脏工作区，只编指定目标。
# 重要：线上服务运行时，务必在限内存的 systemd-run 单元内调用本脚本（MemoryHigh=5G / MemoryMax=6G / -j 3）。
#
# 用法：
#   tools/amd/build-fast.sh [-j 3] [目标1 目标2 ...]
# 示例：
#   tools/amd/build-fast.sh ds4_wait_test
#   tools/amd/build-fast.sh maya-ds4
#   tools/amd/build-fast.sh -j 3 maya-ds4 ds4_wait_test
set -Eeuo pipefail

here=$(cd "$(dirname "$0")/../.." && pwd)
jobs="${JOBS:-3}"
targets=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -j|--jobs)
      [[ $# -ge 2 ]] || { echo "缺少并发数参数：$1" >&2; exit 2; }
      jobs="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      targets+=("$1")
      shift
      ;;
  esac
done

if [[ ${#targets[@]} -eq 0 ]]; then
  targets=(maya-ds4)
fi

V12=/opt/strix-halo/releases/maya-ds4-exl3-dual-xtx-1m-v12
rt=$V12/rocm
compat=$V12/rocm-compat/usr/lib/x86_64-linux-gnu
cmake=$V12/source/.venv/bin/cmake

cd "$here"

if [[ ! -f build-hip/CMakeCache.txt ]]; then
  echo "未找到 build-hip/CMakeCache.txt，请先运行一次 tools/amd/build-hip.sh 完成首次配置。" >&2
  exit 1
fi

export ROCM_PATH=$rt HIP_PATH=$rt HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr
export PATH=$rt/bin:$rt/lib/llvm/bin:$PATH
export LD_LIBRARY_PATH=$compat:$rt/lib:$rt/lib64:$rt/lib/llvm/lib

t0=$(date +%s)
"$cmake" --build build-hip -j "$jobs" --target "${targets[@]}"
t1=$(date +%s)

echo "FAST-BUILT (${targets[*]}) in $((t1 - t0))s @ $(git describe --tags --always --dirty)"
