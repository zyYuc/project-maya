#!/usr/bin/env python3
"""tests/test_ds4_env_guard.py - DS4_* 环境变量白名单防呆校验的完整性检查 + C++ 单测驱动。

检查内容：
  1. 白名单自身：全部以 DS4_ 开头、严格字典序升序、无重复、包含逃生开关 DS4_ALLOW_UNKNOWN_ENV。
  2. 正向完整性：扫描 src/ds4、src/kernels、src/core、src/spec、include、serve 中所有环境变量读取点
     （getenv / ds4_env / kern_prompt_fast / opt_or_fast / store_env / env_f / env_num / read_env 等封装，
     以及 cs_env 前缀拼接、ds4_env(k) 名字列表、Knob 表、k = "MAYA_DS4_*" 间接读取、serve 里的 Python
     os.environ 读取），要求每个合法变量归一化后都在白名单中。
  3. 反向检查：白名单里的每个变量都能在源码或 docs/SETTINGS.md 中找到引用（防止白名单混入拼错/过期项；
     新增的 DS4_ALLOW_UNKNOWN_ENV 除外）。
  4. 动态后缀：确认 src/kernels/cuda/exl3.cu 里 DS4_EXL3_NT<dev> 的拼接读取仍在，且白名单包含基础名
     DS4_EXL3_NT（带数字后缀由 C++ 头文件的 has_device_suffix 放行）。
  5. 若本机有 clang++ / g++，编译并运行 tests/ds4_env_guard_test.cpp（纯 host，无 GPU 依赖）。

用法：python3 tests/test_ds4_env_guard.py [--no-cxx]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = os.path.join(ROOT, "src", "ds4", "ds4_env_guard.hpp")
CXX_TEST = os.path.join(ROOT, "tests", "ds4_env_guard_test.cpp")

# 读取环境变量的函数 / lambda 名称（要求前面有词边界，避免把 setenv( 误当成 env(）
READERS = (
    "getenv", "ds4_env", "kern_prompt_fast", "opt_or_fast", "store_env", "env_f", "env_on",
    "env_num", "env_count", "read_env", "q8_env", "cs_env", "dense_req_env", "one_gpu_or",
    "env_tri", "hip_scalar_env", "iq1v_disabled_by_env", "iq1v_forced_by_env", "env",
)
READER_CALL_RE = re.compile(r"\b(?:std::)?(?:" + "|".join(READERS) + r")\s*\(")
DS4_LITERAL_RE = re.compile(r'"((?:MAYA_)?DS4_[A-Z0-9_]+)"')


def strip_c_comments(src: str) -> str:
    """去掉 C/C++ 的 // 与 /* */ 注释，保留字符串和字符字面量内容（保持行数不变）。"""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == '"':
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == '"':
                    i += 1
                    break
                i += 1
        elif c == "'":
            out.append(c)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\" and i + 1 < n:
                    out.append(src[i + 1])
                    i += 2
                    continue
                if src[i] == "'":
                    i += 1
                    break
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def norm(name: str) -> str:
    """把 MAYA_DS4_X 归一化为裸名 DS4_X（白名单按裸名维护）。"""
    return name[5:] if name.startswith("MAYA_") else name


def load_whitelist() -> list[str]:
    text = open(HEADER, encoding="utf-8").read()
    m = re.search(r"kKnownEnvNames\[\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        raise AssertionError("头文件中找不到 kKnownEnvNames[] 白名单数组")
    return re.findall(r'"(DS4_[A-Z0-9_]+)"', m.group(1))


def iter_source_files():
    roots = ["src/ds4", "src/kernels", "src/core", "src/spec", "include"]
    exts = {".cpp", ".cu", ".cuh", ".hpp", ".h", ".c", ".inc", ".cc"}
    for root in roots:
        base = os.path.join(ROOT, root)
        for dp, _dn, fn in os.walk(base):
            for f in sorted(fn):
                if os.path.splitext(f)[1].lower() in exts:
                    yield os.path.join(dp, f)


def scan_cpp_env_names() -> dict[str, set[str]]:
    """返回 {归一化裸名: {来源文件:行号, ...}}。"""
    found: dict[str, set[str]] = {}

    def add(raw: str, path: str, line: int) -> None:
        found.setdefault(norm(raw), set()).add(f"{os.path.relpath(path, ROOT)}:{line}")

    for path in iter_source_files():
        src = strip_c_comments(open(path, encoding="utf-8", errors="ignore").read())

        # (a) 所有环境变量读取函数调用的参数列表里的 DS4 字面量（括号配对，支持跨行）
        for m in READER_CALL_RE.finditer(src):
            # 跳过字符串内部的伪匹配
            line_start = src.rfind("\n", 0, m.start()) + 1
            prefix = src[line_start:m.start()]
            if prefix.count('"') % 2 == 1:
                continue
            i, depth = m.end(), 1
            while i < len(src) and depth > 0:
                c = src[i]
                if c == '"':
                    i += 1
                    while i < len(src):
                        if src[i] == "\\":
                            i += 2
                            continue
                        if src[i] == '"':
                            i += 1
                            break
                        i += 1
                    continue
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                i += 1
            arg = src[m.end():i - 1]
            line = src.count("\n", 0, m.start()) + 1
            for lm in DS4_LITERAL_RE.finditer(arg):
                add(lm.group(1), path, line)

        # (b) cs_env("X") 会在内部拼成 MAYA_DS4_<X> / DS4_<X>
        for m in re.finditer(r'\bcs_env\s*\(\s*"([A-Z0-9_]+)"\s*\)', src):
            add("DS4_" + m.group(1), path, src.count("\n", 0, m.start()) + 1)

        # (c) ds4_env(k) 的名字列表：for (const char* k : {"DS4_...", ...})
        for m in re.finditer(r"for\s*\(\s*const\s+char\s*\*\s*k\s*:\s*\{([^}]*)\}\s*\)", src, re.S):
            line = src.count("\n", 0, m.start()) + 1
            for lm in DS4_LITERAL_RE.finditer(m.group(1)):
                add(lm.group(1), path, line)

        # (d) Knob{"DS4_...", ...} 名字表（ds4_env(k.name) 读取）
        for m in re.finditer(r'Knob\s*\{\s*"(DS4_[A-Z0-9_]+)"', src):
            add(m.group(1), path, src.count("\n", 0, m.start()) + 1)

        # (e) const char* k = "MAYA_DS4_..."; std::getenv(k) 间接读取
        for m in re.finditer(r'const\s+char\s*\*\s*k\s*=\s*"((?:MAYA_)?DS4_[A-Z0-9_]+)"', src):
            add(m.group(1), path, src.count("\n", 0, m.start()) + 1)

    return found


def scan_serve_env_names() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    serve_dir = os.path.join(ROOT, "serve")
    for dp, _dn, fn in os.walk(serve_dir):
        for f in sorted(fn):
            if not f.endswith(".py"):
                continue
            path = os.path.join(dp, f)
            text = open(path, encoding="utf-8", errors="ignore").read()
            for m in re.finditer(r'["\']((?:MAYA_)?DS4_[A-Z0-9_]+)["\']', text):
                name = norm(m.group(1))
                found.setdefault(name, set()).add(f"{os.path.relpath(path, ROOT)}:{text.count(chr(10), 0, m.start()) + 1}")
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cxx", action="store_true", help="跳过 C++ 单测编译运行")
    args = ap.parse_args()

    names = load_whitelist()
    print(f"[1/5] 读取白名单：{len(names)} 项")
    assert names, "白名单为空"
    assert all(n.startswith("DS4_") for n in names), "白名单存在非 DS4_ 开头的项"
    assert names == sorted(set(names)), "白名单未严格按字典序升序或存在重复项"
    assert "DS4_ALLOW_UNKNOWN_ENV" in names, "逃生开关 DS4_ALLOW_UNKNOWN_ENV 必须在白名单中"
    whitelist = set(names)

    cpp = scan_cpp_env_names()
    py = scan_serve_env_names()
    print(f"[2/5] 源码扫描：C/C++ 读取点 {len(cpp)} 个裸名，serve Python 引用 {len(py)} 个裸名")
    missing_cpp = {k: v for k, v in cpp.items() if k not in whitelist}
    missing_py = {k: v for k, v in py.items() if k not in whitelist}
    if missing_cpp or missing_py:
        for title, miss in (("C/C++", missing_cpp), ("serve Python", missing_py)):
            for k in sorted(miss):
                print(f"  [缺失] {title}: {k} <- {', '.join(sorted(miss[k])[:3])}")
        raise AssertionError("源码中读取了合法变量但白名单未收录（或白名单漏更新）")

    # 反向检查：白名单每个变量都能在源码或 docs/SETTINGS.md 中找到引用
    corpus_parts = []
    for root in ["src/ds4", "src/kernels", "src/core", "src/spec", "include", "serve"]:
        base = os.path.join(ROOT, root)
        for dp, _dn, fn in os.walk(base):
            for f in fn:
                if os.path.splitext(f)[1].lower() in {".cpp", ".cu", ".cuh", ".hpp", ".h", ".c", ".inc", ".cc", ".py"}:
                    corpus_parts.append(open(os.path.join(dp, f), encoding="utf-8", errors="ignore").read())
    corpus_parts.append(open(os.path.join(ROOT, "docs", "SETTINGS.md"), encoding="utf-8", errors="ignore").read())
    corpus = "\n".join(corpus_parts)
    unreferenced = [
        n for n in names
        if n != "DS4_ALLOW_UNKNOWN_ENV" and not re.search(r"(?<![A-Z0-9_])" + re.escape(n) + r"(?![A-Z0-9_])", corpus)
    ]
    if unreferenced:
        print("  [白名单多余项] " + ", ".join(unreferenced))
        raise AssertionError("白名单存在源码/文档中从未出现的变量（疑似拼写错误或已删除）")
    print("[3/5] 双向完整性检查通过（源码读取项全部在白名单内，白名单无未引用项）")

    # 动态设备后缀 DS4_EXL3_NT<dev>
    exl3 = strip_c_comments(open(os.path.join(ROOT, "src/kernels/cuda/exl3.cu"), encoding="utf-8", errors="ignore").read())
    assert '"DS4_EXL3_NT" + std::to_string(dev)' in exl3, "exl3.cu 中未找到 DS4_EXL3_NT<dev> 动态拼接读取"
    assert "DS4_EXL3_NT" in whitelist, "白名单缺少 DS4_EXL3_NT"
    header_text = open(HEADER, encoding="utf-8").read()
    assert "has_device_suffix" in header_text, "头文件缺少 DS4_EXL3_NT<dev> 后缀放行逻辑"
    print("[4/5] 动态拼接变量检查通过：DS4_EXL3_NT<dev>（基础名 DS4_EXL3_NT 在表内，数字后缀由 has_device_suffix 放行）")

    if args.no_cxx:
        print("[5/5] 已按 --no-cxx 跳过 C++ 单测")
    else:
        cxx = shutil.which("clang++") or shutil.which("g++")
        if cxx is None:
            print("[5/5] 未找到 clang++ / g++，跳过 C++ 单测（可用 --no-cxx 静默跳过）")
        else:
            with tempfile.TemporaryDirectory() as td:
                exe = os.path.join(td, "ds4_env_guard_test")
                cmd = [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", os.path.join(ROOT, "src", "ds4"), CXX_TEST, "-o", exe]
                subprocess.run(cmd, check=True)
                out = subprocess.run([exe], check=True, capture_output=True, text=True)
                print(f"[5/5] C++ 单测通过（{os.path.basename(cxx)}）：{out.stdout.strip()}")

    print("ALL OK: DS4_* 环境变量白名单防呆校验自检全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
