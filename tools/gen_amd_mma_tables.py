#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate the AMD matrix-atom tables from AMD's matrix instruction calculator (MIT).

Source: github.com/ROCm/amd_matrix_instruction_calculator at
94b1f16bf3a2c7089f0f3ec0b3eb303396a18776, Copyright (c) 2022-2025 Advanced Micro Devices, Inc.

Usage (run with `python -I`, and keep the clone in its own directory):

    python -I tools/gen_amd_mma_tables.py <clone> <repository root>

It writes `crates/unpopped/src/mma_amd_table.rs` (the layout modes) and
`crates/unpopped/tests/data/amd_mma_hashes.txt` (one FNV-1a hash per atom of the full
(operand, lane, value) -> element table, computed from the calculator's answers, not from the modes).
"""

import pathlib
import re
import sys
import types

COMMIT = "94b1f16bf3a2c7089f0f3ec0b3eb303396a18776"
NOTICE = """Copyright (c) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE."""

ARCH = {"cdna1": "Cdna1", "cdna2": "Cdna2", "cdna3": "Cdna3", "rdna3": "Rdna3", "rdna4": "Rdna4"}
TYPES = {"fp32": "F32", "fp16": "F16", "bf16": "Bf16", "fp64": "F64", "int8": "I8", "int32": "I32",
         "fp8": "Fp8E4M3FN", "bf8": "Fp8E5M2", "iu8": "Iu8", "iu4": "Iu4"}


def load(clone):
    stub = types.ModuleType("tabulate")
    stub.tabulate = lambda *a, **k: ""
    sys.modules["tabulate"] = stub
    sys.path.append(str(clone))
    import matrix_calculator

    return matrix_calculator


def reg_key(reg):
    pair = re.fullmatch(r"v\[(\d+):(\d+)\]", reg)
    if pair:
        return (int(pair.group(2)), 0)
    one = re.fullmatch(r"v(\d+)(?:\.\[(\d+):(\d+)\])?", reg)
    return (int(one.group(1)), int(one.group(3) or 0))


def operand_table(calc, info, wave, op):
    """`table[lane + wave * value] = column-major element id`, values in register order; None if a lane is idle."""
    m, n, k, blocks = info["m"], info["n"], info["k"], info.get("blocks", 1)
    slots = {}
    outer = {"a": (m, k), "b": (n, k), "c": (m, n)}[op]
    for block in range(blocks):
        for x in range(outer[0]):
            for y in range(outer[1]):
                i, j, kk = (x, 0, y) if op == "a" else (0, x, y) if op == "b" else (x, y, 0)
                _, reg, lanes = calc._get_reg_lanes(op, i, j, kk, block, 0, 0, 0, 0)
                ident = {"a": x + m * (y + k * block), "b": y + k * (x + n * block),
                         "c": x + m * (y + n * block)}[op]
                for lane in lanes:
                    slots.setdefault(lane, []).append((reg_key(reg), ident))
    counts = {len(v) for v in slots.values()}
    if sorted(slots) != list(range(wave)) or len(counts) != 1:
        return None
    values = counts.pop()
    table = [0] * (wave * values)
    for lane, held in slots.items():
        for v, (_, ident) in enumerate(sorted(held)):
            table[lane + wave * v] = ident
    return table


def fit(table):
    """Mixed-radix (shape, stride) modes with table[idx] = sum(digit * stride)."""
    n, base, modes = len(table), 1, []
    while base < n:
        stride, shape = table[base], 1
        while (shape + 1) * base <= n and table[shape * base] == shape * stride:
            shape += 1
        while shape > 1 and (n // base) % shape:
            shape -= 1
        if shape <= 1:
            raise SystemExit("no mode")
        modes.append((shape, stride))
        base *= shape
    for idx, want in enumerate(table):
        got, q = 0, idx
        for s, d in modes:
            got += (q % s) * d
            q //= s
        if got != want:
            raise SystemExit("not a strided layout")
    return modes


def fnv1a(data, h=0xCBF29CE484222325):
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def rust_modes(modes):
    return "&[%s]" % ", ".join("(%d, %d)" % m for m in modes)


def main():
    clone, root = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    mc = load(clone)
    classes = {"cdna1": mc.InstCalcGfx9, "cdna2": mc.InstCalcGfx9, "cdna3": mc.InstCalcGfx9,
               "rdna3": mc.InstCalcGfx11, "rdna4": mc.InstCalcGfx12}
    rows, hashes = [], []
    for arch, insts in mc.dict_insts.items():
        for name, info in insts.items():
            # not built: sparse, the xf32 inputs, and the AMD 8-bit floats (reserved element types)
            if info["sparse"] or "xf32" in name or info["in_type"].startswith("amd_"):
                continue
            for wave in [64] if arch.startswith("cdna") else [32, 64]:
                calc = classes[arch](name, info, wave)
                tables = [operand_table(calc, info, wave, op) for op in "abc"]
                if any(t is None for t in tables):
                    continue
                digest = 0xCBF29CE484222325
                for t in tables:
                    digest = fnv1a(len(t).to_bytes(4, "little"), digest)
                    digest = fnv1a(b"".join(i.to_bytes(4, "little") for i in t), digest)
                m, n, k, blocks = info["m"], info["n"], info["k"], info.get("blocks", 1)
                dt = (TYPES[info["in_type"]], TYPES[info.get("in_type_src1") or info["in_type"]],
                      TYPES[info["out_type"]])
                rows.append((ARCH[arch], name, wave, (m, n, k), blocks, dt, [fit(t) for t in tables]))
                hashes.append("%s %s %d %016x" % (ARCH[arch], name, wave, digest))

    lines = ["// SPDX-License-Identifier: MIT", "//",
             "// GENERATED by tools/gen_amd_mma_tables.py. Do not edit.",
             "// Derived from github.com/ROCm/amd_matrix_instruction_calculator at",
             "// %s:" % COMMIT, "//"]
    lines += [("// " + l).rstrip() for l in NOTICE.splitlines()]
    lines += ["", "use super::{AmdArch, Row, Ty};", "", "#[rustfmt::skip]",
              "pub(super) const ROWS: &[Row] = &["]
    for arch, name, wave, mnk, blocks, dt, modes in rows:
        lines.append(
            '    Row { arch: AmdArch::%s, name: "%s", wave: %d, mnk: (%d, %d, %d), blocks: %d, '
            "ty: (Ty::%s, Ty::%s, Ty::%s), a: %s, b: %s, c: %s }," % (
                arch, name, wave, *mnk, blocks, *dt, *[rust_modes(m) for m in modes]))
    lines.append("];")
    (root / "crates/unpopped/src/mma_amd_table.rs").write_bytes(("\n".join(lines) + "\n").encode())
    head = ["# GENERATED by tools/gen_amd_mma_tables.py. Do not edit.",
            "# Computed from github.com/ROCm/amd_matrix_instruction_calculator at " + COMMIT] + [
        ("# " + l).rstrip() for l in NOTICE.splitlines()]
    data = root / "crates/unpopped/tests/data/amd_mma_hashes.txt"
    data.write_bytes(("\n".join(head + hashes) + "\n").encode())
    print(len(rows), "atoms")


if __name__ == "__main__":
    main()
