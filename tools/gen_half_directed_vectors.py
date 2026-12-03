#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Independent binary16 / bfloat16 rounding reference for tests/numerics_half_directed.rs (ROADMAP U43b).

Exact rationals (fractions.Fraction, math.isqrt) rounded against the target grid; shares no code with
crates/unpopped/src/numerics_f64.rs. Written by the unpopped lane (standard library only, no copied vectors), under the
repository's licence. The operands come from a SHA-256 counter, so the output is reproducible:
    python tools/gen_half_directed_vectors.py > crates/unpopped/tests/data/numerics_half_directed.txt
One row: `type op mode a b c result`, operands and result as 16-bit hex words.
"""
import hashlib
import itertools
import math
import sys
from fractions import Fraction

# name: (explicit mantissa bits, exponent bits)
FORMATS = {"f16": (10, 5), "bf16": (7, 8)}
ARITY = {"add": 2, "sub": 2, "mul": 2, "div": 2, "fma": 3, "sqrt": 1}


def draws():
    """An endless, fixed sequence of 32-bit numbers: SHA-256 of a running counter. A test-vector picker, nothing secret."""
    for n in itertools.count():
        digest = hashlib.sha256(f"U43b half vectors {n}".encode()).digest()
        for at in range(0, 32, 4):
            yield int.from_bytes(digest[at : at + 4], "big")


def finite_words(fmt):
    m, e = FORMATS[fmt]
    top = ((1 << e) - 1) << m
    return [w for w in range(1 << 16) if (w & top) != top]


def value(fmt, w):
    m, e = FORMATS[fmt]
    bias = (1 << (e - 1)) - 1
    exp, frac = (w >> m) & ((1 << e) - 1), w & ((1 << m) - 1)
    sig = frac if exp == 0 else frac | (1 << m)
    mag = sig * Fraction(2) ** (max(exp, 1) - bias - m)
    return -mag if w >> 15 else mag


def round_word(fmt, mode, mag, neg):
    """The word of the positive magnitude `mag` (negated if neg) rounded in `mode`; the finite words are monotone in value."""
    m, e = FORMATS[fmt]
    inf = ((1 << e) - 1) << m
    sign = 0x8000 if neg else 0
    lo, hi = 0, inf - 1  # the largest finite word not above mag
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if value(fmt, mid) <= mag:
            lo = mid
        else:
            hi = mid - 1
    below = value(fmt, lo)
    if below == mag:
        return sign | lo
    # the next grid point; above the largest finite one it is the first value the exponent range cannot hold
    above = value(fmt, lo + 1) if lo + 1 < inf else 2 * below - value(fmt, lo - 1)
    if mode == "rn":
        mid = (below + above) / 2
        up = mag > mid or (mag == mid and lo & 1 == 1)
    else:
        up = (mode == "ru" and not neg) or (mode == "rd" and neg)
    return sign | (lo + 1 if up else lo)  # lo + 1 == inf when up past the largest finite value


def zero(neg):
    return 0x8000 if neg else 0


def result(fmt, op, mode, a, b, c):
    x, y, z = value(fmt, a), value(fmt, b), value(fmt, c)
    sa, sb, sc = a >> 15, b >> 15, c >> 15
    m, e = FORMATS[fmt]
    inf = ((1 << e) - 1) << m
    if op == "sqrt":
        if x == 0:
            return a
        if x < 0:
            return None
        # a root with 400 extra bits; a remainder puts the true value strictly above it, below any grid point or midpoint
        k = 400
        n = x * Fraction(4) ** k
        r = math.isqrt(int(n))
        root = Fraction(r, 2**k)
        if root * root != x:
            root += Fraction(1, 2 ** (k + 1))
        return round_word(fmt, mode, root, False)
    if op in ("mul", "div"):
        neg = sa != sb
        if op == "div" and y == 0:
            return None if x == 0 else inf | zero(neg)
        s = x * y if op == "mul" else x / y
        return zero(neg) if s == 0 else round_word(fmt, mode, abs(s), neg)
    if op == "add":
        t, u, st, su = x, y, sa, sb
    elif op == "sub":
        t, u, st, su = x, -y, sa, 1 - sb
    else:
        t, u, st, su = x * y, z, sa ^ sb, sc
    s = t + u
    if s == 0:
        both = t == 0 and u == 0 and st == su
        return zero(st if both else mode == "rd")
    return round_word(fmt, mode, abs(s), s < 0)


def main():
    stream = draws()
    out = []
    for fmt in FORMATS:
        m, e = FORMATS[fmt]
        top = (((1 << e) - 1) << m) - 1
        one = ((1 << (e - 1)) - 1) << m
        special = [0, 1, (1 << m) - 1, 1 << m, one, one + 1, one - 1, top, top - 1, one + (1 << m)]
        special += [w | 0x8000 for w in special]
        words = finite_words(fmt)
        for op, n in ARITY.items():
            for mode in ("rn", "rz", "rd", "ru"):
                rows = 0
                while rows < 40:
                    def pool():
                        # two operands in five are special values
                        table = special if next(stream) % 5 < 2 else words
                        return table[next(stream) % len(table)]

                    a, b, c = pool(), pool() if n > 1 else 0, pool() if n > 2 else 0
                    r = result(fmt, op, mode, a, b, c)
                    if r is None:
                        continue
                    out.append(f"{fmt} {op} {mode} {a:04x} {b:04x} {c:04x} {r:04x}")
                    rows += 1
    sys.stdout.buffer.write(("\n".join(out) + "\n").encode())


main()
