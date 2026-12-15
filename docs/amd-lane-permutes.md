# AMD cross-lane permutes in the kernel IR (ROADMAP U112)

The IR needs no new statement for these: each is a `Shuffle` or a `Broadcast` with a computed operand, sometimes with a
`Select`. `crates/unpopped/tests/kernel_collective_lane_maps.rs` runs every row on the interpreter. It shows what the
IR computes for each formula, not that a device intrinsic does the same: nothing here was run on AMD hardware, and no
emitter writes these intrinsics.

`i` is the lane id (`ExecId::LaneId`), `j = i & 15` the lane's place in its row of 16, and `sel` the 64-bit
lane-select value (4 bits per place). All lanes of the subgroup are taken to be active.

| LLVM intrinsic (`llvm.amdgcn.`) | in the IR | lanes needed |
|---|---|---|
| `readfirstlane` | `Broadcast { lane: 0 }` | any |
| `readlane(v, l)` | `Broadcast { lane: l }` | any |
| `writelane(v, l, old)` | `select(i == l, v, old)` | any |
| `permlane16` | `Shuffle Idx (i - j) + ((sel >> 4j) & 15)` | 16 or more |
| `permlanex16` | `Shuffle Idx ((i - j) ^ 16) + ((sel >> 4j) & 15)` | 32 or 64 |
| `permlane64` | `Shuffle Xor 32` (with 32 lanes every lane reads itself) | 32 or 64 |
| `permlane16.swap(a, b)` | odd row: `a' = Shuffle Xor 16 (b)`; even row: `b' = Shuffle Xor 16 (a)`; the rest unchanged | 32 or 64 |
| `permlane32.swap(a, b)` | `i >= 32`: `a' = Shuffle Xor 32 (b)`; `i < 32`: `b' = Shuffle Xor 32 (a)`; the rest unchanged | 64 |

- `Idx` takes its index modulo the subgroup size, so a subgroup below the size in the last column silently reads a
  different lane. A kernel that uses a row of the table must require that size in its launch.
- Both results of a swap are computed from the values before the swap.
- **Inference:** the source says `permlanex16` gathers across two rows but not which two are paired. The table pairs a
  row with its neighbour (`^ 16`). Check this against a device or a readable specification before an emitter relies on
  it.
- Not covered: the `_var` forms, which the source does not describe, and the flags for inactive lanes.

## Source

The LLVM Project, `llvm/docs/AMDGPUUsage.rst` at tag `llvmorg-21.1.0`, licensed Apache-2.0 with LLVM exceptions
(SHA-256 `e6a6eb6969d2e58151fb3e1f8829875a28b8f528f7dc542925d96be215705a46`). The behaviour is restated in our own words;
no text is copied. No AMD ISA manual was read.
