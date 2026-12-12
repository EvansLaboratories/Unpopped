# Rows ruled outside the IR (2026-12-11)

Ruled by the project owner on 2026-12-11: the rows scored `OUTSCOPE` are outside the IR, except Triton 61, which gets built.
Each stays listed here with the layer that would own it, so a later host or tool layer starts from this list. Row numbers and
descriptions are those of the per-language files beside this one; their scores are unchanged.

| Owning layer | Rows | What they are |
|---|---|---|
| Host runtime (allocation, launch, streams, graphs, transfers) | CUDA 8 | managed and unified memory |
| | CUDA 16 | programmatic dependent launch (the edge between launches) |
| | CUDA 27 | memory sync domains |
| | CUDA 92 | graphs, streams, events |
| | CuTe 63 | multi-kernel host graph |
| | ThunderKittens 49 | copy engines, IPC and virtual memory management |
| | Mojo 60 | custom-op registration and shape inference |
| Front end (translator, before the IR) | Slang 46 | link-time specialization |
| | Slang 48 | macros, `constexpr`, `static const` |
| | Triton 3 | alignment auto-specialization, `noinline` |
| | Triton 70 | `language.extra`, `target_info` compile-time queries |
| | Mojo 58 | compile-time hardware queries |
| | Mojo 69 | closures (lifted to `Call` with explicit captures) |
| | Mojo 73 | inline MLIR and the compile package |
| | CUTLASS 39 | EVT DAG visitor (a traversal API) |
| | CUTLASS 91 | DSL Block API and tracing |
| Emitter or target backend (lowering choice, compile options, metadata) | CUDA 14 | `__launch_bounds__`, `__maxnreg__` |
| | Triton 44 | `num_warps` (fixed by the block size) |
| | Triton 47 | `maxnreg` |
| | Triton 63 | AMD buffer ops and data mover |
| | Triton 68 | backends |
| | Mojo 29 | reduction on tensor cores (a lowering of an existing reduction) |
| | Mojo 59 | vectorize, parallelize, tile (schedule choices) |
| | Mojo 74 | the same source on CPU and GPU |
| | Slang 54 | inline SPIR-V and capability atoms |
| | Slang 57 | vendor extensions, demote-to-helper |
| Target tables (`unpopped-vocab`) | CUTLASS 96 | target-specific facts |
| Tuning and profiling tools | Triton 48 | autotune and heuristics |
| | Triton 49 | tile-size meta-parameter config space and sweep |
| | Triton 69 | Proton profiling |

Thirty rows. Triton 61 (`convert_layout`) is the thirty-first of the original list and is built (`Stmt::TileConvert`, `ROADMAP.md` U106).
