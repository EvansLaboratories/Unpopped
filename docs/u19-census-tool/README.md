# The U19 decline-census tool (scratch, not part of the workspace)

`docs/options-u19-census.md` was measured with this. It is **documentation of the method**, not a crate: its `Cargo.toml` is stored as
`Cargo.toml.scratch` so cargo does not pick it up. To reproduce: copy this directory to a scratch location, rename
`Cargo.toml.scratch` to `Cargo.toml` and each `*.rs.txt` to `src/*.rs` (stored as text so the repo's analysers do not read a throwaway tool as source), fix its `path =` lines to your checkouts (it depends on this repo's `unpopped*` crates, on
`baracuda-cuda-parse` for `parse_cuda`, and on `fishstringer-slang-parse` for `SLANG`), `git archive` each corpus from `origin/main` into a
scratch `corpus/` directory (never lift from a working tree), then:

    census <cuda|slang> <label> <dir> [path-substring] [--instantiate] [--args] [--includes] [--real]

It finds kernels by **text** (`__global__` for CUDA, `[numthreads]` for Slang), lifts each with `lift_kernel_in` under one generic context
(block 128, dynamic shared 49152 B, `__CUDACC_VER_MAJOR__` 13, `__CUDA_ARCH__` 800), and prints the first decline per kernel. `--instantiate`
is a HEURISTIC (template type parameters become `float`, non-type ones `128`, file-wide); it shows what is behind a template, it is not an
instantiation. **`--args`** is the per-kernel version of that heuristic made through the caller's API: each template parameter of the kernel is given to
`LiftContext::with_type` (`float`) or `with_const` (the literal default or `128`). **`--includes`** resolves each `#include "x"` of a file against the other
files of the corpus and hands the text to `LiftContext::with_include` (nearest path, `CENSUS_OLD_INCLUDES=1` restores the first-found resolution). The 141, 146,
157 and 166 of `docs/options-u19-census.md` and the figures below were measured with `--args --includes`; the stored tool used to be an older copy that
had neither flag (a reviewer's catch on #386), and is now the version that produced the figures below. `baracuda-cuda-parse@ce2911956` pins `unpopped-convert ~0.47`, so its `CUDA` constant cannot be passed to this walker; the tool
builds the same `Frontend` from its exported `parse_cuda` and a copy of its (private) residue list.

**`--real`** (a later mode of the same tool; `real.rs.txt` is its file, and `main.rs` `include!`s it) reads each template kernel's REAL instantiations from the corpus
(a launch-site call, an explicit specialisation, a macro use that gives arguments) and lifts each; it prints, per kernel, ALL / MIXED / NONE (every, some or no real
instantiation lifts), the count of real instantiations that lift, and the kernels for which no instantiation can be found (`no instantiation`). `RAWINST` lines on stderr
(`CENSUS_RAW=1`) give the raw first decline of each failing instantiation. At the head of #386 there is no `LiftContext::with_struct_layout` (U38d lands later), so the
stored `with_gguf_layouts` is a stub that adds none.

## What this tool measured at the head of #386 (2026-11-23), with its control

Same tool (the files in this directory), same corpus (a `git archive` of Baracuda `origin/main` taken 2026-11-21 evening and not re-archived since: 564 files scanned, 94
with a kernel, 535 kernels of which 408 are templates and 11 prototypes only; its `baracuda_loss.cuh` equals Baracuda main at `f7fd28d74`), `baracuda-cuda-parse` as of Baracuda
`ce2911956`. Two instruments, **not comparable with each other**:

* **guess mode** (`--args --includes`): every template parameter of a kernel is set to `float` (type) or `128`/its default (value), whatever the real call sites use. A kernel
  counts as lifted when it lifts with those guesses, so this is an **upper bound**: the figures 141, 146, 157, 166 and 253 quoted so far (the changelog, the census note, the PR
  description) are all guess-mode figures.
* **real mode** (`--real --includes`): each kernel is lifted at its real instantiations. This is the instrument that says what lifts in the corpus as it is built.

| walker at | guess mode: kernels lifted (of them templates) | real mode: kernels lifted (templates) | real mode: ALL / MIXED / NONE of the 433 kernels with an instantiation | real mode: instantiations lifted | no instantiation found |
|---|---|---|---|---|---|
| `6ba67c7c` (head of #386; no `.rs` file differs from `1a55b0e6`: the stamp commit moves changelog fragments and bumps version strings) | **253 of 535** (228) | **201 of 535** (176) | 130 / 71 / 232 | 748 of 2014 (37.1%) | 102 |
| `ebf5342e` (base of the last six slices; the control, same tool, flags and corpus) | 205 of 535 (194) | 163 of 535 (152) | 75 / 88 / 270 | 472 of 2014 (23.4%) | 102 |

The control differs from the head with the tool, flags and corpus fixed, in both instruments, so the differences are the walker's. The figures the PR description used to carry
for the control (205 / 240 / 247) came from earlier copies of the tool and a second include-resolution method and are withdrawn; 205 is now the control's guess-mode figure,
measured with this directory. Reading a headline: it counts kernels or instantiations whose lift returned `Ok` (the checker included); it is not a count of kernels that are correct on a
device. A run of this tool on `lane/u19-walls-2` (a later branch, which adds struct layouts) is a different tree and is not comparable with these rows.

## Struct layouts (U38d, 2026-12-03)

`CENSUS_LAYOUTS=1` supplies the gguf block layouts of `layouts.out` (put it beside `Cargo.toml`) through
`LiftContext::with_struct_layout`. The file is Baracuda's own compiled-harness output, copied unchanged from Baracuda commit
`41cb42a9f`, `docs/gguf-layouts/layout_harness.out`. Corpus: Baracuda `5611265f0` (565 files, 539 kernels). The same binary,
flags and corpus, walker at this slice on main `ff5c8f78`:

| | guess mode (`--args --includes`) | real mode (`--real --includes`) | real instantiations lifted |
|---|---|---|---|
| without layouts (control) | 320 of 539 | 306 | 1714 of 2043 |
| with layouts | 395 of 539 | 380 | 1788 of 2043 |

## Re-run after the b1 `mma.sync` lift (0.75.2, 2026-12-05)

Corpus: `crates/baracuda-kernels-sys` of Baracuda `9ce03020c` (565 files, 539 kernels, 412 templates). `baracuda-cuda-parse` from the same archive,
`fishstringer-slang-parse` from fishstringer `10a2fa634` (linked, no Slang census run). `CENSUS_LAYOUTS=1`, `census cuda <label> <dir> --args --includes [--real]`.
Head is `9a43e8be`, whose tree equals main `99ad854e` (#625); the control is `4ee1f411`, the commit before it, with the same tool, flags and corpus.

| walker at | guess mode: kernels lifted (of them templates) | real mode: kernels lifted (templates) | real mode: ALL / MIXED / NONE | real instantiations lifted | no instantiation found |
|---|---|---|---|---|---|
| `99ad854e` | 408 of 539 (304) | 393 of 539 (289) | 353 / 40 / 44 | 1827 of 2043 | 102 |
| `d6d2fa18` (`&&`/`\|\|` conditional reads, on `99ad854e`) | 412 of 539 (307) | 397 of 539 (292) | 355 / 42 / 40 | 1838 of 2043 | 102 |
| `4ee1f411` (control) | 406 of 539 (304) | 391 of 539 (289) | 351 / 40 / 46 | 1825 of 2043 | 102 |

The decline class that disappears between the two is the b1 `mma.sync` asm template (2 kernels, first example `gemm_bin_rcr_sm89_kernel`). The corpus differs
from the section above (`5611265f0`), so its figures are not comparable with these.

## `(T)-x` and float classification (2026-12-05, on `1337ca32`)

Same tool, flags and corpus as the section above, real mode. Control: `1337ca32` (397 of 539 kernels, ALL / MIXED / NONE 355 / 42 / 40,
1838 of 2043 real instantiations). With the change: 397 of 539 kernels, 359 / 38 / 40, 1842 of 2043. The four instantiations are of the
`lp_pool` backward kernels; their remaining first decline is `the type `T`` in `baracuda_atomic.cuh`.

## Deduced function templates (2026-12-05, on `77f5f5fd`)

Same tool, flags and corpus as the section above (`9ce03020c`, `CENSUS_LAYOUTS=1`, `--args --includes --real`), walker at the branch head `77f5f5fd`
(`using namespace nvcuda;` and a template deduced from its `T*` argument, on main `d595db3e`). Control: `d595db3e`, from the section above
(359 / 38 / 40, 1842 of 2043; its `--real` run was not repeated here, so the comparison is across two runs of one tool and corpus, not a same-time pair).
With the change: 399 of 539 kernels in guess mode, ALL / MIXED / NONE 359 / 40 / 38, **1846 of 2043** real instantiations. The four instantiations
are the `float` and `double` ones of `lp_pool1d_bw_kernel` and `lp_pool2d_bw_kernel` (2 of 4 each lift); the other two of each
(`__half`, `__nv_bfloat16`) still decline on `T` in `baracuda_atomic.cuh:68`, as they must, since an explicit specialisation of `add` exists for those types.

## Overloads picked by argument type (2026-12-06, on `d8876653`)

Same tool, flags and corpus. Control: the section above (`77f5f5fd`: 359 / 40 / 38, 1846 of 2043). With the change: 399 of 539 kernels in guess mode,
ALL / MIXED / NONE 358 / 41 / 38, **1845 of 2043**. A first version that told overloads apart by their pointer parameters only measured 1823 of 2043: it declined every
scalar overload pair (`acc_fabs(float)`/`(double)`), which is why scalar parameters are now told apart by the exact argument type.

The one-instantiation loss is a correction, not a regression. Before, the walker kept ONE definition per function name (the first in source order), so every
instantiation of `lp_pool*_kernel` inlined `acc_pow(float, float)` (`__powf`), the `double` ones included: a double kernel was lifted as an approximate float power. The `double`
instantiations now reach `acc_pow(double, double)` and decline on `pow` (a call the Baracuda frontend does not map). `reduce_prod_backward_group_kernel` goes from 1 of 4
to 4 of 4 for the same reason (its `F16`/`Bf16`/`F64` instantiations had inlined the `F32` overload and declined on an implicit pointer conversion).
The two numbers are the same tool and corpus at two heads, not a same-time pair.

## Template instances added before the kernel (2026-12-06, on `28b4eec5`)

Same tool, flags and corpus (`9ce03020c`, `CENSUS_LAYOUTS=1`, `--args --includes --real`). Control: the section above (main `9a218b68`, 358 / 41 / 38, 1845 of 2043; two
runs at two heads, not a same-time pair). With the change: 400 of 539 kernels in guess mode, ALL / MIXED / NONE **371 / 29 / 37**, **1898 of 2043** real instantiations (+53).

The class and function template instances the walker adds (`Trait<float>` to a plain struct, `helper<T>(..)` to a plain function) used to be appended at the END of the
source. In a real `.cu` or `.cuh` an earlier region the parser cannot read (a trailing macro call with multi-line arguments, a host `<<<` launch) swallowed them, so a kernel that
used one found no struct, no static member and no trait. They now go immediately before the kernel. 12 kernels left the MIXED list; `log_cumsum_exp_backward_kernel`
(`typename DT::Compute`) is one, and the decline text appears 0 times in the run's raw declines. Each instantiation that was already lifting still lifts.

## f32 constants of the fast-math intrinsics in a double kernel (2026-12-06, on `d129f056`)

Same tool, flags and corpus (`9ce03020c`, `CENSUS_LAYOUTS=1`, `--args --includes --real`), run back to back at `1d5c1d45` (control) and `d129f056`. The tool's
`ALL-vs-ANY` line (its own population, 2073 real instantiations on this run, not the 2043 of the sections above): ALL / MIXED / NONE 384 / 29 / 49 to **386 / 27 / 49**,
instantiations lifted **1911 to 1917 (+6)**, `RAWINST` declines 162 to 156. The six are the `T = double` instantiations of `causal_conv1d_fwd_kernel` and
`causal_conv1d_bwd_kernel` (`Mul(F32, F64)` at `__expf(-x)`); the decline text appears 0 times after, 6 before.

## `enum` and `enum class` (2026-12-06, on `1084a862`)

Same tool, flags and corpus, run back to back with the section above (`d129f056`, 1917 of 2073, 156 `RAWINST` declines). With the change: **1917 of 2073, 156**, ALL / MIXED / NONE
386 / 27 / 49: **no instantiation count moves on this corpus.** The decline text `the type ba::adamMode_t` goes from 3 to 0, and the same three `adam_kernel_launch`
instantiations now decline one step later, on `the field tl.*  addresses[(4)][MAX_TENSORS_PER_LAUNCH] of a struct parameter` (a pointer-array field in a struct parameter: ruled, Baracuda flattens it,
`docs/options-u19-slice5-decode-census.md`). The slice is the walker's missing enum support, tested on the oracle (`tests/kernel_body_enums.rs`), not a census gain.

## Octal and suffixed macro literals (U77, 2026-12-07)

Same tool, flags and corpus (`9ce03020c`, `CENSUS_LAYOUTS=1`, `CENSUS_RAW=1`, `--args --includes --real`), one run after the other: control `68131f94`,
change `f5667470`. The two outputs differ only in the run label, and the raw declines are identical: 403 of 539 kernels lifted, 377 / 26 / 34
ALL / MIXED / NONE, 1920 of 2043 real instantiations in both. On this corpus the new macro declines cost nothing. This says nothing about whether the
corpus contains either construct.


## The math-call tables (2026-12-27)

The frontend the tool builds registers no math calls, so every `fabsf`, `fmaxf` or `powf` declines and hides the real gaps. Copy
`cuda_unary_fn` and `cuda_binary_fn` from `baracuda-cuda-parse` into the scratch copy and add
`.with_intrinsics(cuda_unary_fn, cuda_binary_fn)` to `cuda_frontend()`. On Baracuda `47606ff5a` with that change and this walker,
2111 of 2156 real instantiations lift.
