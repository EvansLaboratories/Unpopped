# U19 CUDA census: what still declines (2026-12-16)

What was measured: the C-family walker over the Baracuda kernel corpus (`census cuda head <corpus> --real --includes`, every
template kernel lifted at the instantiations its own call sites give). Ref: `origin/main` at `474cd206` with #828 (0.143.2).
Later changes (entry pointers 0.143.5, struct-parameter arrays to 320, the half-precision atomic add helper) are not in these
numbers; rerun before relying on them.

| Measure | Count |
|---|---|
| kernels found | 583 |
| kernels lifted | 434 |
| real instantiations lifted | 2042 of 2163 |
| kernels whose every instantiation lifts / mixed / none | 411 / 23 / 40 |
| template kernels with no instantiation to give arguments | 109 |

## Failing instantiations by reason (first decline of each)

| Count | Reason | Status |
|---|---|---|
| 36 | a pointer built from an integer names no memory the checker knows | one idiom: the half and bf16 atomic add helper (a 32-bit compare-and-swap on the masked address); lifted as one atomic add since the helper change; the max, min and multiply forms of the same helper lift as a compare-and-swap loop on the element's 16 bits (`kernel_body/half_atomic_cas.rs`: a NaN operand is dropped as `fmaxf` and `fminf` drop it, which the IR's float atomic `Max`/`Min` do not) |
| 16 | a pointer place used where only Load, Store, MaskedLoad and MaskedStore take one | open |
| 15 | a template parameter with no value (benchmark probe wrappers) | no instantiation to read; not a walker limit |
| 13 | a pointer-to-struct kernel parameter | open (element type is a struct) |
| 7 | a struct parameter field that is an array of arrays or of pointers | array limit raised to 320; pointer arrays open |
| 6 | an `F64` literal in a kernel whose compute type is `F32` | deliberate decline |
| 4 | a pointer stored in an array at an offset not known to be whole elements | needs the caller's alignment claim |
| 7 | a type the walker has no model for (`half2` helper family, `SmemTile2D`) | open |
| 1 | `reinterpret_as_uint`: a union-based bit cast through a deduced call | open (union support) |

Source of the numbers: the census log of the run named above; the per-kernel list is kept with the lane's measurement
records, not in this file.

## Rerun at 0.146.3 (2026-12-18), with a control on the same corpus

The table above was measured on an earlier Baracuda tree (583 kernels found), so it is not the baseline for a later run. This rerun
measures the walker before and after the 0.143.3 to 0.146.3 changes **on one corpus with one tool and the same flags**.

* Tool: `docs/u19-census-tool/` at unpopped `3df5a661`, copied to a scratch directory and built in release mode. One deviation: the
  Slang arm of `main.rs` and the `fishstringer-slang-parse` dependency were removed from the scratch copy (it pins an older
  `unpopped-convert` and does not build against this tree); the CUDA path is untouched.
* Corpus: `git archive` of Baracuda `origin/main` at `f3e28d6a7c6ae592011b2702d1e48ec21244722b`, directory
  `crates/baracuda-kernels-sys` (574 files, 104 with a kernel, 561 kernels of which 427 are templates; `baracuda-cuda-parse` from
  the same archive). `CENSUS_LAYOUTS=1` with the stored `layouts.out`.
* Walker under test: unpopped `3df5a6619ed0bde6d4caba62e377a0cb76be1df1` (0.146.3). Control: `b05333d5bb54bc98954ae154aab9d8f870eaa9e1` (0.143.2, the
  tree of the table above). Each built into its own copy of the tool; the same two commands were run on each:
  `census cuda <label> <corpus> --args --includes` and `census cuda <label> <corpus> --real --includes`.

| Measure (same corpus, same flags) | Control 0.143.2 | 0.146.3 |
|---|---|---|
| kernels found | 561 | 561 |
| guess mode (`--args --includes`): kernels lifted (templates) | 439 (329) | 440 (329) |
| real mode (`--real --includes`): kernels lifted (templates) | 423 (313) | 425 (314) |
| real mode: every instantiation lifts / mixed / none | 399 / 24 / 35 | 420 / 5 / 33 |
| real mode: instantiations lifted | 2041 of 2156 | 2097 of 2156 |
| template kernels with no instantiation to give arguments | 103 | 103 |

Failing instantiations by first decline, 0.146.3 (59 in all; the control had 115):

| Count | Reason | Status |
|---|---|---|
| 13 | a pointer to a struct for which the caller stated no layout | declined by name (the caller's layout is needed) |
| 10 | a template parameter with no value | no instantiation to read; not a walker limit |
| 7 | an `F64` literal in a kernel whose compute type is `F32` | deliberate decline |
| 5 | a type the walker has no model for | open |
| 4 | a pointer stored in an array at an offset not known to be whole elements | needs the caller's alignment claim |
| 3 | `_kernel` (a macro-generated name) | census artifact |
| 2 | a vector value built by a namespace-qualified helper call (`hm::hadd2`) | fixed after this run (a later change resolves the short name) |
| 15 | other reasons of one or two instantiations each (a half-precision atomic helper on a non-buffer element, a call with an unexpected argument count, a fragment shape, a barrier, kernel names that are not in the corpus) | see the run log |

What moved between the two rows is the walker's: 56 more instantiations lift. The control's three largest first declines (38 a pointer built from an integer, 16 a pointer place where only a load or store takes one, 11 a struct parameter passed by pointer or in an include) no longer appear at 0.146.3. A user-defined operator on a vector
type is not supported and declines by name. The per-kernel lists are kept with the lane's measurement records.
