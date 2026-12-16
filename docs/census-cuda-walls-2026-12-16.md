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
