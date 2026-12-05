kind: docs: which versions accepted an `F4E2M1`/`B1` `Store` outside `Private` (note to `0.73.0`)
---
Note to `0.73.0` (U9b).
`check_kernel` now refuses a `Store` of `F4E2M1` or `B1` outside `Private` memory. Versions 0.32.1 to 0.71.0 accepted it.
No published emitter we ran lowered such a store (`unpopped-cpu-c` every version, of which those up to 0.32.1 have no kernel
entry point; `baracuda-cuda-emit` the 16 that build with the probe; Slang, WGSL, SPIR-V, HLSL and GLSL latest only:
`fishstringer-slang-emit` 0.19.0, `unpopped-slang` 0.35.3, `vulkane-wgsl-emit`, `vulkane-spirv-emit`, `vulkane-hlsl-emit` and
`vulkane-glsl-emit` 0.40.0), so we measured no wrong or torn result. Not run: older versions of the Slang, WGSL, SPIR-V, HLSL
and GLSL emitters, `unpopped-harness`, scalar-parameter values, and emitters not on crates.io.
