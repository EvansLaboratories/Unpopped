# Unpopped: project notes for agents

## Build

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (the `NVCC_APPEND_FLAGS` environment variable works; `tools/build-slot.py` sets it). Set it in any build script, CI job or self-hosted runner environment that calls nvcc outside a build slot. Why: without it `cudafe++` dies with 0xC0000005 on MSVC 14.52 and 14.53.

## Boundaries: what NOT to do (ask the PM before making an exception)

- Do not run cargo outside `tools/build-slot.py`, except read-only `cargo metadata` and `cargo tree`.
- Do not edit `CHANGELOG.md`, crate versions or `Cargo.lock` in a lane PR; add a `changelog.d/` fragment, unless pm-assist asks for the edit.
- Do not put patent numbers or analysis in public text (code, comments, error strings, PRs, commits), unless the PM rules the text private.
- Do not compute the block field or the group-of-blocks field of a tiled surface address anywhere, the oracle included: `Stmt::SurfaceStore` stays NVIDIA-only and the oracle keeps refusing it (CireSnave ruling 2026-12-26, ROADMAP U21). A change needs a fresh review through the private records process first.
- Do not add any of these without a fresh review through the private records process first (ROADMAP U112): a named `CollectiveKind` or IR statement that carries a 64-bit select as per-lane control bits; an emitter or pass that recognises the composed cross-lane form and writes a lane-permute instruction or a named intrinsic; any form that sorts.
- Do not run, launch or spawn anything on an Opus model, unless CireSnave changes that rule.
- Do not switch the GitHub account (`gh auth switch`), unless you are the PM session and the PM rules allow it.
