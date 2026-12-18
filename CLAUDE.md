# Unpopped: project notes for agents

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (the `NVCC_APPEND_FLAGS` environment variable works; `tools/build-slot.py` sets it). Set it in any build script, CI job or self-hosted runner environment that calls nvcc outside a build slot. Why: without it `cudafe++` dies with 0xC0000005 on MSVC 14.52 and 14.53.

Do not: run cargo outside `tools/build-slot.py`; edit `CHANGELOG.md`, crate versions or `Cargo.lock` in a lane PR (use a `changelog.d/` fragment); put patent numbers or readings in any public text.
