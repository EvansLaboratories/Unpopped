# Unpopped: project notes for agents

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (the `NVCC_APPEND_FLAGS` environment variable works; `tools/build-slot.py` sets it). Set it in any build script, CI job or self-hosted runner environment that calls nvcc outside a build slot. Why: without it `cudafe++` dies with 0xC0000005 on MSVC 14.52 and 14.53.
