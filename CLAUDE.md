# Unpopped: project notes for agents

## Build

- nvcc needs `-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH` (the `NVCC_APPEND_FLAGS` environment variable works; `tools/build-slot.py` sets it). Set it in any build script, CI job or self-hosted runner environment that calls nvcc outside a build slot. Why: without it `cudafe++` dies with 0xC0000005 on MSVC 14.52 and 14.53.

## Boundaries: what NOT to do

- Never run cargo outside `tools/build-slot.py`.
- Never edit `CHANGELOG.md`, crate versions or `Cargo.lock` in a lane PR; add a `changelog.d/` fragment instead.
- Never put patent numbers or readings in public text (code, comments, error strings, PRs, commits).
- Never run, launch or spawn anything on an Opus model.
- Never switch the GitHub account (`gh auth switch`).
