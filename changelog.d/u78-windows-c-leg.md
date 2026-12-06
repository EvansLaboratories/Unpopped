kind: a Windows leg in verify.yml runs the pointer C tests under MSVC (U78)
---
New CI job `windows-c` (`windows-latest`) runs `unpopped-cpu-c`'s `kernel_ptr_emit_agrees`, which compiles the emitted C
with the host compiler and compares it with the interpreter. The Linux jobs run it under the Linux compiler; this one uses
whatever `tests/support/cc.rs` finds on the Windows runner (including MSVC through vswhere). Under CI a missing compiler fails the test, so the leg cannot pass without compiling.
The same test passes locally on Windows (4 passed); the runner itself is unproven until this PR's CI runs. Branch protection must name the new check (PM).
