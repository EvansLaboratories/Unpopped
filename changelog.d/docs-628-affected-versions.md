kind: docs, the versions affected by two defects fixed in 0.75.6
---
Two defects fixed in 0.75.6 (#628), with the versions each affected. (1) In `unpopped-cpu-c`, the C for a lane of a
`Pack` of narrow floats (`F16`/`Bf16`) computed on the bit patterns as integers, so a kernel with a packed local and
such a lane-wise operator stored integers (3 and 2 for 1.0 + 2.0 and 1.0 * 2.0) with status 0. Affected: 0.69.3
through 0.75.5; fixed in 0.75.6. Run at 12 git tags (0.68.3 and 0.69.1 refuse the kernel; 0.69.3 to 0.75.5 give the
wrong bytes; 0.75.6 and 0.75.7 agree with the expected values); versions with no tag were not run. (2) The launch
interpreter trapped `Unsupported` on an integer lane of a `BitcastPacked`: before 0.75.6. Run at v0.60.1, v0.66.14,
v0.66.16, v0.69.4, v0.75.5 (trap) and v0.75.6 (correct); below v0.60.1 it is read, not run.
