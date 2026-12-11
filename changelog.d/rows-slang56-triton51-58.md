kind: tests for the shader clock, persistent kernels and warp specialization (Slang row 56, Triton rows 51 and 58)
---
Tests only; no API change. Two clock reads (`Stmt::ReadCounter`) subtract to a `U64` elapsed count. A kernel whose two
warpgroups take a producer and a consumer role, each with its own `Stmt::RegisterBudget` count, joined by a named barrier,
runs in the reference interpreter; without the consumer's wait it does not. The whole-tile persistent loop test now names the
Triton row it covers. Stream-K work division and cluster launch control are not covered here.
