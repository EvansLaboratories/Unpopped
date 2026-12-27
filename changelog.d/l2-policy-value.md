kind: **BREAKING**: an L2 cache policy value replaces the bare L2 priority
---
ROADMAP U101. `Stmt::CopyTensor`, `CopyTensorMulticast`, `PrefetchTensor` and `CopyTensorStore` take
`l2: Option<L2Policy>` (was `Option<L2Eviction>`); `Stmt::AtomicRmwL2` and `AccessMark::L2` take `L2Hint` (was
`L2Eviction`). `L2Hint` is a priority or a caller-stated fraction (`L2Fraction`, in (0.0, 1.0]) with a chosen secondary
priority; `L2Policy` is a hint or an address range. Migration: `Some(p)` becomes `Some(p.into())`, `l2: p` becomes
`l2: p.into()`. A serialized priority changes shape and an old one does not load. NVIDIA only, as before.
