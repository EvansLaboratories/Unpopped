kind: the oracle traps a store to a bulk copy's global source while the copy is in flight (ROADMAP U51)
---
A global element a `CopyBulk` or `CopyUnpack` reads is in flight until a thread of the issuing block completes an `MbarWait` covering the copy; a generic `Store` to it before that is the new `KernelTrap::WriteToInFlightAsyncReadGlobal` (additive: `KernelTrap` is non-exhaustive). **Behaviour change:** such a kernel ran before. No copied byte moves. A raw source is not marked, an atomic writer is not checked, and the roadmap commit also records the US8321849B2 re-read triggers.
