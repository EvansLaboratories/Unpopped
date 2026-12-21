kind: `__match_any_sync` lifts to the subgroup `MatchAny` collective
---
The converter lifts `__match_any_sync(0xffffffff, v)` to `Collective { kind: MatchAny, scope: Subgroup }`, the mask of lanes whose value is bit-for-bit equal, under the same full-mask and 32-lane rules as `__ballot_sync`; a partial mask or a wrong argument count declines by name. `__match_all_sync` (it also writes a predicate through a pointer) still declines. Only an NVIDIA emitter lowers the statement. Verified by `crates/unpopped-convert/tests/kernel_body_sync_votes.rs`.
