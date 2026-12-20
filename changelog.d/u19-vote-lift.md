kind: the kernel-body frontend lifts `__ballot_sync`, `__any_sync` and `__all_sync`
---
A full-mask (`0xffffffff`) vote in a 32-lane subgroup lifts to the IR's subgroup `Collective::Vote` (`Ballot`, `Any`, `All`), returning a `U32`. A partial member mask, a wrong argument count and a launch whose subgroup is not 32 decline by name. Covered by `tests/kernel_body_sync_votes.rs`.
