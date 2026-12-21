# Labeled and binary partitions of a warp (recipe)

Status: a recipe over statements that exist; no new statement. ROADMAP: union row CUDA 31 (cooperative groups: labeled, binary and tiled partitions).

A partition splits the lanes of a warp into groups, and a group-scoped operation then runs inside each group. The IR already has both halves, so a partition is written, not added:

- **Tiled partition** (equal consecutive groups of `2^n` lanes): the lane's group is `lane >> n`, and its members are a mask of `2^n` consecutive bits. `unpopped-convert` already lifts `tiled_partition<N>` as a warp tile.
- **Binary partition** (split by a predicate): `Collective { kind: Vote(Ballot) }` of the predicate is the mask of the lanes where it holds. A lane's own side is that mask where its predicate holds and the complement where it does not (`Select`, `BitXor` with `0xFFFF_FFFF`, restricted to the warp's active lanes when the warp is not full). `tests/kernel_partition_recipes.rs` writes it.
- **Labeled partition** (split by a label, lanes with equal labels together): `Collective { kind: MatchAny }` of the label is the mask of the lanes whose label equals this lane's. It is the same shape as the binary case with `MatchAny` in place of `Ballot`.

Inside a group, `Stmt::MaskedCollective { kind, value, result, members }` runs a shuffle, reduction, scan or broadcast over the `members` mask, and `Stmt::MaskedSync` is the group's barrier. The group's size is the population count of `members`, and the lane's rank in it is the population count of `members` below the lane's own bit.

What this does not change: `MaskedSync`, `MaskedCollective` and `MatchAny` are lowered by an NVIDIA emitter only; the reference interpreter and every other emitter refuse them by name (`tests/kernel_named_participants.rs`). A kernel that needs a partition on another target keeps using the unmasked collectives over the whole warp, with the predicate folded into the value (`value = pred ? x : identity`), which every target runs.

No statement, field or variant is added by this note, so nothing in a checker, emitter or stored kernel changes.
