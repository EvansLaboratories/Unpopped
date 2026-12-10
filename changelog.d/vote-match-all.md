kind: `CollectiveKind::MatchAll` and `VoteKind::BallotWord`, for NVIDIA emitters
---
- `CollectiveKind::MatchAll`: a subgroup's all-equal match; each lane receives the mask of all lanes when every value has the same bits, else `0`.
- `VoteKind::BallotWord(w)`, `w` in `0..=3`: one word of a ballot wider than 32 lanes.
- Only an NVIDIA emitter lowers these. The reference interpreter and `unpopped-cpu-c` refuse them by name. Both enums are `non_exhaustive`.
- Union rows: part of Slang 21 and the `match_all` part of CUDA 29, CuTe 50 and Mojo 22.
