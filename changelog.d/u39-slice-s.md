kind: refactor
---
Smaller kernel checks (U39 slice S): `check_tile_mma` hands its accumulator rule to `tile_accumulator_ok`, and `check_copy_bulk` hands its sub-byte alignment checks to `check_bulk_alignment`. No behaviour change.
