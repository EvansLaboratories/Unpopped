kind: refactor
---
Smaller kernel checks and launch (U39 slice AC): `check_layout` hands its descriptor-offset and tile-offset checks to `check_descriptor_offsets` and `check_tile_offsets`; the launch `release` hands its group search to `ready_groups`. No behaviour change.
