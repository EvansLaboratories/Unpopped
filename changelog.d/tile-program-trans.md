kind: added
---
`tile_program`: `Trans` transposes a rank-2 tile (U65 slice 2): one `Shared` array written in element order, a barrier, a read at the swapped index, a barrier. A tile now has a shape, and tiles of different shapes in one operation are refused by name.
