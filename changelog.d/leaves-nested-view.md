kind: **BREAKING**: `View::Nested`, a view with hierarchical axes (CUDA 54)
---
- `View::Nested` reads each iteration axis through a list of `(extent, stride)` modes, fastest first. `view_layout::layout_to_nested_view` makes one (or a `View::Layout`) from a layout and the iteration extents. The interpreter and `view_to_layout` read it; a lift declines it. `View::declared_extents` gives the extents a view carries.
