kind: feat: forward-mode tangents of the product reduction and the maximum and minimum scans (U54)
---
`unpopped_autodiff::forward` now differentiates a `Prod` reduction and the `Max` and `Min` scans, inclusive and
exclusive, over a `Subgroup` or `Block`. A scan tie keeps the first lane, as the reduction does; a NaN extreme has a zero
tangent. A product takes no division by a zero lane.
