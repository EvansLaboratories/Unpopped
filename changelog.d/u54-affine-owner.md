kind: feat: reverse mode admits an affine owner index across a barrier (U54)
---
In a launch of one block of one dimension, a store to a float Shared or Global allocation at threadIdx.x times a nonzero constant plus a constant is admitted across barriers, as threadIdx.x alone is. An index two threads share, a zero stride and a non-affine index still refuse by name.
