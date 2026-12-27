kind: feat: reverse mode admits an overwrite after a read across a barrier (U54 step 1)
---
Reverse mode of a launch of one block of one dimension now admits a store to a float Shared or Global allocation after another thread read the same element, when no phase both stores and loads the allocation. The gradient matches finite differences on a double buffer without a tape. A phase that both stores and loads an allocation still refuses by name.
