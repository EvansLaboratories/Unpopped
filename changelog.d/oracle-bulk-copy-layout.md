kind: Fixed
---
The kernel oracle now maps every element of a `CopyBulk` or `CopyUnpack` destination through the allocation layout. A copy into a laid-out `Shared` array that did not start at element 0 left the named elements unwritten.
