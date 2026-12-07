kind: Fixed
---
The kernel oracle now maps every element of a `CopyAsync` destination through the allocation layout. Before, it mapped only the first element, wrote the rest contiguously and applied the layout again when the copy landed, so a valid copy into a laid-out `Shared` array trapped or put values in the wrong elements.
