kind: fix: a type alias ends at the end of the block, or the inlined function, that declares it
---
A `using X = T;` or `typedef T X;` in a block, a loop body or an inlined callee is now given back at the closing brace, so a later use of `X` means what it meant before the block.
