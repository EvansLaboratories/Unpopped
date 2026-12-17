kind: test: a pointer-to-struct local initialised from a laid-out pointer parameter (red until lifted)
---
Tests only. `const S* row = x + r * n;` then `S a = row[i];` over a caller-stated layout is declined as "a struct declarator that is not a plain name"; the tests state the byte-level behaviour and are red until it is lifted. Found by lifting the Baracuda `sort_block_kernel` with a struct element type.
