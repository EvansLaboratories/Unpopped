# Converter behaviour fixed after release

Changes to what `unpopped-convert` produced from the same source. "First affected" comes from source markers at each release
tag; behaviour was run only at the newest `main` of the time (row 1: also run on the published 0.56.12 and 0.67.4). 0.56.12 is
the first published release with the kernel-body walker.

| # | before the fix | first affected | fixed in |
|---|---|---|---|
| 1 | A `const T&` helper parameter given a variable was read as a copy, so later writes to the variable were not seen. | 0.56.12 | 0.67.7 |
| 2 | A comparison or logical test used as a value was typed as the kernel's compute type, not C's `int`. | 0.56.12 | 0.67.11 |
| 3 | Some `__shared__` declarations (vectors, structs, `auto`, or `__shared__` after another specifier) lifted as per-thread storage. | 0.56.12 | 0.68.1 |
| 4 | A loop the walker unrolled lost the width of an integer cast in its constant. | 0.56.12 | 0.68.1 |
| 5 | A `__shared__` pointer declaration lifted as a per-thread pointer instead of being refused (an initialised form, which `nvcc` 13.3 rejects). | 0.56.12 | PENDING |
| 6 | Constant loops did not evaluate the condition and update in C's integer types. | 0.56.12 | PENDING |
| 7 | Constant arithmetic did not wrap at its type's width. | 0.56.12 | PENDING |
| 8 | A counted loop read the memory its bound or step names once, not on each iteration. | 0.56.12 | PENDING |

Row 8's "first affected" is for `*p` and a local whose address is taken; the reference-to-element form is from 0.68.0.
