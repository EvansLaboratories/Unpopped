kind: preprocessor comparisons and dependent macros follow C
---
`unpopped-convert`: in `#if`, `==`/`!=` bind looser than `<`/`>`; a condition that mixes a `u` literal with a value below zero declines; and a macro computed from a macro that is later redefined or undefined no longer keeps its old value (it declines at a use).
