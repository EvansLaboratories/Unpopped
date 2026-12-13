kind: hex literals and bit operators in macros
---
`unpopped-convert`: a macro body may be a hex literal, and macro bodies and `#if` take `<<`, `>>`, `&`, `^`, `|` and `~`. A literal or left shift that C does not type as `int` (or `long`) still declines at its use, now including a large octal literal.
