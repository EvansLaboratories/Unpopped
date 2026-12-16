test: independent checks of block-scoped aliases, loop bounds above the counter's range and pointer-derived barrier uniformity
---
Oracle-value tests of a block alias in an `if`, an `else`, a loop body, three nested blocks, a struct alias's static members and an inlined callee; of counted loops whose bound is above the counter's maximum (each leaves early, so C's count is known); and of barriers under an integer or comparison made from an offset or selected pointer. Each is red before the fix and green with it.
