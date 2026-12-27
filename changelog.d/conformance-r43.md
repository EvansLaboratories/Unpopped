kind: test
---
Conformance round 43: a mutation pass over `decltype` declarations in `kernel_body/decltype.rs` (U77). 11 mutants; the existing suites killed 6, and the new `kernel_body_decltype_edges.rs` (3 tests: a spaced `decltype( x )`, a float `decltype(auto)`, a parenthesised value anywhere in a declarator list declines) kills 3 more (9/11). The 2 survivors are judged equivalent, not proven: the `decltype((..))` prefix check (the inner text is not a local's name, so the lookup declines the same way) and the `__shared__` refusal (an earlier declaration check already refuses it).
