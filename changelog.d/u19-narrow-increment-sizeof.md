kind: narrow increments, narrow loop counters and `sizeof` of a value lift
---
`unpopped-convert`: the C-family walker lifts `++`/`--` on integers narrower than `int`, `for` loops with a narrow counter, and `sizeof` of a local, an array, an array element or a pointed-to element. These declined before. Verified on the launch oracle (`tests/kernel_body_narrow_increment_sizeof.rs`).
