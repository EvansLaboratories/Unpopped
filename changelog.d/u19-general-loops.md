kind: any `for` header, and `continue` in `do`
---
`unpopped-convert`: a `for` that is not a counted loop may have an assignment, several names or nothing as its initializer, and may leave out its condition or update; a `do` body may `continue`. Expected values are MSVC's (`tests/kernel_body_general_loops.rs`).
