kind: a counted loop whose bound changes out of sight now declines
---
`unpopped-convert` fix: a `for` whose bound or step the body changed through a lambda, a struct method or a namespaced function lifted as a `For`, which reads the bound once, and so ran more passes than C. The lowered body is now checked and such a loop declines (`tests/kernel_body_loop_hidden_writes.rs`).
