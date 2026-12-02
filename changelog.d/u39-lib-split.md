kind: refactor: the last unpopped-convert files over 500 lines split, no behaviour change
---
The walker crate's `lib.rs` (1717 lines), `kernel_body/pointer.rs` and `kernel_body/inline.rs` are split into smaller modules: pure moves of functions and impl blocks, with no change to what any source lifts to. The no-grammar guard test now reads the test module from `src/tests.rs`. Verified by a byte-equal dump of the lift result over the corpus before and after, a multiset comparison of every function body, the workspace suite, clippy, fmt and doc (ROADMAP U39).
