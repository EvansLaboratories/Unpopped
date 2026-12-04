kind: **BREAKING**: `unpopped-convert` raises `rust-version` to 1.90; it declares the Rust version it builds with and CI builds it there
---
- **Breaking (convert):** `unpopped-convert` raises `rust-version` from 1.85 to 1.90. It never built on 1.85, and did not build below 1.91. It now builds on 1.90, which its `tree-sitter` dependency needs; the other crates stay at 1.85. CI's MSRV job did not build this crate; it does now.
