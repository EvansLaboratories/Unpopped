kind: **fix**: `unpopped-convert` declares the Rust version it builds with (1.90) and CI builds it there
---
- **Fixed (convert):** `unpopped-convert` declared `rust-version` 1.85 but did not build below 1.91. It now declares 1.90, which its `tree-sitter` dependency needs, and builds on it; the other crates stay at 1.85. CI's MSRV job did not build this crate; it does now.
