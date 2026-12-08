kind: tests for append and consume queues built from existing nodes
---
`tests/kernel_append_consume.rs` runs `AppendStructuredBuffer` and `ConsumeStructuredBuffer` on the oracle as a buffer
plus a fetch-add counter (union row Slang 5). No library change.
