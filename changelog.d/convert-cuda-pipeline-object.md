kind: Added
---
`unpopped-convert`: a thread-scope `cuda::pipeline` object (`make_pipeline`, `memcpy_async` of 4, 8 or 16 bytes, `producer_commit`, `consumer_wait`, `pipeline_consumer_wait_prior<N>`) lifts to the `CopyAsync`, `AsyncCommit` and `AsyncWait` statements the `__pipeline_*` calls already give; other scopes, shared state and roles decline by name.
