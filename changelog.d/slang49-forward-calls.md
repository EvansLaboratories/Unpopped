kind: `unpopped_autodiff::forward_module`, forward mode through calls (Slang union row 49)
---
`unpopped_autodiff::forward_module(&module, entry, &wrt)` differentiates a kernel that uses `Call` or `CallTuple`: each call becomes a call of the callee's derivative, which returns the original values and then their tangents. Scalar, buffer, struct and group arguments are covered; recursive functions and a floating-point allocation passed to a call are refused by name. Tests compare the tangents with central differences of the original module under the oracle (`tests/forward_through_calls.rs`).
