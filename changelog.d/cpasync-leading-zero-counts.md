kind: **BREAKING**: `unpopped-convert` declines a `cp.async` byte count or `cp.async.wait_group` count written with a leading 0
---
Such a count now declines with `NotYetLifted`, and the message names the literal. A plain decimal count, and `0` itself, lift. Test: `a_leading_zero_cp_async_count_declines_and_names_the_literal` in `kernel_body_decode.rs`.
