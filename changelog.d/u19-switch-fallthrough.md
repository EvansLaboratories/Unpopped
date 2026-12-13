kind: a `switch` that falls through lifts
---
`unpopped-convert`: a `switch` whose groups fall through into later ones, or whose `default` is not last, lifts. A fall-through past an unbraced declaration still declines. Expected values are MSVC's (`tests/kernel_body_c_conversions.rs`).
