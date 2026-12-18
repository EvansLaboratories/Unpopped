kind: decltype of a scalar local and decltype(auto) lift in a declaration
---
A declaration `decltype(x) y = e;` of a scalar local `x` now declares `y` with the type `x` has (not `bool`), and `decltype(auto) y = e;` deduces like `auto`. `decltype((x))`, `decltype(auto)` of a parenthesised expression (both reference types), a `decltype` of a `bool` local, and any other `decltype` expression still decline by name. `tests/kernel_body_decltype.rs` runs the forms through the launch oracle and pins the declines.
