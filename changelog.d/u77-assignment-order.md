kind: an assignment evaluates its right side first
---
`unpopped-convert`: an assignment to a buffer or array element whose sides write something (`a[i++] = i`) now evaluates the right side before the target, as C++17 does (`tests/kernel_body_assignment_order.rs`, expected values from MSVC). A member of such a target declines.
