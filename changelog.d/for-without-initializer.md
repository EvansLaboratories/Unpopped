kind: the walker lifts `for (; cond; update)` and a general `for` whose body has a `continue`
---
`lift_kernel_in` lifts a `for` with no initializer over a variable declared before it (the grid-stride shape
`for (; i < n; i += stride)`), and a non-counted `for` whose body holds its own `continue`: the update then leads every pass
after the first, so a `continue` runs it. Both were typed declines. Checked by oracle runs in `kernel_body_general_for`.
