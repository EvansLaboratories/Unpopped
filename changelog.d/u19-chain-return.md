kind: **feat**: the walker lifts chained assignment and `return f(...);` in a `void` function
---
- **Added (convert, U19):** `a = b = e;` with a named inner target lifts: the inner assignment first, then the outer one reads its
  converted value. Oracle runs in `kernel_body_chained_assignment`.
- **Added (convert, U19):** `return f(...);` in a `void` function runs the call, then returns. Oracle runs in
  `kernel_body_return_void_call`.
