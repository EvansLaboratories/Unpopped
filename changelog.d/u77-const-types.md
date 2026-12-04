kind: **fix**: constant arithmetic and constant loops follow C's types; a `__shared__` pointer declaration declines
---
- **Changed (convert, U77):** constant arithmetic wraps at its type's width; constant loops evaluate their condition and update in
  C's types; a counted loop compares as signed only when its start is known to be non-negative. Oracle runs in
  `kernel_body_constant_types`.
- **Changed (convert):** a `__shared__` pointer declaration declines by name (`kernel_body_shared_pointer`).
