kind: **fix**: a counted loop re-reads the memory its bound or step names on each iteration
---
- **Changed (convert):** a counted `for` whose bound or step reads memory lifts as a `while` that reads it again on each
  iteration. Oracle runs in `kernel_body_loop_bound_memory`.
