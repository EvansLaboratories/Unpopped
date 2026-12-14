kind: gate script fix
---
- `tools/gate.sh`: the format check runs `rustfmt` in batches of relative paths, so a long worktree path no longer fails it (Windows command-line limit).
