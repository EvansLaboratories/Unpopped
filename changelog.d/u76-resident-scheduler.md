kind: `run_launch_scheduled`, a seeded resident-block scheduler for the launch oracle (U76)
---
`oracle::kernel_launch::run_launch_scheduled` keeps every block resident and may switch blocks after each atomic or fence, so a block can wait for a later block's write. A wait with no producer ends at `StepLimit` (no `NoProgress` trap yet). `run_launch` is unchanged. Tests in `kernel_atomic_order`.
