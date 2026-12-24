kind: `Backend::strided_scan`, a sliced input of an innermost-axis `Scan`
---
`Backend::strided_scan` (default `false`) lets a backend say it reads a sliced streamed input of an innermost-axis `Scan` as
`row * ld + j`: a rank-2 view whose last axis has stride 1 and whose row stride is not the row length (ROADMAP E20). The plan gate
admits that layout only for such a backend, and the oracle reads it that way. `IntegerOpsGate` gains `declares_strided_scan`,
also defaulting to `false`. The opt-in is separate from `strided_row_reduce`. No emitter in this repository changes.
