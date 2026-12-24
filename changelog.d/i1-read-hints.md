kind: `read_hints`, idiom recognizers for unroll counts and vector widths (I1)
---
`unpopped_convert::read_hints(src, &target)` reads the tuning a kernel states, `#pragma unroll N` (N above 1) and C-family vector types (`float4`, `int2`, `uchar3`), and returns each as a `Hint` (`HintKind::Unroll`, `HintKind::VecWidth`) with its byte span. Additive: no existing item changes. Four unit tests, including lookalike names (`float5`, `myfloat4`) that must give nothing.
