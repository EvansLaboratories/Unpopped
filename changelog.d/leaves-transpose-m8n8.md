kind: `CollectiveKind::TransposeM8N8`, the warp matrix transpose `movmatrix` (CUDA 39)
---
- `CollectiveKind::TransposeM8N8` transposes an 8 by 8 matrix of 16-bit elements held across a 32-lane warp, each lane's two elements packed in a `U32` (PTX `movmatrix.sync.aligned.m8n8.trans.b16`). The interpreter runs it; cpu_c declines it by name. The layouts follow the PTX ISA's two fragment figures.
