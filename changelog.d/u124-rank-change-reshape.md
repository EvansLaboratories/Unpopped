kind: feat
---
The plan gate admits a `View::Reshape` that changes rank when its producer is dense (a `Contig` operand with no broadcast and no reversed axis), on `Elementwise` and `Contraction`; `view_to_layout` answers it for dense producer strides. Every other producer is still refused by name. (ROADMAP U124)
