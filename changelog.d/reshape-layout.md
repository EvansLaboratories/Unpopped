kind: `view_layout::reshape_to_layout`, address math for a rank-changing reshape (union row CuTe 14)
---
`reshape_to_layout(producer_shape, producer_strides, iter_shape)` gives the layout of a reshape of any rank change over a
producer that need not be contiguous, or declines when no layout says it. `view_to_layout` is unchanged: a
`View::Reshape` carries no producer shape and a rank change there is still refused. Checked by reading every accepted
reshape of 24 elements, over five padded, transposed and broadcast producers, against the row-major producer offsets.
