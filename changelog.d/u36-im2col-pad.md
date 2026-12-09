kind: **BREAKING**: `Access::Im2Col` and `Schedule::Im2Col` pad each side of an axis separately
---
The `pad` field of both is now `pad_lo` and `pad_hi`, matching `Access::Window` and KISS `padding_lo`/`padding_hi`
(ROADMAP U36). `OpDef::im2col_2d` keeps its signature and pads both sides alike; `OpDef::im2col_2d_padded` is new and
takes the two sides. The oracle and the shape oracle use `pad_lo + pad_hi` in the output extents and `pad_lo` for the
tap position. An emitter that matches either variant must rename the field and use both in its extent arithmetic.
