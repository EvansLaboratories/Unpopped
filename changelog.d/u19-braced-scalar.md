kind: braced scalar values such as `uint8_t{1}` (`unpopped-convert`)
---
The C-family walker lifts a braced scalar (`uint8_t{1}`, `float{x}`, `T{}`) as the conversion of its element, or zero when the
braces are empty; it declined before. A struct or vector type, or more than one element, still declines. Verified on the oracle.
