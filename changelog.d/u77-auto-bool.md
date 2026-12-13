kind: fix: `auto` deduces `bool` in the source walker
---
`unpopped-convert`: `auto x = e;` whose initialiser has the C type `bool` (a literal, comparison, `&&`, `||`, `!`, a cast to
`bool`, or a read of a `bool` name, element, field or call result) is now a `bool`, so later stores into it are `!= 0`; so is
a scalar `bool` parameter. Template-deduced arguments, `auto` return types, `decltype` and references still decline. Tests:
`kernel_body_bool_conversions.rs`, `kernel_body_struct_layouts.rs`.
