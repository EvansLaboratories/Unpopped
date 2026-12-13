kind: fix: unary `+` promotes a narrow integer in the source walker
---
`unpopped-convert`: `+a` of a `char`-sized or `short`-sized integer is an `int`, as in C, so `auto b = +a;` no longer keeps the
narrow type. Test: `kernel_body_auto_locals.rs`.
