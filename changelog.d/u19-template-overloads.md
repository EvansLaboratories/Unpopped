kind: a function template beside plain overloads
---
`unpopped-convert`: a call to a name with both a function template and plain overloads lifts: an exact plain overload first, else the template, whose type is also deduced from an array element (`tests/kernel_body_template_overloads.rs`).
