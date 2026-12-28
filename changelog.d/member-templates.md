kind: member function templates in the converter
---
`unpopped-convert` inlines member function templates (`v.cast_load<float>(p)`, `v.template f<3>(x)`, `v.f<3>(x)`, and deduced
`v.f(p)`), with every template parameter bound for the call. A call that does not bind them all, and a member with an explicit
specialisation, decline. Member and operator lookup follows C++ more closely, and declines by name where it cannot choose.
Verified by `tests/kernel_body_member_templates.rs`.
