kind: comments inside `template<...>` lists are read as comments (U19)
---
`unpopped-convert`: a comment inside a template parameter list or a template argument list is no longer read as a list entry.
A kernel whose `template <...>` had a comment per line declined as `the template parameter form `comment``, and a comment in
the arguments of a helper call, an explicit specialisation or a class template declined the use too. Four oracle tests in
`tests/kernel_body_templates.rs`, one per shape; each failed before the change.
