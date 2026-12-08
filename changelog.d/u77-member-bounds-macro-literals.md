kind: converter: loop bounds that read a member, and macro integer limits
---
A counted `for` whose bound or step reads a struct or vector member that the loop assigns now declines (ROADMAP U77);
before, the member was read once and the lifted kernel ran more iterations than the C. A macro body whose value leaves the
64-bit range, or that holds an octal literal past `int`'s range (`unsigned int` in C), now declines.
