kind: `auto` of a vector value (`unpopped-convert`)
---
The C-family walker lifts `auto v = e;` as a vector local when `e` is a vector local, `make_<type>(...)` or a read of a vector
in memory (`auto c = c_ptr[i];`); member access on it declined before. Verified on the oracle.
