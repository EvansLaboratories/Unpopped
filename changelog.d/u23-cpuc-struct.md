kind: **BREAKING**: `unpopped-cpu-c` lowers a struct parameter, flattened to one C argument per field (U23)
---
- `unpopped-cpu-c` lowers `ParamKind::Struct` and `CallArg::Struct` instead of refusing them. The C signature takes one scalar
  argument per field, in declaration order, in the struct's position (`p<param>_<field>`); `KernelInterface` still lists the
  struct parameter and sets no `params_block`. Grid sources, dynamic extents and `dyn_layout` dimensions read the field.
  A caller that relied on the typed decline now gets code. Checked against the interpreter, with a value-failing mutant
  (ROADMAP U23). No thread-set, memory-kind or copy-count annotation.
