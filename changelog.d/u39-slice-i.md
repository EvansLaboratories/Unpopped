kind: Changed
---
Smaller C-family walker functions (U39 slice I): `stmt` hands its loop and `return` arms to `loop_statement` and `return_statement`; `struct_declaration` hands each declarator to `struct_declarator`; `params_of_decl` hands each parameter to `template_param`; `call_edits` reads a call's written arguments through `written_arguments`. A pure move; the lifted IR is unchanged.
