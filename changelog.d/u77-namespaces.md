kind: names are looked up by namespace, or decline
---
`unpopped-convert`: a file-scope constant is looked up from the namespace that uses it, and `ns::N` and `::N` read it. A kernel that reaches a function, struct, enum, alias or template that two namespaces declare now declines, where it could take the other namespace's declaration.
