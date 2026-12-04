kind: Added
---
`unpopped-cpu-c` lowers pointer locals, `SetPtr` and `Place::Ptr` to native `T*` (ROADMAP U9c slice 4), checked against the interpreter. It carries no base id and does not bounds-check a dereference.
