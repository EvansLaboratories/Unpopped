kind: test: conformance round 8 (the last two open mutants of the tcgen05.cp unicast walk, #836)
---
Tests only; no source change. The unicast tcgen05.cp walk now has 12 mutants run, 10 killed and 2 equivalent (the bound filter, whose out-of-bounds store traps one step later with the same error). The last two gaps are pinned: a tensor allocation of other than 32 columns moves each lane to its own columns (the lane stride is the allocation width), and a copy before the tensor allocation or after its release is a tensor-memory misuse and nothing else.
