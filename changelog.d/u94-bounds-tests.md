kind: test
---
A mutation pass over the U94 bulk-copy checker and the bulk-store oracle found rules no test depended on: a cluster copy's size (a whole number of 16 bytes, not empty), its matching element types, and the end of a bulk store's destination run. Each now has a test that fails when the rule is removed or shifted by one.

The same pass over the memory operands of `ExternCall` (U105) found that a read operand's buffer role was not held by any test; it is now, and so is a read wait followed by a full wait on a bulk store.
