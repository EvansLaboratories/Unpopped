kind: docs
---
Union row Mojo 39 (`LayoutTensor` operations) is closed by recipe tests in `kernel_c_recipes_mojo.rs`: tile, distribute, vectorize, slice, `copy_from` and the async copy to shared memory, each with a mutant.

ROADMAP U124 and U125 record what is left of rank-changing `Reshape` and output views at the plan layer.
