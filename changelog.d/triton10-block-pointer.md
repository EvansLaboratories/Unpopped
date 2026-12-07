kind: a block pointer and `advance` run as a C-recipe (Triton union row 10)
---
Test only: `kernel_c_recipes_triton.rs::triton_10_block_pointer_advance` runs a `tl.make_block_ptr` view with `tl.advance` as
`Place` index arithmetic and a loop-carried offset, with a hand-written reference and two mutants. No IR change.
