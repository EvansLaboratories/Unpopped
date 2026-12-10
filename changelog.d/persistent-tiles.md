kind: test: a whole-tile persistent loop with a caller-stated block count
---
- A kernel in which a caller-stated number of resident blocks loop over whole tiles, run for 1, 3, 7 and 10 blocks against a hand reference, with a wrong-stride mutant. Union row CUDA 13, the persistent part. Test only.
