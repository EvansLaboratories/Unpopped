kind: tiled GEMM tests
---
The complex GEMM and the three-device GEMM kernels also run with one block per output tile, with a tile edge that does not
divide the output. A block that reads the first tile's operands gives a wrong product. Tests only.
