kind: test: a float or double buffer read and written through a `cuFloatComplex*` or `cuDoubleComplex*` pins its values
---
The four census instantiations that once declined at a `reinterpret_cast` to `cuFloatComplex*` lift; three oracle tests pin that element `i` of such a pointer is the lane pair `(2i, 2i+1)`, for a `reinterpret_cast`, a C cast and a const read.
