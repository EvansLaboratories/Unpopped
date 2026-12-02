kind: a 3-D convolution conformance kernel (CUTLASS row 46)
---
`crates/unpopped/tests/kernel_conv_3d.rs`: an NDHWC 3-D convolution with a different stride, dilation and asymmetric padding on
each spatial axis, checker-valid, run on the oracle and compared with a host scatter reference; three axis mutants fail by value.
The CUTLASS survey notes which of its theme 1 rows already have kernel-layer tests.
