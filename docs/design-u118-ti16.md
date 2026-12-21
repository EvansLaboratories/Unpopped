# tcgen05.mma .kind::ti16: what is known and what is not

Status: design note only; no IR change. ROADMAP: U118. Source: the PTX ISA 9.4 page (sections 9.7.18.2.1 Table 48 and 9.7.18.4.2 Table 51).

**Known (the page states it):**

- The element type of A and B for `.kind::ti16` is `.s1z4m11`, "a 16-bit signed integer with the range [-2^11 + 1, 2^11 - 1]": every value from -2047 to +2047.
- The accumulator type is `.s32`.
- Dense shapes: M = 64 with N a multiple of 8, and M = 128 with N a multiple of 16; K = 16. Sparse K = 32. A two-CTA group allows M of 128 or 256 with N a multiple of 32.
- Transpose and negate of A and B are supported.
- Introduced in PTX ISA 9.4, on the family-specific target `sm_107f`.

**Not stated by the page:**

- The bit layout of the element (which bits carry sign and magnitude, and any reserved bits) and how two elements pack into a register. Nothing here depends on a guess about it.
- Where the CPU interpreter would store a value: its storage width and codec wait for a source that states the layout.

**What can be written now:** the value range and the `s32` accumulator are enough to state the element's meaning as a set of integers, and to state that a product sum of such values fits an `s32` exactly (2047 * 2047 * K stays far below 2^31 for the K above). A new `ElementKind` and everything that stores or packs it wait for the layout source and for the token that names the element.
