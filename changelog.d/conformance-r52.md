kind: test
---
Conformance round 52: a mutation pass over the template-argument constant fold in `template_value.rs` (U77). New `kernel_body_template_value_edges.rs` pins `||`, `&&`, `<=` and `>=` as C reads them, `false` as zero, negative octal and hex literals, and a namespaced unsigned parameter read through its cast.
