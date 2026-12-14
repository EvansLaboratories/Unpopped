kind: fault named: scalar stores through an incrementing pointer expression
---
- **Fixed in 0.131.9, affects `unpopped-convert` 0.57.0 through 0.131.8:** a scalar store through a pointer expression that writes its index, `*(p + i++)`, `*&p[i++]` or `(p + i++)[k]`, with `=` or `+=`, ran the increment more than once, so the value was stored at the wrong element and the index ended too high. Loads and atomics were not affected. Re-lift any kernel that used these forms (U19).
