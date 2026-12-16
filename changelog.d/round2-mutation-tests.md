kind: test
---
A mutation pass over the checker and interpreter rules added since the first audit (pointer comparison, `.spcompress`, `mbarrier.arrive_drop`, the bulk prefetch) found rules no test depended on. Each now has a test whose failure names the rule: the spcompress refusals are matched by their own message instead of "any error", a dropped arrival is shown to publish what its thread wrote and to complete a phase, and the prefetch's source space and size are pinned.
