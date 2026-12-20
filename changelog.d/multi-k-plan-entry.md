kind: `try_build_plan_multi_k`, a plan entry for a contraction with several K axes
---
`plan::try_build_plan_multi_k` plans a contraction whose contracted extent is declared as several `ContractedK` axes (the same count on both operands, at most one `Batch` axis). The oracle sums over the product of the K extents in ascending order, first axis slowest. `try_build_plan` is unchanged: it still refuses a second `ContractedK` by name, so a backend that indexes K as one axis never sees one. A backend calls the new entry only after it lowers or declines the extra K axes itself.
