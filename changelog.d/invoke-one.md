kind: feature
---
`unpopped::kernel_invoke`: `invoke_one(body)` lowers a source `invoke_one` on a subgroup to `if (LaneId == 0) { body }`, and
`check_invoke_one(kernel, &call)` declines it unless every lane of the subgroup reaches the call. No new statement.
