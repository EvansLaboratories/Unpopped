kind: a fallback cluster shape and a dependent-launch opt-in on `LaunchShape`
---
`LaunchShape::fallback_cluster` and `LaunchShape::dependent_launch` (union row CuTe 62), with the builders
`with_fallback_cluster` and `with_dependent_launch`. The checker holds a fallback shape to the cluster it stands in for
and to the grid. NVIDIA launch settings: the interpreter runs the preferred cluster and does not read the opt-in, and
`unpopped-cpu-c` declines both by name.
