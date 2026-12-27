kind: feat: forward mode through the linear collectives (U54)
---
Forward-mode autodiff now differentiates a sum scan (inclusive or exclusive), a broadcast and a shuffle as well as the sum reduction: the tangent is the same collective over the tangents. Every other collective still refuses, and the message now names its kind.
