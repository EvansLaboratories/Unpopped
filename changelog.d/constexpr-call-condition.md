kind: feat
---
`if constexpr` whose condition calls a `constexpr` function of the source's own constants now lifts only the taken arm (U90, CuTe 64). A call with a run-time argument, or a context that supplies values, keeps both arms.
