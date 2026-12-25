kind: Changed
---
`unpopped-convert`: a pointer-to-struct local declared inside a loop body now lifts (it is fixed at its declaration each iteration); one re-pointed after its declaration still declines.
