kind: `unpopped-autodiff` reverse mode covers `If` (Slang union row 49)
---
`reverse` differentiates a branch along the arm that ran, nested branches included: the condition's value is kept for the reverse sweep, and a local declared inside an arm is declared at the top of the produced function so that sweep can read it. Loops and early exits are still refused (`tests/reverse_matches_forward.rs`).
