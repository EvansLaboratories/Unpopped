kind: ROADMAP states the epilogue design limits and the built part of the texture-read row
---
The U46 row records the limits that apply to its epilogue forms (a bias stays a stated op input, no planner pass merges one, no staging by reuse, no multiplier folded into a weight operand, no single instruction replacing a separate matmul and normalisation, the scale stays on the accumulator, a TopK or conv epilogue needs its own review). The U21 row now says `Stmt::Sample` is built and what is not: the converter lift and the image query.
