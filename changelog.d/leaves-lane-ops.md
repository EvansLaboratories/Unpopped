kind: added
---
Every operator is lane-wise on packed values: `Div`, every `Unary` and every `Binary` join `Add`, `Sub`, `Mul`, `Fma`, `Min`, `Max`, `Select` and `Cast`; `Qualified` is still refused. The interpreter and cpu-c run them lane by lane. (Mojo 52)
