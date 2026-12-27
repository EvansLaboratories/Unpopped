kind: refactor: smaller expression-DAG interning (U39 slice BG)
---
The expression-DAG interning match builds each node from its interned children in one expression, in the same left-to-right order. The DAGs it produces are unchanged.
