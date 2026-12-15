kind: test
---
The serial C emitter's refusals of the newer statements (weak compare-exchange, pointer comparison, hardware counters, `mbarrier.arrive_drop`, the bulk-store group, every tensor-memory form, a shared pointer array) are now tested on the checker-admitted fixture of each statement, so the refusal is the emitter's own. Pointer comparison and the weak compare-exchange are refused for their `Bool` result local, before the statement itself is reached.
