kind: fix: the barrier-uniformity rule follows pointer locals, and the integers and comparisons made of them
---
A pointer local is as thread-dependent as the expression that set it, and the integer `PtrToInt` makes of it and the predicate `PtrCompare` makes of two are as thread-dependent as the pointers; a barrier under control that tests one is refused like any other.
