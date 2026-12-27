kind: refactor: smaller optimizer rewrite rules (U39 slice BK)
---
The optimizer rewrite pass takes one small function per node kind (add, sub, mul, div, neg, abs and relu). The rewrites and their order are unchanged.
