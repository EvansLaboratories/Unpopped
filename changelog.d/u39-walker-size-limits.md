kind: refactor: the C-family walker methods split under 50 lines, no behaviour change
---
The C-family lift walker (`unpopped-convert`) had 17 methods over 50 lines and one over 8 parameters. Each is split into smaller helpers, one commit per method, with no change to what any source lifts to. Verified by a dump of the lift result over the 685-kernel corpus that is byte-equal before and after, a mutant pass over the split dispatch and early-return paths, the workspace suite, clippy and fmt (ROADMAP U39).
