kind: C-family lifter reads leading-zero literals as octal
---
A leading-zero integer literal (`010`) was lifted as decimal, in kernel code, in `#define` bodies and in `#if`
conditions. It is now octal, as C reads it. The expression-only lifter declines it. A parenthesised `#define` body
with a `u` or `L` suffixed literal now declines where it is used in code: C computes it in the suffix's type, and
the lifted value did not (`(4294967295u + 1u)` was 4294967296).
