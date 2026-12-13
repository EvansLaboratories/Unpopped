kind: `defined` and `#ifdef` see every macro
---
`unpopped-convert`: `defined(M)`, `#ifdef M` and `#ifndef M` now count a macro whatever its body (function-like, or not an integer), as C does. An `#if` that needs the value of such a macro declines.
