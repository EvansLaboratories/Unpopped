kind: fix: field 8 of a token takes only `x` and two lowercase hex digits, and a further K axis of extent 0 declines as ContractionAxisInvalid
---
The reader accepted `x3`, `x003`, `x+3`, `xA` and `x0A` for a reduced-axis set and re-spelled them on output, so one set had several accepted spellings and a token did not round-trip byte for byte. It now declines each as unrecognized (KISS-CLASSIFY-6.7-0005). A further K axis of extent 0 declined as out of scope; it now declines with the clause's named decline (KISS-CLASSIFY-6.6-0023a).
