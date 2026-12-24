kind: Fixed: the cpu-c exactness probe harness no longer fails with "Text file busy"
---
The test helper `compiler_version` compiled and ran the same `version.exe` from two parallel tests, which raced into ETXTBSY on Linux (seen on the msrv job of #946). It now runs once per process behind a `OnceLock`. Test-only change; no library behaviour moves.
