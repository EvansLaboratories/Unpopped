# Design note: packed values wider than 128 bits

Status: steps 1 and 2 are built. Union rows: Mojo 52 (`SIMD` of any width).

## What is built

1. The interpreter keeps a wide packed local as a vector of per-lane words, beside the locals. `Val` stays `Copy`,
   and a packed value of at most 128 bits keeps today's one-word path (`BitcastPacked`, `Bitcast`).
   Vector loads and stores move lane by lane, with the same alignment rule and the same per-lane race records.
2. Then lift the 128-bit limit on 8 and 16 lanes, so `float32x16` is a packed value. This only removes a refusal.
3. An emitter whose language has no type of that shape refuses it by name, or writes the lanes separately as
   `cpu-c` does.

Step 1 changes no public type. Step 2 is additive for a producer of IR, but an emitter that assumed 8 or 16 lanes
fit one register must add its own width check, so it is announced as breaking.

## Not proposed

- Lane counts other than 2, 3, 4, 8 and 16 (a `SIMD` width of 32 or 64 is a separate change to `Pack` and `Extract`).
- A wide `Bitcast` or `BitcastPacked`.
- Auto-vectorisation, or widening several scalar accesses into one.
