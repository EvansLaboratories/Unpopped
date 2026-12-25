# Design note: float activations times packed weights (I5)

Status: design only, nothing here is built. It scopes the first testable step of the I5 intent gap
"block-dequant read-through `View`, mixed-dtype `Contraction`". `Access::Attention` is a separate gap with its own note.

## What exists at `origin/main`

- A packed weight is two operands: the element buffer (`I4`, `I8`) and a shared-scale sibling, never a field on the
  weight (`crates/unpopped-vocab/tests/scale_sibling_model.rs`). The key already tells the two shapes apart.
- `Contraction` already carries a weight dtype (`wdt`) in the structure key.
- `plan/contraction.rs::integer_policy_decline` admits a distinct weight dtype only for `I8`/`U8` operands with an `I32`
  accumulator and output. Float activations with a packed weight decline by name there.
- ir-union-design 3.13 lists "block-scaled and mixed-input (dequant role)" as a Contraction generalisation.

## The step

One accumulation policy: `F32` activation, `I8` or `I4` weight, `F32` scale sibling per block of `B` weights along K,
`F32` accumulator and output. The oracle meaning is exact and stated first:

    out[m, n] = sum over k of  a[m, k] * (w[k, n] as f32) * scale[k / B, n]

summed in K order in `F32`, one rounding per step, as the existing float policies do. The scale is applied per element
before the multiply-add, not once per block, so the oracle has one order and no reassociation to argue about.

## Shape of the change

1. `View` read-through: a read of the weight through a view that widens and scales on load. The view names the scale
   sibling operand and `B`; the buffer is never rewritten. An emitter that cannot fuse the dequant into its load refuses
   by name.
2. A new accumulation policy for the mixed form, declined everywhere except the oracle until an emitter lane takes it.
3. The decline in `integer_policy_decline` stays as is; the new policy has its own decline function, so the integer
   path does not change.

## Test and mutant for the first PR

- Oracle differential: the plan's `evaluate` against a hand-written scalar loop, over a weight with a negative range,
  a scale that varies by block, and a K that is not a multiple of `B` (declines by name).
- Mutant: index the scale by `k` instead of `k / B`; it must turn the differential red. Assert the anchor count is 1 and
  commit before mutating.

## Not proposed

- Any collective, any cross-thread reduction, any form beyond those already admitted.
- Scale placement other than a sibling operand, or a scale type other than `F32` in this step (`F8E8M0` microscaling
  is the next step and reuses the same read-through).
- Fusing activation quantisation.
- `Access::Attention`.
