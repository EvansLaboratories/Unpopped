# unpopped-autodiff

Forward- and reverse-mode automatic differentiation for [Unpopped](https://github.com/EvansLaboratories/Unpopped) kernels.

`forward(&kernel, &wrt)` returns a kernel that computes what the original computes and, beside it, the directional
derivative with respect to the parameters listed in `wrt`. The result has one extra parameter for each entry of `wrt`,
appended in that order: a tangent buffer (same element type, role and rank) or a tangent scalar. The caller fills the
input tangents (the direction) and reads the output tangents.

## What forward mode covers

- Kernels whose compute type is `F32` or `F64`. Locals, buffers and allocations may be `F16`, `Bf16`, `F32` or `F64`,
  mixed in one kernel; a tangent has the type of its value. A callee must have the caller's compute type.
- Each `Private`, `Shared` or `Global` floating-point allocation gets a tangent allocation; a `Constant` one has
  derivative zero, as does an initial value that is never overwritten.
- The collectives whose result is linear in the contributed values: the `Sum` reduction, the `Sum` scan (inclusive or exclusive), `Broadcast` and `Shuffle`. The tangent is the same collective over the tangents, and the lane operand of a broadcast or a shuffle is not differentiated (`tests/forward_collectives.rs`). The `Max` and `Min` reductions follow the oracle's tie rule (the first lane holding the extreme wins): an exclusive scan of the same fold finds the lanes strictly worse before each lane, the winner's tangent is kept and every other lane contributes zero to a `Sum` reduction (`tests/forward_collectives.rs`; a NaN lane makes the result NaN and its tangent zero). The `Product` reduction is the sum over lanes of each tangent times the product of the other lanes, written without a division by zero (a lane so small that `dx / x` overflows, or an infinite lane, can give an infinite or NaN tangent where the exact one is finite). The `Max` and `Min` scans, inclusive and exclusive, take the tangent of the last lane that improved on those before it, by the same tie rule, and zero where there is none or the extreme is NaN. The `Product` scans follow the product reduction's rule. A `Sort` over a `Block` gives each lane the tangent of the value it receives, ties in lane order (`tests/forward_sort.rs`). `ReduceWith` and `ScanWith` over a `Block`, through `forward_module`, fold the tangent in lane order with the combine function's derivative (`tests/forward_combine.rs`). A collective with an integer result (a vote, a match, an integer fold) has no tangent and is kept as it is. A sort or a combining collective over another scope, and every other collective, is refused by name.
- `Let`, `Assign`, `Load`, `Store`, the masked load and store, `If`, `For`, `While`, and statements that carry no
  value (barriers, fences, `Break`, `Continue`, `Return`, traps, prints, hints). Aggregates are resolved first.
- Arithmetic, `Fma`, `Select`, `Max`, `Min`, `Pow`, conversions from integers and between those four float types (not
  saturating ones), and the smooth unary functions.
  Piecewise-constant functions have derivative zero.

## Calls

`forward_module(&module, entry, &wrt)` does the same for a kernel that calls other functions of its module (`Call`
and `CallTuple`). Function 0 of the result is the derivative of the entry. Each call becomes a call of a derivative of
the callee, which computes the values and their tangents together: it takes the original arguments, then the tangent
arguments, and returns the original values, then the tangent of each floating-point one. An allocation passed to a
call is passed with its tangent. Recursive functions are refused.

Anything else is refused by name with `AutodiffError`; no derivative is silently dropped. Every read-write
floating-point buffer must be listed in `wrt`, because a value stored there and read back would lose its tangent.

## Reverse mode

`reverse(&kernel, &wrt)` returns a kernel that runs the original and then computes the gradient with respect to the
parameters in `wrt`. Parameter `kernel.params.len() + i` of the result belongs to `wrt[i]`:

- for a buffer, a read-write adjoint buffer of the same type and rank. For an output the caller puts the seed there, and
  the kernel leaves zero in each element it stores. For an input the gradient is added to what is there.
- for a float scalar, a write-only one-element buffer that receives the gradient.

It covers a kernel whose threads run `Let`, `Assign`, `Load`, `Store`, `If` and `For` on float and integer
buffers and `Private`, `Shared` and `Global` allocations (and reads `Constant` ones), with the same types and expressions as forward mode. The gradient is the one of the arms that ran. A `For`
needs integer constants as its bounds, and the loops of one nest may make at most 65536 passes together. A float
`Private` allocation must have a fixed size and no layout; it gets an adjoint allocation that starts as zeros. A float
`Shared` or `Global` allocation gets an adjoint allocation in the same memory, which doubles what the kernel uses of
it; the forward sweep zeroes an element of the adjoint wherever it stores to the original. A top-level `Barrier` is admitted in a launch of one block of one dimension when every store to a float `Shared` or `Global` allocation is at `threadIdx.x` (or that times a nonzero constant plus a constant) and no phase both stores and loads it, so an element may be overwritten after another thread read it (`src/phases.rs`, `docs/options-u54-reverse-barriers.md`, `tests/reverse_barriers.rs`); the sweep then crosses the same barriers backwards and adds to the allocation's adjoint with atomics, so the order of those additions is unspecified. Any other barrier is refused by name, with the allocation that breaks the shape. A top-level sum reduction, inclusive sum scan or exclusive sum scan is admitted in a kernel with no float `Shared` or `Global` allocation (`tests/reverse_collectives.rs`): the adjoint of a reduction is the reduction of the adjoints, and of a scan the total minus the shifted prefix of the adjoints, so a float gradient is within a tolerance of the unreordered one. A `Broadcast`, and a `Shuffle` over a `Block`, send each lane's adjoint back to the lane it was read from, for a `U32` lane operand that reads no local. Every other collective, a collective in control flow and a collective whose result is assigned twice are refused by name. Atomics,
atomics, read-write float buffers and a `Bool` local declared in a branch or a loop are refused, so in a kernel with no
data race one thread uses each element of a `Shared` or `Global` allocation, and its adjoint needs no atomic. `Trap`
stays where it is.

`Break`, `Continue` and `Return` are first rewritten as `u32` flags that the statements after them are tested against,
so the gradient is that of what ran. A loop that may `Break` or `Return` keeps counting through its range, a `For`
doing nothing on the passes left over.

`reverse` refuses a `While`: it cannot know how many passes to hold. `reverse_bounded(&kernel, &wrt, most_passes)`, and
`reverse_module_bounded` for a module, cover it. Each time a `While` is reached it may make `most_passes` passes; the
produced kernel traps before the next one. In the 65536-pass limit of a loop nest a `While` counts as `most_passes`.

In a launched kernel many threads may read one input element or the same scalar, so every gradient is added with a
relaxed atomic add. The order of the additions is unspecified, so the last bits of a sum may differ between runs. A
float scalar's gradient buffer is then read-write and its gradient is added to what is there. A gradient that is `F16`
or `Bf16` is refused.

`reverse_module(&module, entry, &wrt)` does the same for a kernel that calls other functions of its module. The result
is one function: each call is replaced by the body of its callee, so a call costs what its body costs. A callee must
have the caller's compute type. Each call gets its own copy of the callee's allocations: they may only be `Private`
ones of a fixed size. One with initial values has them stored into it at the start of every call. An allocation may be
passed to a call. A callee's `Return` returns from that call. Recursive functions, other callee allocations and more than 1024 calls
after inlining are refused.

A kernel with a loop gets `Private` allocations that hold what each pass keeps, one element for each pass. The oracle
runs a kernel with allocations only under `run_launch`, so it needs a one-thread launch there.

## Custom derivatives

A `CustomDerivative` supplies the derivative of one function of a module, in either mode or both.
`forward_module_with` and `reverse_module_with` then use it for every call of that function, and run the function's body
only for its values. Nothing checks that it is the derivative of that body.

```text
f        (a, b)             -> (u, v)
forward  (a, b, da, db)     -> (u, v, du, dv)
reverse  (a, b, u_bar, v_bar) -> (a_bar, b_bar)
```

The function may take scalar, struct and buffer parameters, a struct counting as its fields in order; the derivatives
take scalar and buffer parameters only. All three have the same compute type. Integer parameters and values are passed on
but have no tangent or adjoint. In reverse mode the function and its derivative are both inlined, so each may use only
`Let`, `Assign`, `Load`, `Store`, atomic updates, `If`, `For`, `While`, early exits and calls.

A buffer parameter stays a buffer of the same element type, role and rank:

```text
f        (x, y, k)                       y[i] = g(x[i], k)
forward  (x, y, k, dx, dy, dk)
reverse  (x, y, k, x_bar, y_bar) -> (k_bar)
```

Forward mode passes only differentiated floating-point buffers and allocations. Reverse mode passes only the entry's
`Read` and `Write` buffers, the floating-point ones listed in `wrt`, because the derivative runs after the whole kernel
and must still find the values the call saw. A reverse derivative treats its adjoint buffers as `reverse` does: it adds
to those of the inputs, atomically in a launched kernel, and takes and zeroes those of the elements the function stores.

## Preconditions

Each tangent buffer must be distinct storage from every other argument. At a point where a function is not
differentiable (the kink of `abs` or `relu`, a tie of `max`) the result is one of the one-sided derivatives or zero.
