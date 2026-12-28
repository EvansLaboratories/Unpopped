// SPDX-License-Identifier: MIT OR Apache-2.0
//! The public entry point [`evaluate`] and the per-access evaluators (elementwise, reduction, contraction, row reduce, scan, window, im2col), with the layout math they share.
//!
//! A section of the oracle (ROADMAP U30): `oracle.rs` glob-imports it, so every path it had is unchanged.

use super::*;

// ===========================================================================
// Layout / coordinate math.
// ===========================================================================

/// How input operand `k` is addressed: at the iteration coordinate through the
/// operand's own strides, through a permutation of them, or through the view's
/// own explicit strides ([`View::Layout`]).
#[derive(Clone, Copy)]
pub(super) enum ViewRead<'a> {
    Direct,
    Perm(&'a [u8]),
    Strides(&'a [i64]),
    /// Per axis, `(extent, stride)` modes, fastest first (`View::Nested`).
    Nested(&'a [Vec<(i64, i64)>]),
}

/// The read mode of input operand `k`. Mirrors the emitter's `input_perm` from
/// `plan.views` (an upstream layout fact), independently.
pub(super) fn input_read<'a>(plan: &'a KernelPlan<'_>, k: usize) -> ViewRead<'a> {
    match plan.views.get(k) {
        Some(View::Permute { perm }) => ViewRead::Perm(perm.as_slice()),
        Some(View::Layout { stride, .. }) => ViewRead::Strides(stride.as_slice()),
        Some(View::Nested { axes }) => ViewRead::Nested(axes.as_slice()),
        _ => ViewRead::Direct,
    }
}

/// Unravel a linear index over `extents`, LAST-AXIS-FASTEST.
pub(super) fn unravel(mut lin: i64, extents: &[i64]) -> Vec<i64> {
    let mut c = vec![0i64; extents.len()];
    for d in (0..extents.len()).rev() {
        c[d] = lin % extents[d];
        lin /= extents[d];
    }
    c
}

/// Product of a slice of extents.
pub(super) fn prod(s: &[i64]) -> i64 {
    s.iter().product()
}

/// Read input operand `i` at coordinate vector `coords`, honoring signed strides
/// (broadcast = stride 0; flipped = negative stride), a `Permute` view, and the
/// buffer's runtime base offset. The independent analog of the emitter's
/// `offset_expr`: `off = base + Σ_d coords[d] * strides[perm[d]]`.
pub(super) fn read_strided(
    inputs: &[TypedBuffer],
    operands: &[OperandDesc],
    i: usize,
    coords: &[i64],
    read: ViewRead<'_>,
) -> Val {
    let od = &operands[i];
    let tb = &inputs[i];
    let rank = od.rank as usize;
    let mut off = tb.base_offset;
    for (d, &c) in coords.iter().enumerate().take(rank) {
        off += match read {
            ViewRead::Direct => c * od.strides[d],
            ViewRead::Perm(p) => c * od.strides[p[d] as usize],
            ViewRead::Strides(s) => c * s[d],
            // each mode takes its digit of `c`, the first mode the fastest
            ViewRead::Nested(axes) => {
                let mut rest = c;
                axes[d]
                    .iter()
                    .map(|&(extent, stride)| {
                        let digit = rest % extent;
                        rest /= extent;
                        digit * stride
                    })
                    .sum()
            }
        };
    }
    assert!(
        off >= 0,
        "oracle: negative element offset {off} on operand {i}"
    );
    Val::Raw(read_elem(&tb.bytes, off as usize, od.dtype), od.dtype)
}

/// Read input operand `i` at FLAT element index `idx` (the RowReduce/Scan/Window
/// role-based load — `in_i[idx]`), honoring the base offset.
pub(super) fn read_flat(
    inputs: &[TypedBuffer],
    operands: &[OperandDesc],
    i: usize,
    idx: i64,
) -> Val {
    let od = &operands[i];
    let tb = &inputs[i];
    let off = tb.base_offset + idx;
    assert!(
        off >= 0,
        "oracle: negative flat offset {off} on operand {i}"
    );
    Val::Raw(read_elem(&tb.bytes, off as usize, od.dtype), od.dtype)
}

/// The role-based flat index for RowReduce/Scan/Window operand `i` at `(row, j)`,
/// classified by the SAME split as [`rr_role`]: RowStreamed `base+j`,
/// ColBroadcast `j`, RowScalar `row`.
pub(super) fn role_index(
    plan: &KernelPlan<'_>,
    i: usize,
    last: u8,
    base: i64,
    j: i64,
    row: i64,
) -> i64 {
    match rr_role(plan.key.operands[i], last) {
        RrRole::RowStreamed => base + j,
        RrRole::ColBroadcast => j,
        RrRole::RowScalar => row,
    }
}

/// The flat offset of row `row` in input `i`: `base` (`row * k`) for a dense input, `row * ld` for a **sliced** row-streamed one
/// (rank 2, `InnerContig`: the descriptor's row stride; ROADMAP E20). The gate admits the sliced form only for a backend that opts in.
pub(super) fn input_base(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    i: usize,
    (base, row): (i64, i64),
) -> i64 {
    let o = plan.key.operands[i];
    let last = plan.key.rank.saturating_sub(1);
    if o.contig == unpopped_vocab::Contiguity::InnerContig
        && plan.key.rank == 2
        && rr_role(o, last) == RrRole::RowStreamed
    {
        row * operands[i].strides[0]
    } else {
        base
    }
}

/// Allocate a dense (row-major) zeroed output buffer for output operand `j`.
pub(super) fn alloc_output(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    n_inputs: usize,
    j: usize,
) -> TypedBuffer {
    let od = &operands[n_inputs + j];
    let rank = od.rank as usize;
    let shape: Vec<i64> = od.shape[..rank].to_vec();
    let strides: Vec<i64> = od.strides[..rank].to_vec();
    let odt = plan.out_dtype_of(j);
    let (strides, size) = match plan.out_view {
        View::Layout { stride, .. } => (stride.clone(), footprint(&shape, stride)),
        _ => (strides, prod(&shape).max(0)),
    };
    TypedBuffer::new(
        odt,
        shape,
        strides,
        vec![0u8; packed_bytes(odt, size as usize)],
    )
}

/// The elements an output view reaches: one past the last one stored, or none over an empty domain.
fn footprint(shape: &[i64], stride: &[i64]) -> i64 {
    if shape.contains(&0) {
        return 0;
    }
    1 + shape
        .iter()
        .zip(stride)
        .map(|(&e, &s)| (e - 1) * s)
        .sum::<i64>()
}

// ===========================================================================
// The public entry point.
// ===========================================================================

/// A [`View::Layout`] carries its own extents; they must be the iteration extents
/// (the output operand's shape, for the elementwise access it is admitted on). The
/// structure key abstracts extents away, so this is where a mismatch is caught.
pub(super) fn assert_layout_view_extents(plan: &KernelPlan<'_>, operands: &[OperandDesc]) {
    if let Some(shape) = plan.out_view.declared_extents() {
        let out = &operands[usize::from(plan.n_inputs)];
        assert_eq!(
            shape.as_slice(),
            &out.shape[..out.rank as usize],
            "oracle: output view extents differ from the iteration extents"
        );
    }
    for (k, v) in plan.views.iter().enumerate() {
        if let Some(shape) = v.declared_extents() {
            let out = &operands[plan.views.len()];
            assert_eq!(
                shape.as_slice(),
                &out.shape[..out.rank as usize],
                "oracle: input {k} view extents differ from the iteration extents"
            );
        }
    }
}

/// Interpret `plan` over `operands` (inputs THEN outputs, `len ==
/// key.n_operands`), `inputs` (the input storage images), and `params` (runtime
/// scalar `Param` values), returning the computed output storage images.
///
/// This is a SEPARATE code path from the CUDA emitter — the whole point of the
/// differential test. See the module docs for the v1 access-pattern scope and
/// the v2 deferrals (Contraction / RowSort / gather-scatter panic here).
///
/// # Panics
/// On a v2-deferred access pattern, an unsupported dtype, or a malformed plan.
#[must_use]
pub fn evaluate(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
    params: &[f64],
) -> Vec<TypedBuffer> {
    assert_layout_view_extents(plan, operands);
    match plan.access {
        Access::Elementwise => {
            let zeroed = (0..plan.n_outputs as usize)
                .map(|j| alloc_output(plan, operands, plan.n_inputs as usize, j))
                .collect();
            eval_elementwise(plan, operands, inputs, params, zeroed)
        }
        Access::Reduction { .. } => vec![eval_reduction(plan, operands, inputs, params)],
        Access::RowReduce { .. } => vec![eval_row_reduce(plan, operands, inputs, params)],
        Access::Scan { .. } => vec![eval_scan(plan, operands, inputs, params)],
        Access::Window { .. } => vec![eval_window(plan, operands, inputs, params)],
        Access::Im2Col { .. } => vec![eval_im2col(plan, operands, inputs)],
        Access::Contraction { .. } => vec![eval_contraction(plan, operands, inputs, params)],
        Access::RowSort { .. } => eval_row_sort(plan, operands, inputs),
    }
}

/// [`evaluate`] for an elementwise plan, writing into `outputs` as the caller filled them instead of
/// into zeroed buffers. A cell the plan does not store keeps its value: a gather's
/// [`OobPolicy::Skip`](crate::ir::OobPolicy::Skip) (where `ZeroFill` writes zero), and every cell a
/// scatter does not target. A scatter's add, max or min combines with the value already there.
///
/// # Panics
/// If `plan` is not [`Access::Elementwise`], if `outputs` does not hold one buffer per output with
/// that output's dtype, shape, strides, byte length and a zero `base_offset`, and wherever
/// [`evaluate`] panics.
#[must_use]
pub fn evaluate_onto(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
    params: &[f64],
    outputs: Vec<TypedBuffer>,
) -> Vec<TypedBuffer> {
    assert_layout_view_extents(plan, operands);
    assert!(
        matches!(plan.access, Access::Elementwise),
        "oracle: evaluate_onto takes an elementwise plan only"
    );
    let n_outputs = plan.n_outputs as usize;
    assert_eq!(
        outputs.len(),
        n_outputs,
        "oracle: evaluate_onto needs one buffer per output"
    );
    for (j, got) in outputs.iter().enumerate() {
        let want = alloc_output(plan, operands, plan.n_inputs as usize, j);
        assert!(
            got.dtype == want.dtype
                && got.shape == want.shape
                && got.strides == want.strides
                && got.base_offset == 0
                // through an output view the buffer is the tensor being sliced, so it may be longer than the slice reaches
                && (got.bytes.len() == want.bytes.len()
                    || (!plan.out_view.is_identity() && got.bytes.len() > want.bytes.len())),
            "oracle: evaluate_onto output {j} does not have the plan's dtype and layout"
        );
    }
    eval_elementwise(plan, operands, inputs, params, outputs)
}

// ===========================================================================
// H. RowSort (stable pair-sort, NaN-greatest).

/// Total order on the sort key with **NaN as the maximum**.
///
/// `Access::RowSort`'s doc pins it: *NaN orders GREATEST in both* — so
/// ascending puts NaN last and **descending puts NaN FIRST**. That is the arm a
/// reader expects to be wrong, so it is one comparator used twice rather than
/// two comparators that could drift apart.
///
/// `-0.0` and `0.0` compare Equal, matching the emitter's `<` on floats. The
/// sort is stable, so equal keys keep their original index order and the
/// signed-zero pair is not reordered.
pub(super) fn sort_key_cmp(a: f64, b: f64) -> core::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => core::cmp::Ordering::Equal,
        (true, false) => core::cmp::Ordering::Greater,
        (false, true) => core::cmp::Ordering::Less,
        (false, false) => a.partial_cmp(&b).expect("neither operand is NaN"),
    }
}

/// Where one output row of a row sort goes: the output buffer's base element `obase`, and whether it holds indices or values of
/// `out_dtype`.
struct SortSink {
    writes_indices: bool,
    out_dtype: ElementKind,
    obase: usize,
}

impl SortSink {
    /// Writes the first `perm.len()` sorted positions of the input row starting at `base` into `ob`.
    fn write(
        &self,
        ob: &mut TypedBuffer,
        (inputs, in_dtype): (&[TypedBuffer], ElementKind),
        (base, perm): (i64, &[usize]),
    ) {
        for (t, &src) in perm.iter().enumerate() {
            if self.writes_indices {
                store_val(
                    Val::Int(src as i128),
                    ElementKind::I32,
                    &mut ob.bytes,
                    self.obase + t,
                );
            } else {
                let at = (inputs[0].base_offset + base + src as i64) as usize;
                let bits = read_elem(&inputs[0].bytes, at, in_dtype);
                write_elem(&mut ob.bytes, self.obase + t, self.out_dtype, bits);
            }
        }
    }
}

/// Whether output `j` of a row sort of kind `out_kind` carries the source indices (not the sorted values).
fn is_index_output(out_kind: SortOut, j: usize) -> bool {
    matches!((out_kind, j), (SortOut::Indices, 0) | (SortOut::Both, 1))
}

/// The output buffers of a row sort: one, or two for `Both`.
fn sort_outputs(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    out_kind: SortOut,
) -> Vec<TypedBuffer> {
    let n_outputs = usize::from(matches!(out_kind, SortOut::Both)) + 1;
    (0..n_outputs)
        .map(|j| {
            let mut ob = alloc_output(plan, operands, 1, j);
            // `Both`'s index output is not carried by the plan's per-output
            // dtypes (`validate_row_sort`), so size and tag it here.
            if is_index_output(out_kind, j) {
                ob.dtype = ElementKind::I32;
                ob.bytes = vec![0u8; packed_bytes(ob.dtype, prod(&ob.shape).max(0) as usize)];
            }
            ob
        })
        .collect()
}

/// The positions of `keys` in sorted `order`. `sort_by` is stable, and reversing the comparator does not change which pairs
/// compare Equal, so ties keep ascending original index in BOTH orders, which is what the emitter's (key, index) pair-sort does.
fn sorted_permutation(keys: &[f64], order: SortOrder) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..keys.len()).collect();
    perm.sort_by(|&a, &b| {
        let c = sort_key_cmp(keys[a], keys[b]);
        match order {
            SortOrder::Asc => c,
            SortOrder::Desc => c.reverse(),
        }
    });
    perm
}

/// Per-row stable sort of the last axis.
///
/// The body is pinned to exactly `Input(0)` by `validate_row_sort`, so there is
/// no pre- or post-map to apply — this permutes, it does not compute. Values
/// move as **raw bits** rather than through `f64`, because a values-sort is a
/// permutation: a payload that round-tripped through `f64` would normalise a
/// signalling NaN and silently differ from what the kernel writes.
pub(super) fn eval_row_sort(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
) -> Vec<TypedBuffer> {
    let (order, out_kind) = match plan.access {
        Access::RowSort { order, out, .. } => (*order, *out),
        _ => unreachable!(),
    };
    let n_in = 1usize;
    let rank = plan.key.rank as usize;
    let in_od = &operands[0];
    let k_in = in_od.shape[rank - 1];
    let n_rows = if k_in > 0 {
        prod(&in_od.shape[..rank]).max(0) / k_in
    } else {
        0
    };

    let mut outs = sort_outputs(plan, operands, out_kind);

    for row in 0..n_rows {
        let base = row * k_in;
        let keys: Vec<f64> = (0..k_in)
            .map(|j| read_flat(inputs, operands, 0, base + j).f64())
            .collect();
        let perm = sorted_permutation(&keys, order);

        for (j, ob) in outs.iter_mut().enumerate() {
            // The output width may be SHORTER than the input for a TopK cap;
            // `validate_row_sort` allows exactly that and nothing else, so the
            // cap is read off the operand rather than from `SortLimit`.
            let k_out = operands[n_in + j].shape[rank - 1];
            let take = k_out.min(k_in).max(0) as usize;
            let obase = (row * k_out) as usize;
            let writes_indices = is_index_output(out_kind, j);
            let sink = SortSink {
                writes_indices,
                out_dtype: plan.out_dtype_of(j),
                obase,
            };
            sink.write(ob, (inputs, in_od.dtype), (base, &perm[..take]));
        }
    }
    outs
}

// ===========================================================================
// A. Elementwise (+ multi-output / hetero).
// ===========================================================================

/// What an elementwise evaluation reads and writes: the plan and its buffers.
///
/// A GATHER is `Access::Elementwise` with one data-dependent read address (the plan gate admits it nowhere else), so it belongs in
/// this walk rather than beside it; a SCATTER is the mirror, with one data-dependent WRITE address. Both are inert for every
/// ordinary elementwise op.
struct ElemRun<'a, 'p> {
    plan: &'a KernelPlan<'p>,
    operands: &'a [OperandDesc],
    inputs: &'a [TypedBuffer],
    params: &'a [f64],
}

impl ElemRun<'_, '_> {
    /// The integer in index operand `idx_op` at `coords`, `i64::MIN` when it does not fit.
    fn index_at(&self, idx_op: u8, coords: &[i64]) -> i64 {
        let raw = read_strided(
            self.inputs,
            self.operands,
            idx_op as usize,
            coords,
            input_read(self.plan, idx_op as usize),
        )
        .i128();
        i64::try_from(raw).unwrap_or(i64::MIN)
    }

    /// The source coordinates of the element at `coords` (the gathered axis replaced by its clamped index) and whether an
    /// out-of-range index zero-fills; `None` when the element is skipped.
    ///
    /// **Out-of-range is a STORE predicate, not a load behaviour**: the policy docs are explicit that no OOB load occurs, because
    /// the emitter clamps the load address in-bounds and guards the store. So the address is always clamped here, and the OOB
    /// decision changes what is written: `Skip` leaves the cell alone, `ZeroFill` writes zero, `Clamp` stores the clamped read as
    /// an ordinary value. Loading out of range and then discarding would agree on every output byte and disagree on whether the load
    /// happened, which is exactly the difference a sanitizer sees.
    fn gather_coords(&self, coords: &[i64]) -> Option<(Vec<i64>, bool)> {
        let mut gcoords = coords.to_vec();
        let Some((g, idx_op, axis, oob, _)) = crate::plan::gather_of(self.plan.read_index) else {
            return Some((gcoords, false));
        };
        let axis = axis as usize;
        let extent = self.operands[g].shape[axis];
        let raw = self.index_at(idx_op, coords);
        gcoords[axis] = raw.clamp(0, (extent - 1).max(0));
        let mut oob_zero = false;
        if raw < 0 || raw >= extent {
            match oob {
                crate::ir::OobPolicy::Skip => return None,
                crate::ir::OobPolicy::ZeroFill => oob_zero = true,
                crate::ir::OobPolicy::Clamp => {}
            }
        }
        Some((gcoords, oob_zero))
    }

    /// The body values of every output at `coords`, the gathered input read at `gcoords`; zero when `oob_zero`. The zero is in the
    /// output's own domain: `Val::Int(0)` for an integer output (an exact 0 rather than a float that has to round back),
    /// `Val::Float(0.0)` otherwise.
    fn values(&self, (coords, gcoords): (&[i64], &[i64]), oob_zero: bool) -> Vec<Val> {
        let plan = self.plan;
        let gather = crate::plan::gather_of(plan.read_index);
        let leaf = |i: u8| {
            let c = if gather.is_some_and(|(g, ..)| g == i as usize) {
                gcoords
            } else {
                coords
            };
            read_strided(
                self.inputs,
                self.operands,
                i as usize,
                c,
                input_read(plan, i as usize),
            )
        };
        let coord = |d: u8| Val::Float(coords[d as usize] as f64);
        let ev = Eval {
            dtype: plan.dtype,
            params: self.params,
            leaf: &leaf,
            reduced: &panic_reduced,
            coord: &coord,
        };
        let bodies = plan.output_bodies();
        (0..plan.n_outputs as usize)
            .map(|j| {
                if !oob_zero {
                    eval(bodies[j], &ev)
                } else if is_int(plan.out_dtype_of(j)) {
                    Val::Int(0)
                } else {
                    Val::Float(0.0)
                }
            })
            .collect()
    }

    /// Where the element at `coords` is written and how it combines with what is there; `None` when a scatter index is out
    /// of range and the element is dropped (the gate pins the policy to `Skip`: bespoke scatter, scatter_add, index_add and bincount
    /// all skip an out-of-range target). The store address is redirected along one axis, resolved after the bodies run, because an
    /// out-of-range target guards the store rather than the read.
    ///
    /// **Two semantics worth stating.** (1) Under `evaluate` the destination starts ZEROED (`alloc_output`): right for
    /// `AtomicAdd`, and a real assumption for `AtomicMax`/`Min`, where an all-negative source would max against the 0 already there;
    /// a caller that pre-initialises the destination differently uses `evaluate_onto`. (2) `Assign` with DUPLICATE indices is
    /// last-writer-wins with no defined order on device; this walks the iteration space in order, so it produces ONE valid outcome,
    /// not THE outcome: compare against it only on a unique-index corpus.
    fn scatter_target(
        &self,
        coords: &[i64],
    ) -> Option<(Vec<i64>, Option<crate::ir::WriteCombine>)> {
        let mut scoords = coords.to_vec();
        let Some((idx_op, axis, cmb, _oob, _)) = crate::plan::scatter_of(self.plan.write_index)
        else {
            return Some((scoords, None));
        };
        let axis = axis as usize;
        let extent = self.operands[self.plan.n_inputs as usize].shape[axis];
        let raw = self.index_at(idx_op, coords);
        if raw < 0 || raw >= extent {
            return None;
        }
        scoords[axis] = raw;
        Some((scoords, Some(cmb)))
    }

    /// Writes output `j`'s `val` at `dst`, combining it with the value there as `combine` says.
    fn store(
        &self,
        outs: &mut [TypedBuffer],
        (j, dst): (usize, &[i64]),
        combine: Option<crate::ir::WriteCombine>,
        val: Val,
    ) {
        let od = &self.operands[self.plan.n_inputs as usize + j];
        let rank = self.plan.key.rank as usize;
        let strides = match self.plan.out_view {
            View::Layout { stride, .. } => stride.as_slice(),
            _ => &od.strides[..rank],
        };
        let off: i64 = dst
            .iter()
            .enumerate()
            .take(rank)
            .map(|(d, &c)| c * strides[d])
            .sum();
        let odt = self.plan.out_dtype_of(j);
        let val = match combine {
            None | Some(crate::ir::WriteCombine::Assign) => val,
            Some(cmb) => {
                let prev = Val::Raw(read_elem(&outs[j].bytes, off as usize, odt), odt);
                combine_write(cmb, odt, prev, val)
            }
        };
        store_val(val, odt, &mut outs[j].bytes, off as usize);
    }
}

/// `prev` combined with `val` under the atomic write combine `cmb`, in the output's element type `odt`. A read-modify-write that is
/// serial here, and exact for these three: integer add is associative and commutative, and so are max and min (the gate admits
/// max/min for integers only, which also keeps `max(-0.0, +0.0)` from arising). Float `AtomicAdd` is order-dependent in general
/// and exact only on a corpus of integer-valued floats inside 2^24 (f32) / 2^53 (f64); see docs/deferred.md.
fn combine_write(cmb: crate::ir::WriteCombine, odt: ElementKind, prev: Val, val: Val) -> Val {
    match cmb {
        crate::ir::WriteCombine::AtomicAdd => {
            if is_int(odt) {
                Val::Int(prev.i128() + val.i128())
            } else {
                Val::Float(prev.f64() + val.f64())
            }
        }
        crate::ir::WriteCombine::AtomicMax => Val::Int(prev.i128().max(val.i128())),
        crate::ir::WriteCombine::AtomicMin => Val::Int(prev.i128().min(val.i128())),
        crate::ir::WriteCombine::Assign => unreachable!("handled above"),
    }
}

pub(super) fn eval_elementwise(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
    params: &[f64],
    mut outs: Vec<TypedBuffer>,
) -> Vec<TypedBuffer> {
    let n_in = plan.n_inputs as usize;
    let rank = plan.key.rank as usize;
    let run = ElemRun {
        plan,
        operands,
        inputs,
        params,
    };
    // ⚠️ THE ITERATION SPACE IS THE SOURCE'S FOR A SCATTER, not the output's. Every other elementwise op produces one output
    // element per iteration, so walking the output shape is the same walk. **A scatter does not**: its destination can be smaller
    // than its source (bincount is the extreme: thousands of elements into a handful of bins), and walking the output would visit
    // the bins and silently drop every source element past the first few. The value operand is the input that is not the index;
    // a scatter with ONE input (bincount) indexes itself, so that input is the source.
    let src_slot = crate::plan::scatter_of(plan.write_index).map(|(idx_op, ..)| {
        if n_in == 1 {
            0
        } else {
            usize::from(idx_op == 0)
        }
    });
    let ext: Vec<i64> = operands[src_slot.unwrap_or(n_in)].shape[..rank].to_vec();
    let n_out = prod(&ext).max(0);

    for lin in 0..n_out {
        let coords = unravel(lin, &ext);
        let Some((gcoords, oob_zero)) = run.gather_coords(&coords) else {
            continue;
        };
        let vals = run.values((&coords, &gcoords), oob_zero);
        let Some((dst, combine)) = run.scatter_target(&coords) else {
            continue;
        };
        for (j, val) in vals.into_iter().enumerate() {
            run.store(&mut outs, (j, &dst), combine, val);
        }
    }
    outs
}

// ===========================================================================
// B. Reduction (fold over the reduced axes; post epilogue).
// ===========================================================================

/// The reduced and kept axes of a reduction plan: an EMPTY mask means the legacy last-axis default.
fn reduction_axes(plan: &KernelPlan<'_>, rank: usize) -> (Vec<usize>, Vec<usize>) {
    let Access::Reduction { axes, .. } = plan.access else {
        unreachable!()
    };
    let reduced: Vec<usize> = if axes.is_empty() {
        vec![rank - 1]
    } else {
        (0..rank).filter(|&d| axes.is_set(d as u8)).collect()
    };
    let kept: Vec<usize> = (0..rank).filter(|&d| !reduced.contains(&d)).collect();
    (reduced, kept)
}

/// The scope rules of an integer reduction `rop` over `plan.dtype`.
fn check_int_reduction(plan: &KernelPlan<'_>, rop: ReduceOp) {
    // Integer reductions: `I32`/`I64` (the emitter's scope) and, from 0.40.13, the narrow `I8`/`U8`/
    // `I16`/`U16` (ROADMAP E19), which fold at the dtype's width like the elementwise `Add`/`Mul`: the
    // accumulator is exact `i128` and the store wraps it to the dtype, which for `Sum` and `Prod`
    // equals wrapping at every step, and `Max`/`Min` are exact. Integer Mean is out of scope (the
    // emitter asserts `!(int_acc && Mean)`); keep the oracle's out-of-scope-PANIC convention
    // (cf. eval_scan/eval_window/eval_row_reduce) rather than returning the un-divided sum for a
    // buildable integer Mean plan. Every integer dtype is now in scope for `Sum`/`Prod`/`Max`/`Min`.
    {
        assert!(
            matches!(
                plan.dtype,
                ElementKind::I32
                    | ElementKind::I64
                    | ElementKind::I8
                    | ElementKind::U8
                    | ElementKind::I16
                    | ElementKind::U16
                    | ElementKind::U32
                    | ElementKind::U64
            ),
            "oracle: integer reduction dtype {:?} out of scope (I8/U8/I16/U16/I32/U32/I64/U64 only)",
            plan.dtype
        );
        assert!(
            !matches!(rop, ReduceOp::Mean),
            "oracle: integer Mean reduction out of scope (emitter rejects int_acc && Mean)"
        );
    }
}

/// What a reduction reads: the plan and its buffers, the reduced and kept axes and their extents.
struct ReduceRun<'a, 'p> {
    plan: &'a KernelPlan<'p>,
    operands: &'a [OperandDesc],
    inputs: &'a [TypedBuffer],
    params: &'a [f64],
    rop: ReduceOp,
    reduced: Vec<usize>,
    kept: Vec<usize>,
    red_ext: Vec<i64>,
}

impl ReduceRun<'_, '_> {
    /// The reduction of the kept position `kc` (the finalized fold; `Mean` divides by the reduced-extent product, and an empty
    /// reduction is 0/0 = NaN).
    fn fold_cell(&self, kc: &[i64]) -> Val {
        let (plan, rop) = (self.plan, self.rop);
        let int_acc = is_int(plan.dtype);
        let n_red = prod(&self.red_ext).max(0);
        // Fold over the reduced-axis cartesian product.
        let one = matches!(rop, ReduceOp::Prod);
        let mut acc_f = if one { 1.0 } else { 0.0 };
        let mut acc_i: i128 = i128::from(one);
        let mut have = false;
        let mut best_idx = 0i64;
        for rlin in 0..n_red {
            let coords = self.coords(kc, &unravel(rlin, &self.red_ext));
            let leaf = |i: u8| {
                read_strided(
                    self.inputs,
                    self.operands,
                    i as usize,
                    &coords,
                    input_read(plan, i as usize),
                )
            };
            let ev = Eval {
                dtype: plan.dtype,
                params: self.params,
                leaf: &leaf,
                reduced: &panic_reduced,
                coord: &panic_coord,
            };
            let e = eval(plan.body, &ev);
            if matches!(rop, ReduceOp::ArgMax | ReduceOp::ArgMin) {
                let state = (int_acc, &mut acc_f, &mut acc_i, &mut best_idx);
                arg_fold(rop, e, rlin, state, &mut have);
            } else {
                fold_step(rop, e, int_acc, &mut acc_f, &mut acc_i, &mut have);
            }
        }
        if matches!(rop, ReduceOp::ArgMax | ReduceOp::ArgMin) {
            Val::Int(i128::from(best_idx))
        } else if int_acc {
            Val::Int(acc_i)
        } else if matches!(rop, ReduceOp::Mean) {
            Val::Float(acc_f / prod(&self.red_ext) as f64)
        } else {
            Val::Float(acc_f)
        }
    }

    /// The input coordinates of kept position `kc` and reduced position `rc`.
    fn coords(&self, kc: &[i64], rc: &[i64]) -> Vec<i64> {
        let mut coords = vec![0i64; self.plan.key.rank as usize];
        for (j, &a) in self.kept.iter().enumerate() {
            coords[a] = kc[j];
        }
        for (j, &a) in self.reduced.iter().enumerate() {
            coords[a] = rc[j];
        }
        coords
    }

    /// The output offset of kept position `kc`: `keepdim` ⇒ per-input-axis; collapse ⇒ per-kept-position.
    fn out_offset(&self, kc: &[i64], strides: &[i64], keepdim: bool) -> i64 {
        self.kept
            .iter()
            .enumerate()
            .map(|(j, &a)| kc[j] * strides[if keepdim { a } else { j }])
            .sum()
    }

    /// The `post` epilogue over `Reduced(0)` = `finalized` (default identity).
    fn post(&self, post: &ScalarExpr, finalized: Val) -> Val {
        let reduced_leaf = |s: u8| {
            assert_eq!(s, 0, "reduction post reads only Reduced(0)");
            finalized
        };
        let ev = Eval {
            dtype: self.plan.dtype,
            params: self.params,
            leaf: &(|i: u8| panic!("reduction post reads no Input({i})")),
            reduced: &reduced_leaf,
            coord: &panic_coord,
        };
        eval(post, &ev)
    }
}

pub(super) fn eval_reduction(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
    params: &[f64],
) -> TypedBuffer {
    let (rop, keepdim, post) = match plan.access {
        Access::Reduction {
            op, keepdim, post, ..
        } => (*op, *keepdim, post),
        _ => unreachable!(),
    };
    let n_in = plan.n_inputs as usize;
    let rank = plan.key.rank as usize;
    let in0 = &operands[0];
    let (reduced, kept) = reduction_axes(plan, rank);
    let kept_ext: Vec<i64> = kept.iter().map(|&a| in0.shape[a]).collect();
    let red_ext: Vec<i64> = reduced.iter().map(|&a| in0.shape[a]).collect();
    let n_kept = prod(&kept_ext).max(0);

    let mut out = alloc_output(plan, operands, n_in, 0);
    let out_dt = plan.out_dtype_of(0);
    if is_int(plan.dtype) {
        check_int_reduction(plan, rop);
    }
    let run = ReduceRun {
        plan,
        operands,
        inputs,
        params,
        rop,
        reduced,
        kept,
        red_ext,
    };

    for klin in 0..n_kept {
        let kc = unravel(klin, &kept_ext);
        let posted = run.post(post, run.fold_cell(&kc));
        let off = run.out_offset(&kc, &out.strides, keepdim);
        store_val(posted, out_dt, &mut out.bytes, off as usize);
    }
    out
}

// ===========================================================================
// B'. Contraction (matmul).
