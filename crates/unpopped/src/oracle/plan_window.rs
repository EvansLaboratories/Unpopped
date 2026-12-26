// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scan, window and im2col evaluation.
//!
//! A section of the oracle (ROADMAP U30): `oracle.rs` glob-imports it, so every path it had is unchanged.

use super::*;

// ===========================================================================

/// The running prefix of a scan, in the integer domain (`i`) or the float one (`f`); `have` once a `Max` or `Min` has seen a value.
#[derive(Clone, Copy)]
struct ScanAcc {
    f: f64,
    i: i128,
    have: bool,
}

impl ScanAcc {
    /// The accumulator in its own domain.
    fn value(&self, int_acc: bool) -> Val {
        if int_acc {
            Val::Int(self.i)
        } else {
            Val::Float(self.f)
        }
    }

    /// Stores a combined value back into the active domain.
    fn set(&mut self, v: Val, int_acc: bool) {
        set_acc(v, int_acc, &mut self.f, &mut self.i);
    }

    /// Folds `v` into a running `Max` or `Min`; a float NaN replaces the accumulator.
    fn update_extreme(&mut self, sop: ReduceOp, int_acc: bool, v: Val) {
        let max = matches!(sop, ReduceOp::Max);
        if int_acc {
            let x = v.i128();
            let better = if max { x > self.i } else { x < self.i };
            if !self.have || better {
                self.i = x;
            }
        } else {
            let x = v.f64();
            let better = if max { x > self.f } else { x < self.f };
            if !self.have || x.is_nan() || better {
                self.f = x;
            }
        }
        self.have = true;
    }
}

/// `a` combined with `b` under a scan's `Sum` or `Prod`, wrapping to the operation width `width` in the integer domain.
fn scan_combine(sop: ReduceOp, (int_acc, width): (bool, u32), a: Val, b: Val) -> Val {
    if int_acc {
        let r = match sop {
            ReduceOp::Sum => a.i128().wrapping_add(b.i128()),
            _ => a.i128().wrapping_mul(b.i128()),
        };
        Val::Int(wrap_bits(r, width))
    } else {
        Val::Float(match sop {
            ReduceOp::Sum => a.f64() + b.f64(),
            _ => a.f64() * b.f64(),
        })
    }
}

/// What a scan reads and writes: the plan and its buffers, the stride `inner` between a row's elements, the last axis, and the
/// output element type.
struct ScanRun<'a, 'p> {
    plan: &'a KernelPlan<'p>,
    operands: &'a [OperandDesc],
    inputs: &'a [TypedBuffer],
    params: &'a [f64],
    inner: i64,
    last: u8,
    out_dt: ElementKind,
}

/// One element of a scan: element `j` of row `row`, whose first element is at `base`.
struct ScanSite<'a, 'p> {
    run: &'a ScanRun<'a, 'p>,
    base: i64,
    row: i64,
    j: i64,
}

impl ScanSite<'_, '_> {
    /// Input `i` at this element.
    fn leaf(&self, i: u8) -> Val {
        let r = self.run;
        let at = if r.inner == 1 {
            let row_base = input_base(r.plan, r.operands, i as usize, (self.base, self.row));
            role_index(r.plan, i as usize, r.last, row_base, self.j, self.row)
        } else {
            self.base + self.j * r.inner // a strided scan: every input is full-width dense
        };
        read_flat(r.inputs, r.operands, i as usize, at)
    }

    /// The `pre` expression at this element (it has no running prefix).
    fn pre(&self, pre: &ScalarExpr) -> Val {
        let leaf = |i: u8| self.leaf(i);
        let ev = Eval {
            dtype: self.run.plan.dtype,
            params: self.run.params,
            leaf: &leaf,
            reduced: &panic_reduced,
            coord: &panic_coord,
        };
        eval(pre, &ev)
    }

    /// Writes the `post` expression, the running `prefix` bound as `Reduced(0)`, to this element of `result`.
    fn write(&self, post: &ScalarExpr, prefix: Val, result: &mut TypedBuffer) {
        let leaf = |i: u8| self.leaf(i);
        let reduced_leaf = |s: u8| {
            assert_eq!(s, 0, "scan post reads only Reduced(0)");
            prefix
        };
        let ev = Eval {
            dtype: self.run.plan.dtype,
            params: self.run.params,
            leaf: &leaf,
            reduced: &reduced_leaf,
            coord: &panic_coord,
        };
        let out_val = eval(post, &ev);
        let at = (self.base + self.j * self.run.inner) as usize;
        store_val(out_val, self.run.out_dt, &mut result.bytes, at);
    }
}

/// How a scan folds: its operation, whether it is exclusive, the accumulator's domain and wrap width, and the identity.
struct ScanCfg {
    sop: ReduceOp,
    exclusive: bool,
    int_acc: bool,
    width: u32,
    ident: Val,
}

/// A `Sum` or `Prod` step: the prefix is written before folding `v` in (exclusive) or after.
fn fold_sum_prod(acc: &mut ScanAcc, v: Val, cfg: &ScanCfg, write: &mut dyn FnMut(Val)) {
    let ScanCfg {
        sop,
        exclusive,
        int_acc,
        width,
        ..
    } = *cfg;
    let cur = acc.value(int_acc);
    if exclusive {
        write(cur);
        acc.set(scan_combine(sop, (int_acc, width), cur, v), int_acc);
    } else {
        acc.set(scan_combine(sop, (int_acc, width), cur, v), int_acc);
        write(acc.value(int_acc));
    }
}

/// A `Max` or `Min` step: the exclusive prefix before the first element is the identity.
fn fold_extreme(acc: &mut ScanAcc, v: Val, cfg: &ScanCfg, write: &mut dyn FnMut(Val)) {
    let ScanCfg {
        sop,
        exclusive,
        int_acc,
        ident,
        ..
    } = *cfg;
    if exclusive {
        write(if acc.have { acc.value(int_acc) } else { ident });
        acc.update_extreme(sop, int_acc, v);
    } else {
        acc.update_extreme(sop, int_acc, v);
        write(acc.value(int_acc));
    }
}

/// Folds element `jj` (value `v`) into the running prefix `acc`, writing the prefix before it (exclusive) or after it.
fn fold_scan_step(
    acc: &mut ScanAcc,
    v: Val,
    (cfg, jj): (&ScanCfg, i64),
    write: &mut dyn FnMut(Val),
) {
    let (sop, exclusive) = (cfg.sop, cfg.exclusive);
    match sop {
        ReduceOp::Sum | ReduceOp::Prod => fold_sum_prod(acc, v, cfg, write),
        ReduceOp::Max | ReduceOp::Min => fold_extreme(acc, v, cfg, write),
        ReduceOp::Mean => {
            // a running mean (an Unpopped extension, KISS#766): the running sum over the count folded so
            // far, so an exclusive lane 0 is 0 / 0 = NaN
            let count = (if exclusive { jj } else { jj + 1 }) as f64;
            if exclusive {
                write(Val::Float(acc.f / count));
                acc.f += v.f64();
            } else {
                acc.f += v.f64();
                write(Val::Float(acc.f / count));
            }
        }
        ReduceOp::And
        | ReduceOp::Or
        | ReduceOp::Xor
        | ReduceOp::MaxNum
        | ReduceOp::MinNum
        | ReduceOp::ArgMax
        | ReduceOp::ArgMin => {
            panic!("oracle: Scan rejects {sop:?}")
        }
    }
}

/// The `pre` and `post` expressions of a scan plan.
fn scan_bodies<'a>(plan: &KernelPlan<'a>) -> (&'a ScalarExpr, &'a ScalarExpr) {
    match plan.access {
        Access::Scan { pre, post, .. } => (pre, post),
        _ => unreachable!(),
    }
}

/// The operation, axis, direction and exclusivity of a scan plan.
fn scan_schedule(plan: &KernelPlan<'_>) -> (ReduceOp, u8, bool, bool) {
    match plan.schedule {
        Schedule::Scan {
            op,
            axis,
            reverse,
            exclusive,
            ..
        } => (op, axis, reverse, exclusive),
        _ => unreachable!(),
    }
}

/// The scanned axis `ax` splits the tensor of `shape` as (outer, k, inner): a "row" is one (outer, inner) pair, its element `j`
/// sits `inner` apart. Along the innermost axis `inner` is 1 and this is the dense row walk. Returns `k`, `inner` and the row count.
fn scan_extents(shape: &[i64], ax: usize) -> (i64, i64, i64) {
    let k = shape[ax];
    let inner = prod(&shape[ax + 1..]).max(1);
    let outer = prod(&shape[..ax]).max(0);
    (k, inner, if k > 0 { outer * inner } else { 0 })
}

/// How the scan folds, and the empty prefix every row starts from: the monoid identity in each domain.
fn scan_start(plan: &KernelPlan<'_>, sop: ReduceOp, exclusive: bool) -> (ScanCfg, ScanAcc) {
    let int_acc = is_int(plan.dtype);
    let (ident_f, ident_i) = scan_identity(sop, plan.dtype);
    let cfg = ScanCfg {
        sop,
        exclusive,
        int_acc,
        width: op_width(plan.dtype),
        ident: if int_acc {
            Val::Int(ident_i)
        } else {
            Val::Float(ident_f)
        },
    };
    let acc = ScanAcc {
        f: ident_f,
        i: ident_i,
        have: false,
    };
    (cfg, acc)
}

pub(super) fn eval_scan(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
    params: &[f64],
) -> TypedBuffer {
    let (pre, post) = scan_bodies(plan);
    let (sop, axis, reverse, exclusive) = scan_schedule(plan);
    let n_in = plan.n_inputs as usize;
    let rank = plan.key.rank as usize;
    let last = (rank - 1) as u8;
    let out = &operands[n_in];
    let (k, inner, n_rows) = scan_extents(&out.shape[..rank], usize::from(axis));
    let mut result = alloc_output(plan, operands, n_in, 0);
    let run = ScanRun {
        plan,
        operands,
        inputs,
        params,
        inner,
        last,
        out_dt: plan.out_dtype_of(0),
    };

    let (cfg, start) = scan_start(plan, sop, exclusive);

    for row in 0..n_rows {
        let base = (row / inner) * k * inner + row % inner;
        let mut acc = start;
        for jj in 0..k {
            let j = if reverse { k - 1 - jj } else { jj };
            let site = ScanSite {
                run: &run,
                base,
                row,
                j,
            };
            let v = site.pre(pre);
            let mut write = |prefix: Val| site.write(post, prefix, &mut result);
            fold_scan_step(&mut acc, v, (&cfg, jj), &mut write);
        }
    }
    result
}

/// Store a combined Val back into the active accumulator domain.
pub(super) fn set_acc(v: Val, int_acc: bool, acc_f: &mut f64, acc_i: &mut i128) {
    if int_acc {
        *acc_i = v.i128();
    } else {
        *acc_f = v.f64();
    }
}

/// The scan monoid identity in (float, int) domains. Max/Min identities are the
/// type extremes (the int extreme is only meaningful — and only computed — for an
/// integer dtype; the float slot carries `±inf`).
pub(super) fn scan_identity(sop: ReduceOp, dt: ElementKind) -> (f64, i128) {
    let ext = |neg: bool| if is_int(dt) { int_extreme(dt, neg) } else { 0 };
    match sop {
        ReduceOp::Sum => (0.0, 0),
        ReduceOp::Prod => (1.0, 1),
        ReduceOp::Max => (f64::NEG_INFINITY, ext(true)),
        ReduceOp::Min => (f64::INFINITY, ext(false)),
        ReduceOp::Mean => (0.0, 0),
        ReduceOp::And
        | ReduceOp::Or
        | ReduceOp::Xor
        | ReduceOp::MaxNum
        | ReduceOp::MinNum
        | ReduceOp::ArgMax
        | ReduceOp::ArgMin => {
            panic!("oracle: Scan rejects {sop:?}")
        }
    }
}

// ===========================================================================
// E. Window (sliding-window pool; count_include_pad divisor).
// ===========================================================================

/// What a window reads and writes: the plan and its buffers, the stride `inner` between a row's elements, the last axis, and
/// the output element type.
struct WindowRun<'a, 'p> {
    plan: &'a KernelPlan<'p>,
    operands: &'a [OperandDesc],
    inputs: &'a [TypedBuffer],
    params: &'a [f64],
    inner: i64,
    last: u8,
    out_dt: ElementKind,
}

/// A window plan's schedule, read once.
struct WindowCfg {
    wop: ReduceOp,
    axis: u8,
    k_in: i64,
    k_out: i64,
    size: i64,
    stride: i64,
    dil: i64,
    plo: i64,
    count_include_pad: bool,
}

/// The `pre` and `post` expressions of a window plan.
fn window_bodies<'a>(plan: &KernelPlan<'a>) -> (&'a ScalarExpr, &'a ScalarExpr) {
    match plan.access {
        Access::Window { pre, post, .. } => (pre, post),
        _ => unreachable!(),
    }
}

/// The schedule of a window plan, and the declining check on it: KISS-OPS-6.13-0011 has a reader decline a window with no
/// in-bounds tap (the oracle used to answer with the monoid identity). The oracle has no error channel, so it panics, as its
/// other precondition failures do, with the typed error's text.
fn window_cfg(plan: &KernelPlan<'_>, operands: &[OperandDesc]) -> WindowCfg {
    let Schedule::Window {
        op,
        axis,
        size,
        stride,
        dilation,
        pad_lo,
        count_include_pad,
        ..
    } = plan.schedule
    else {
        unreachable!()
    };
    let ax = usize::from(axis);
    let (k_in, k_out) = (
        operands[0].shape[ax],
        operands[plan.n_inputs as usize].shape[ax],
    );
    if let Err(e) = crate::window_taps::check_window_taps(
        k_in,
        k_out,
        u32::from(size),
        u32::from(stride),
        u32::from(dilation),
        u32::from(pad_lo),
    ) {
        panic!("oracle: {e}");
    }
    WindowCfg {
        wop: op,
        axis,
        k_in,
        k_out,
        size: i64::from(size),
        stride: i64::from(stride),
        dil: i64::from(dilation),
        plo: i64::from(pad_lo),
        count_include_pad,
    }
}

/// The running fold of one window's taps, in the integer domain (`i`) or the float one (`f`); `best_*` is the running extreme.
struct WindowAcc {
    f: f64,
    i: i128,
    best_f: f64,
    best_i: i128,
    cnt: i64,
    have: bool,
}

impl WindowAcc {
    /// A product starts at the multiplicative identity.
    fn new(wop: ReduceOp) -> Self {
        let one = matches!(wop, ReduceOp::Prod);
        Self {
            f: if one { 1.0 } else { 0.0 },
            i: i128::from(one),
            best_f: 0.0,
            best_i: 0,
            cnt: 0,
            have: false,
        }
    }

    /// Folds one tap value `v` in. `dom` is (integer domain, wrap width).
    fn fold(&mut self, wop: ReduceOp, dom: (bool, u32), v: Val) {
        let (int_acc, width) = dom;
        match wop {
            ReduceOp::Sum | ReduceOp::Mean => {
                if int_acc {
                    self.i = wrap_bits(self.i.wrapping_add(v.i128()), width);
                } else {
                    self.f += v.f64();
                }
                self.cnt += 1;
            }
            ReduceOp::Prod => {
                if int_acc {
                    self.i = wrap_bits(self.i.wrapping_mul(v.i128()), width);
                } else {
                    self.f *= v.f64();
                }
                self.cnt += 1;
            }
            ReduceOp::Max | ReduceOp::Min => self.fold_extreme(wop, int_acc, v),
            ReduceOp::And
            | ReduceOp::Or
            | ReduceOp::Xor
            | ReduceOp::MaxNum
            | ReduceOp::MinNum
            | ReduceOp::ArgMax
            | ReduceOp::ArgMin => panic!("oracle: Window rejects {wop:?}"),
        }
    }

    /// Folds `v` into the running `Max` or `Min`; a float NaN replaces the extreme.
    fn fold_extreme(&mut self, wop: ReduceOp, int_acc: bool, v: Val) {
        let max = matches!(wop, ReduceOp::Max);
        if int_acc {
            let x = v.i128();
            let better = if max {
                x > self.best_i
            } else {
                x < self.best_i
            };
            if !self.have || better {
                self.best_i = x;
            }
        } else {
            let x = v.f64();
            let better = if max {
                x > self.best_f
            } else {
                x < self.best_f
            };
            if !self.have || x.is_nan() || better {
                self.best_f = x;
            }
        }
        self.have = true;
    }

    /// The window's value, the `Reduced(0)` its `post` sees.
    fn finish(&self, cfg: &WindowCfg, plan: &KernelPlan<'_>) -> Val {
        let int_acc = is_int(plan.dtype);
        match cfg.wop {
            ReduceOp::Sum | ReduceOp::Prod => {
                if int_acc {
                    Val::Int(self.i)
                } else {
                    Val::Float(self.f)
                }
            }
            ReduceOp::Mean => {
                // Float-only (asserted upstream).
                let div = if cfg.count_include_pad {
                    cfg.size as f64
                } else {
                    self.cnt as f64
                };
                Val::Float(if cfg.count_include_pad || self.cnt > 0 {
                    self.f / div
                } else {
                    0.0
                })
            }
            ReduceOp::Max | ReduceOp::Min => {
                let (ident_f, ident_i) = scan_identity(cfg.wop, plan.dtype);
                if int_acc {
                    Val::Int(if self.have { self.best_i } else { ident_i })
                } else {
                    Val::Float(if self.have { self.best_f } else { ident_f })
                }
            }
            ReduceOp::And
            | ReduceOp::Or
            | ReduceOp::Xor
            | ReduceOp::MaxNum
            | ReduceOp::MinNum
            | ReduceOp::ArgMax
            | ReduceOp::ArgMin => unreachable!(),
        }
    }
}

impl WindowRun<'_, '_> {
    /// Input `i` at position `pos` of the row starting at `base`.
    fn read_at(&self, i: u8, base: i64, pos: i64, row: i64) -> Val {
        let at = if self.inner == 1 {
            role_index(self.plan, i as usize, self.last, base, pos, row)
        } else {
            base + pos * self.inner // a strided window: every input is full-width dense
        };
        read_flat(self.inputs, self.operands, i as usize, at)
    }

    /// The `pre` expression at input position `pos`.
    fn eval_pre(&self, pre: &ScalarExpr, (base, row): (i64, i64), pos: i64) -> Val {
        let leaf = |i: u8| self.read_at(i, base, pos, row);
        let ev = Eval {
            dtype: self.plan.dtype,
            params: self.params,
            leaf: &leaf,
            reduced: &panic_reduced,
            coord: &panic_coord,
        };
        eval(pre, &ev)
    }

    /// The `post` expression at output position `o`, the window value `prefix` bound as `Reduced(0)`.
    fn eval_post(&self, post: &ScalarExpr, prefix: Val, (base, row): (i64, i64), o: i64) -> Val {
        let leaf = |i: u8| self.read_at(i, base, o, row);
        let reduced_leaf = |s: u8| {
            assert_eq!(s, 0, "window post reads only Reduced(0)");
            prefix
        };
        let ev = Eval {
            dtype: self.plan.dtype,
            params: self.params,
            leaf: &leaf,
            reduced: &reduced_leaf,
            coord: &panic_coord,
        };
        eval(post, &ev)
    }
}

pub(super) fn eval_window(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
    params: &[f64],
) -> TypedBuffer {
    let (pre, post) = window_bodies(plan);
    let n_in = plan.n_inputs as usize;
    let rank = plan.key.rank as usize;
    // The pooled axis splits the tensor as (outer, k, inner): a "row" is one (outer, inner) pair and its elements sit
    // `inner` apart. Along the innermost axis `inner` is 1 and this is the dense row walk.
    let cfg = window_cfg(plan, operands);
    let ax = usize::from(cfg.axis);
    let (k_in, k_out) = (cfg.k_in, cfg.k_out);
    let out = &operands[n_in];
    let inner = prod(&out.shape[ax + 1..rank]).max(1);
    let outer = prod(&out.shape[..ax]).max(0);
    let n_rows = if k_out > 0 { outer * inner } else { 0 };
    let dom = (is_int(plan.dtype), op_width(plan.dtype));

    let mut result = alloc_output(plan, operands, n_in, 0);
    let run = WindowRun {
        plan,
        operands,
        inputs,
        params,
        inner,
        last: (rank - 1) as u8,
        out_dt: plan.out_dtype_of(0),
    };

    for row in 0..n_rows {
        let (ob, ib) = (row / inner, row % inner);
        let base = ob * k_in * inner + ib;
        let out_base = ob * k_out * inner + ib;
        for o in 0..k_out {
            // Fold the valid taps.
            let mut acc = WindowAcc::new(cfg.wop);
            for kk in 0..cfg.size {
                let p = o * cfg.stride - cfg.plo + kk * cfg.dil;
                if p < 0 || p >= k_in {
                    continue;
                }
                acc.fold(cfg.wop, dom, run.eval_pre(pre, (base, row), p));
            }
            let prefix = acc.finish(&cfg, plan);
            let v = run.eval_post(post, prefix, (base, row), o);
            let at = (out_base + o * inner) as usize;
            store_val(v, run.out_dt, &mut result.bytes, at);
        }
    }
    result
}

// ===========================================================================
// G. Im2Col (2-D expanding gather — BIT-EXACT raw copy).
// ===========================================================================

/// The sliding-window geometry of an `Im2Col` plan over its first operand, with the output extents derived (the key carries none).
struct Im2ColDims {
    c_in: i64,
    kernel: (i64, i64),
    stride: (i64, i64),
    pad_lo: (i64, i64),
    dilation: (i64, i64),
    input: (i64, i64),
    out: (i64, i64),
}

impl Im2ColDims {
    fn of(plan: &KernelPlan<'_>, in0: &OperandDesc) -> Self {
        let Schedule::Im2Col {
            kernel,
            stride,
            pad_lo,
            pad_hi,
            dilation,
        } = plan.schedule
        else {
            unreachable!();
        };
        let pair = |p: (u8, u8)| (i64::from(p.0), i64::from(p.1));
        let (kernel, stride, pad_lo) = (pair(kernel), pair(stride), pair(pad_lo));
        let (pad_hi, dilation) = (pair(pad_hi), pair(dilation));
        let input = (in0.shape[2], in0.shape[3]);
        let o_h = (input.0 + pad_lo.0 + pad_hi.0 - dilation.0 * (kernel.0 - 1) - 1) / stride.0 + 1;
        let o_w = (input.1 + pad_lo.1 + pad_hi.1 - dilation.1 * (kernel.1 - 1) - 1) / stride.1 + 1;
        Self {
            c_in: in0.shape[1],
            kernel,
            stride,
            pad_lo,
            dilation,
            input,
            out: (o_h, o_w),
        }
    }

    /// The element of the input that output element `t` of the unrolled matrix reads, given the batch size is folded into `t`;
    /// `None` where the window is in the padding.
    fn source(&self, t: i64) -> Option<i64> {
        let ((kh, kw), (o_h, o_w)) = (self.kernel, self.out);
        let (h_in, w_in) = self.input;
        let col = t % (o_h * o_w);
        let row_full = t / (o_h * o_w);
        let oh = col / o_w;
        let ow = col - oh * o_w;
        let patch = row_full % (self.c_in * kh * kw);
        let nn = row_full / (self.c_in * kh * kw);
        let cc = patch / (kh * kw);
        let kij = patch - cc * (kh * kw);
        let ki = kij / kw;
        let kj = kij - ki * kw;
        let in_h = oh * self.stride.0 - self.pad_lo.0 + ki * self.dilation.0;
        let in_w = ow * self.stride.1 - self.pad_lo.1 + kj * self.dilation.1;
        let inside = in_h >= 0 && in_h < h_in && in_w >= 0 && in_w < w_in;
        inside.then(|| ((nn * self.c_in + cc) * h_in + in_h) * w_in + in_w)
    }
}

pub(super) fn eval_im2col(
    plan: &KernelPlan<'_>,
    operands: &[OperandDesc],
    inputs: &[TypedBuffer],
) -> TypedBuffer {
    let n_in = plan.n_inputs as usize;
    let in0 = &operands[0];
    let dims = Im2ColDims::of(plan, in0);
    let sz = elem_size(in0.dtype);
    let total = in0.shape[0] * dims.c_in * dims.kernel.0 * dims.kernel.1 * dims.out.0 * dims.out.1;

    let mut out = alloc_output(plan, operands, n_in, 0);
    let in_bytes = &inputs[0].bytes;
    let in_base = inputs[0].base_offset;

    for t in 0..total {
        // else: typed zero == zeroed bytes (already zero-initialized).
        if let Some(src) = dims.source(t) {
            let dst = t as usize * sz;
            let src_b = (src + in_base) as usize * sz;
            out.bytes[dst..dst + sz].copy_from_slice(&in_bytes[src_b..src_b + sz]);
        }
    }
    out
}
