// SPDX-License-Identifier: MIT OR Apache-2.0
//! **3-D convolution at the kernel layer** (CUTLASS survey row 46): NDHWC activations, filter `[T, R, S, C, K]`, a different
//! stride, dilation and asymmetric padding on each of the three spatial axes, index math in the loops. The oracle result is
//! compared with a host SCATTER reference (the kernel gathers) over integer data. Mutants (the depth dilation ignored, the
//! depth padding taken from the height axis, the first and last spatial strides swapped) stay in range and fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;
const N: i64 = 2;
const C: i64 = 2;
const K: i64 = 3;

/// One spatial axis: input and filter extents, stride, dilation, padding before and after.
#[derive(Clone, Copy)]
struct Axis {
    input: i64,
    taps: i64,
    stride: i64,
    dil: i64,
    before: i64,
    after: i64,
}

impl Axis {
    const fn output(self) -> i64 {
        (self.input + self.before + self.after - self.dil * (self.taps - 1) - 1) / self.stride + 1
    }
}

const fn axis(input: i64, taps: i64, stride: i64, dil: i64, before: i64, after: i64) -> Axis {
    Axis {
        input,
        taps,
        stride,
        dil,
        before,
        after,
    }
}

/// Depth, height, width.
const AXES: [Axis; 3] = [
    axis(6, 2, 2, 2, 1, 0),
    axis(4, 3, 1, 1, 0, 1),
    axis(5, 2, 3, 2, 2, 1),
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mutant {
    None,
    DepthDilationIgnored,
    DepthPadFromHeight,
    StridesSwapped,
}

fn mutated(m: Mutant) -> [Axis; 3] {
    let mut a = AXES;
    match m {
        Mutant::None => {}
        Mutant::DepthDilationIgnored => a[0].dil = 1,
        Mutant::DepthPadFromHeight => a[0].before = AXES[1].before,
        Mutant::StridesSwapped => (a[0].stride, a[2].stride) = (AXES[2].stride, AXES[0].stride),
    }
    a
}

fn ci(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}
fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn exec_i32(id: ExecId) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(id)),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}
fn at(buffer: u32, coords: Vec<ScalarExpr>) -> Place {
    Place::Logical { buffer, coords }
}
fn counted(local: u32, end: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: Unroll::None,
        local,
        start: ci(0),
        end: ci(end),
        step: ci(1),
        body: Block(body),
    }
}
fn when(cond: ScalarExpr, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(vec![]),
    }
}

/// The channel loop at one tap: locals 3..6 hold the input position, 7 and 8 the operands, 9 the sum.
fn channels(n: ScalarExpr, k: ScalarExpr) -> Stmt {
    let load = |local, place| Stmt::Load { local, place };
    counted(
        6,
        C,
        vec![
            load(7, at(0, vec![n, l(3), l(4), l(5), l(6)])),
            load(8, at(1, vec![l(0), l(1), l(2), l(6), k])),
            Stmt::Assign {
                local: 9,
                value: add(l(9), mul(l(7), l(8))),
            },
        ],
    )
}

/// Wrap `then` in the tap loop of axis `d` (tap local `d`, input position local `3 + d`), skipping taps outside the input.
fn tap_loop(d: u32, a: Axis, out: ScalarExpr, then: Stmt) -> Stmt {
    let i = 3 + d;
    let position = sub(
        add(mul(out, ci(a.stride)), mul(l(d), ci(a.dil))),
        ci(a.before),
    );
    let below = bin(BinaryOp::CmpLt, l(i), ci(a.input));
    counted(
        d,
        a.taps,
        vec![
            Stmt::Let {
                local: i,
                init: position,
            },
            when(
                bin(BinaryOp::CmpLt, ci(-1), l(i)),
                vec![when(below, vec![then])],
            ),
        ],
    )
}

/// Buffers: 0 `input` `[N, D, H, W, C]`, 1 `filter` `[T, R, S, C, K]`, 2 `out` `[N, OD, OH, OW, K]`. Block `(n, od)`; thread
/// `(x, y, z)` is output `(ow, oh, k)`.
fn conv3d(m: Mutant) -> KernelFn {
    let axes = mutated(m);
    let (n, od) = (exec_i32(ExecId::BlockIdx(0)), exec_i32(ExecId::BlockIdx(1)));
    let (ow, oh, k) = (
        exec_i32(ExecId::ThreadIdx(0)),
        exec_i32(ExecId::ThreadIdx(1)),
        exec_i32(ExecId::ThreadIdx(2)),
    );
    let out = [od.clone(), oh.clone(), ow.clone()];
    let mut inner = channels(n.clone(), k.clone());
    for d in (0..3).rev() {
        inner = tap_loop(d as u32, axes[d], out[d].clone(), inner);
    }
    let body = vec![
        Stmt::Let {
            local: 9,
            init: ci(0),
        },
        inner,
        Stmt::Store {
            place: at(2, vec![n, od, oh, ow, k]),
            value: l(9),
        },
    ];
    let params = [
        ("input", BufferRole::Read),
        ("filter", BufferRole::Read),
        ("out", BufferRole::ReadWrite),
    ]
    .into_iter()
    .map(|(name, role)| Param::buffer(name, I32, role, Some(5)))
    .collect();
    let locals = (0..10).map(|_| LocalDecl::scalar(I32)).collect();
    // the launch keeps the TRUE output extents, so a mutant fails on values and not on the shape
    let [d, h, w] = AXES.map(|a| a.output() as u32);
    KernelFn::new("conv3d", I32, params, locals, Block(body))
        .with_launch(LaunchShape::new([w, h, K as u32], [N as u32, d, 1]))
}

fn buf(shape: &[i64], v: &[i32]) -> KernelArg {
    let strides: Vec<i64> = (0..shape.len())
        .map(|d| shape[d + 1..].iter().product())
        .collect();
    KernelArg::Buffer(TypedBuffer::new(
        I32,
        shape.to_vec(),
        strides,
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    ))
}

fn data(n: i64, salt: i64, modulus: i64) -> Vec<i32> {
    (0..n)
        .map(|i| ((i * (salt + 4) + salt) % modulus) as i32 - (modulus / 2) as i32)
        .collect()
}

fn inputs() -> (Vec<i32>, Vec<i32>) {
    let [d, h, w] = AXES;
    (
        data(N * d.input * h.input * w.input * C, 3, 11),
        data(d.taps * h.taps * w.taps * C * K, 5, 7),
    )
}

fn run(m: Mutant) -> Vec<i32> {
    let kernel = conv3d(m);
    assert_eq!(check_kernel(&kernel), Ok(()));
    let (x, f) = inputs();
    let [d, h, w] = AXES;
    let out = [N, d.output(), h.output(), w.output(), K];
    let mut args = [
        buf(&[N, d.input, h.input, w.input, C], &x),
        buf(&[d.taps, h.taps, w.taps, C, K], &f),
        buf(&out, &vec![0; out.iter().product::<i64>() as usize]),
    ];
    run_launch(&kernel, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(b) = &args[2] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn flat(dims: &[i64], at: &[i64]) -> usize {
    dims.iter().zip(at).fold(0, |a, (d, i)| a * d + i) as usize
}

/// The coordinates of flat index `i` in `dims`.
fn unflat<const R: usize>(dims: [i64; R], mut i: i64) -> [i64; R] {
    let mut c = [0; R];
    for d in (0..R).rev() {
        c[d] = i % dims[d];
        i /= dims[d];
    }
    c
}

/// Scatter reference: every (input element, filter tap) pair adds into the output position it belongs to, if any.
fn reference() -> Vec<i32> {
    let (x, f) = inputs();
    let [d, h, w] = AXES;
    let in_dims = [N, d.input, h.input, w.input, C];
    let f_dims = [d.taps, h.taps, w.taps, C, K];
    let out_dims = [N, d.output(), h.output(), w.output(), K];
    let mut out = vec![0; out_dims.iter().product::<i64>() as usize];
    for (xi, &xv) in x.iter().enumerate() {
        let p = unflat(in_dims, xi as i64);
        for (fi, &fv) in f.iter().enumerate() {
            let t = unflat(f_dims, fi as i64);
            if t[3] != p[4] {
                continue;
            }
            let o: Vec<Option<i64>> = (0..3)
                .map(|a| {
                    let ax = AXES[a];
                    let v = p[a + 1] + ax.before - t[a] * ax.dil;
                    (v >= 0 && v % ax.stride == 0 && v / ax.stride < ax.output())
                        .then(|| v / ax.stride)
                })
                .collect();
            if let [Some(od), Some(oh), Some(ow)] = o[..] {
                out[flat(&out_dims, &[p[0], od, oh, ow, t[4]])] += xv * fv;
            }
        }
    }
    out
}

#[test]
fn the_3d_convolution_matches_the_scatter_reference() {
    assert_eq!(AXES.map(Axis::output), [3, 3, 2]);
    let want = reference();
    assert!(want.iter().any(|&v| v != 0), "the corpus is not blind");
    assert_eq!(run(Mutant::None), want);
}

#[test]
fn the_axis_mutants_fail_by_value() {
    let want = reference();
    for m in [
        Mutant::DepthDilationIgnored,
        Mutant::DepthPadFromHeight,
        Mutant::StridesSwapped,
    ] {
        assert_ne!(run(m), want, "{m:?}");
    }
}
