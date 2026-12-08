// SPDX-License-Identifier: MIT OR Apache-2.0
//! `AppendStructuredBuffer` and `ConsumeStructuredBuffer` (union row Slang 5) as a buffer plus a counter
//! cell: append is `at = fetch_add(counter, 1); q[at] = v`, consume is `at = fetch_add(counter, -1) - 1;
//! v = q[at]`. The order threads reach the counter is unspecified, so the tests compare multisets.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;
const N: usize = 12;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

fn tid() -> ScalarExpr {
    let spec = CastSpec {
        to: I32,
        round: RoundMode::NearestEven,
        sat: Saturation::Wrap,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))), spec)
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

/// `local 0 = fetch_add(counter, step)`.
fn bump(step: i64) -> Stmt {
    Stmt::AtomicRmw {
        op: AtomicOp::Add,
        place: at(0, c(0)),
        value: c(step),
        old: Some(0),
        order: MemoryOrder::Relaxed,
        scope: Scope::Device,
    }
}

fn when(cond: ScalarExpr, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond,
        then: Block(then),
        els: Block(vec![]),
    }
}

fn load(local: u32, place: Place) -> Stmt {
    Stmt::Load { local, place }
}

fn store(place: Place, value: ScalarExpr) -> Stmt {
    Stmt::Store { place, value }
}

/// Buffers: 0 the counter, 1 the queue, 2 the per-thread input or output.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let buffer = |name, len| Param::buffer(name, I32, BufferRole::ReadWrite, Some(len));
    let mut k = KernelFn::new(
        "q",
        I32,
        vec![buffer("n", 1), buffer("q", 1), buffer("io", 1)],
        vec![LocalDecl::scalar(I32), LocalDecl::scalar(I32)],
        Block(body),
    );
    k.launch = Some(LaunchShape::new([N as u32, 1, 1], [1, 1, 1]));
    k
}

/// Run `k` on `(counter, queue, io)` and return all three.
fn run(k: &KernelFn, start: [&[i32]; 3]) -> [Vec<i32>; 3] {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args: Vec<KernelArg> = start
        .iter()
        .map(|v| {
            let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            KernelArg::Buffer(TypedBuffer::new(I32, vec![v.len() as i64], vec![1], bytes))
        })
        .collect();
    run_launch(k, &mut args).expect("no race");
    let words = |a: &KernelArg| {
        let KernelArg::Buffer(b) = a else {
            unreachable!()
        };
        b.bytes
            .chunks_exact(4)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    };
    [words(&args[0]), words(&args[1]), words(&args[2])]
}

fn sorted(mut v: Vec<i32>) -> Vec<i32> {
    v.sort_unstable();
    v
}

#[test]
fn appends_fill_a_compact_prefix_with_exactly_the_kept_values() {
    // thread t appends its input when that input is positive
    let input = [5, -1, 7, 0, 9, 11, -3, 13, 0, 15, 17, -2];
    let value = ScalarExpr::Local(1);
    let keep = bin(BinaryOp::CmpLt, c(0), value.clone());
    let k = kernel(vec![
        load(1, at(2, tid())),
        when(
            keep,
            vec![bump(1), store(at(1, ScalarExpr::Local(0)), value)],
        ),
    ]);
    let [n, q, _] = run(&k, [&[0], &[-9; N], &input]);
    let want: Vec<i32> = sorted(input.into_iter().filter(|v| *v > 0).collect());
    assert_eq!(n, [want.len() as i32]);
    assert_eq!(sorted(q[..want.len()].to_vec()), want);
    assert_eq!(
        q[want.len()..],
        vec![-9; N - want.len()],
        "nothing past the count"
    );
}

#[test]
fn consumes_take_each_element_once_and_the_rest_see_an_empty_queue() {
    const HELD: usize = 5;
    let queue = [21, 22, 23, 24, 25];
    let old = ScalarExpr::Local(0);
    let last = ScalarExpr::Sub(Box::new(old.clone()), Box::new(c(1)));
    let k = kernel(vec![
        bump(-1),
        when(
            bin(BinaryOp::CmpLt, c(0), old),
            vec![
                load(1, at(1, last)),
                store(at(2, tid()), ScalarExpr::Local(1)),
            ],
        ),
    ]);
    let [n, _, out] = run(&k, [&[HELD as i32], &queue, &[-1; N]]);
    assert_eq!(n, [HELD as i32 - N as i32]);
    let taken = sorted(out.iter().copied().filter(|v| *v != -1).collect());
    assert_eq!(taken, queue);
    assert_eq!(out.iter().filter(|v| **v == -1).count(), N - HELD);
}
