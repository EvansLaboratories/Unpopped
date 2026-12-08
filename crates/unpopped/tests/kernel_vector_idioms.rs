// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Vector and matrix idioms from existing nodes** (Slang union row 35): a three-lane value, `dot`, `cross` and a
//! 3x3 by 3x3 `mul`, spelled lane by lane and run on the kernel oracle.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const F32: ElementKind = ElementKind::F32;

fn at(buffer: u32, i: usize) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i as i128, ElementKind::U32)],
    }
}

/// Element `i` of read buffer `buffer` (0 or 1): `run` loads both into locals first, `a` then `b`.
fn load(buffer: u32, i: usize) -> ScalarExpr {
    ScalarExpr::Local(buffer * 9 + i as u32)
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn sub(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a), Box::new(b))
}

/// The three-lane value at `buffer[base..base + 3]`.
fn vec3(buffer: u32, base: usize) -> ScalarExpr {
    ScalarExpr::Pack((0..3).map(|i| load(buffer, base + i)).collect())
}

fn lane(v: &ScalarExpr, i: u8) -> ScalarExpr {
    ScalarExpr::Extract(Box::new(v.clone()), i)
}

fn dot(a: &ScalarExpr, b: &ScalarExpr) -> ScalarExpr {
    let term = |i| mul(lane(a, i), lane(b, i));
    add(add(term(0), term(1)), term(2))
}

/// Run one thread storing `values[i]` to `out[i]`, over the read buffers `a` and `b`.
fn run(a: &[f32], b: &[f32], values: Vec<ScalarExpr>) -> Vec<f32> {
    let n = values.len();
    let read = |name| Param::buffer(name, F32, BufferRole::Read, Some(1));
    let mut body: Vec<Stmt> = [(0, a.len()), (1, b.len())]
        .into_iter()
        .flat_map(|(buffer, len)| {
            (0..len).map(move |i| Stmt::Load {
                local: buffer * 9 + i as u32,
                place: at(buffer, i),
            })
        })
        .collect();
    body.extend(
        values
            .into_iter()
            .enumerate()
            .map(|(i, value)| Stmt::Store {
                place: at(2, i),
                value,
            }),
    );
    let k = KernelFn::new(
        "vector",
        F32,
        vec![
            read("a"),
            read("b"),
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(F32); 18],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    check_kernel(&k).expect("well formed");
    let buf = |v: &[f32]| KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v));
    let mut args = vec![buf(a), buf(b), buf(&vec![0.0; n])];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!("a buffer")
    };
    out.bytes
        .chunks_exact(4)
        .map(|w| f32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

#[test]
fn a_three_lane_sum_adds_lane_by_lane_and_dot_sums_the_products() {
    let (x, y) = (vec3(0, 0), vec3(1, 0));
    let sum = add(x.clone(), y.clone());
    let mut values: Vec<_> = (0..3).map(|i| lane(&sum, i)).collect();
    values.push(dot(&x, &y));
    let got = run(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], values);
    assert_eq!(got, [5.0, 7.0, 9.0, 32.0]);
}

#[test]
fn cross_is_the_right_handed_product() {
    let (x, y) = (vec3(0, 0), vec3(1, 0));
    let cross = (0..3u8)
        .map(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            sub(mul(lane(&x, j), lane(&y, k)), mul(lane(&x, k), lane(&y, j)))
        })
        .collect();
    let got = run(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], cross);
    assert_eq!(got, [-3.0, 6.0, -3.0]);
}

#[test]
fn a_row_major_matrix_product_is_a_dot_of_each_row_with_each_column() {
    let column = |c: usize| ScalarExpr::Pack((0..3).map(|r| load(1, 3 * r + c)).collect());
    let values = (0..9)
        .map(|i| dot(&vec3(0, 3 * (i / 3)), &column(i % 3)))
        .collect();
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0];
    let b = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 1.0];
    let got = run(&a, &b, values);
    assert_eq!(got, [10.0, 2.0, 5.0, 22.0, 5.0, 14.0, 37.0, 8.0, 24.0]);
}
