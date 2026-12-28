// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode of a kernel with barriers, in the barrier-uniform subset (`docs/options-u54-reverse-barriers.md`, option B):
//! one block of `THREADS` threads store their own element of a `Shared` allocation, meet at a barrier, and read the others'.
//! The gradient is compared with central finite differences of the original kernel, which the oracle runs on the same launch.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr as E};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_autodiff::{AutodiffError, reverse};
use unpopped_vocab::ElementKind as K;

const THREADS: usize = 4;
const X: [f64; THREADS] = [0.4, 0.7, 0.9, -0.3];
const W: [f64; THREADS] = [1.1, -0.5, 0.8, 0.6];
const SEED: [f64; THREADS] = [1.3, -0.6, 0.5, 0.2];

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn word(v: i128) -> E {
    E::ConstInt(v, K::U32)
}

fn me() -> E {
    E::Exec(ExecId::ThreadIdx(0))
}

fn buffer_at(buffer: u32, index: E) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn tile_at(index: E) -> Place {
    Place::Alloc { alloc: 0, index }
}

/// A kernel over inputs `x` and `w` and an output `y`, with a `Shared` tile of `THREADS` elements, locals 0..=3 `F64` and
/// 4 and 5 `U32`.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    sized(body, THREADS as u32)
}

/// [`kernel`] with a tile of `extent` elements.
fn sized(body: Vec<Stmt>, extent: u32) -> KernelFn {
    let mut locals = vec![LocalDecl::scalar(K::F64); 4];
    locals.extend(vec![LocalDecl::scalar(K::U32); 2]);
    let mut k = KernelFn::new(
        "tiled",
        K::F64,
        vec![
            Param::buffer("x", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("w", K::F64, BufferRole::Read, Some(1)),
            Param::buffer("y", K::F64, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]));
    k.allocs.push(AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        K::F64,
        Extent::Static(extent),
    ));
    k
}

/// Each thread stores `x[i] * w[i]`, the block meets, and thread `i` writes `tile[i] * tile[(i + 1) % THREADS] * x[i]`.
fn neighbour_product() -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local: 0,
            place: buffer_at(0, me()),
        },
        Stmt::Load {
            local: 1,
            place: buffer_at(1, me()),
        },
        Stmt::Store {
            place: tile_at(me()),
            value: mul(E::Local(0), E::Local(1)),
        },
        Stmt::barrier(Scope::Block),
        Stmt::Let {
            local: 4,
            init: E::Binary(
                BinaryOp::BitAnd,
                Box::new(add(me(), word(1))),
                Box::new(word(THREADS as i128 - 1)),
            ),
        },
        Stmt::Load {
            local: 2,
            place: tile_at(me()),
        },
        Stmt::Load {
            local: 3,
            place: tile_at(E::Local(4)),
        },
        Stmt::Store {
            place: buffer_at(2, me()),
            value: mul(mul(E::Local(2), E::Local(3)), E::Local(0)),
        },
    ]
}

/// Each thread stores `x[i] * w[i]`, the block meets, and every thread sums the whole tile: `y[i] = x[i] * sum_j tile[j]`.
/// Each tile element is read by every thread, so every adjoint element takes `THREADS` additions.
fn tiled_dot() -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local: 0,
            place: buffer_at(0, me()),
        },
        Stmt::Load {
            local: 1,
            place: buffer_at(1, me()),
        },
        Stmt::Store {
            place: tile_at(me()),
            value: mul(E::Local(0), E::Local(1)),
        },
        Stmt::barrier(Scope::Block),
        Stmt::Let {
            local: 2,
            init: E::Const(0.0),
        },
        Stmt::For {
            local: 4,
            start: word(0),
            end: word(THREADS as i128),
            step: word(1),
            unroll: Unroll::default(),
            body: Block(vec![
                Stmt::Load {
                    local: 3,
                    place: tile_at(E::Local(4)),
                },
                Stmt::Assign {
                    local: 2,
                    value: add(E::Local(2), E::Local(3)),
                },
            ]),
        },
        Stmt::Store {
            place: buffer_at(2, me()),
            value: mul(E::Local(2), E::Local(0)),
        },
    ]
}

/// A double buffer: each thread stores `x[i] * w[i]`, reads its neighbour's element into a local, the tile is **overwritten**
/// with the square of that local times `x[i]`, and `y[i] = tile[neighbour] * old`, where `old` is what the thread read before
/// the overwrite. The adjoint of the old read must reach the first store, and the new value's adjoint the second.
fn overwritten_tile() -> Vec<Stmt> {
    vec![
        Stmt::Load {
            local: 0,
            place: buffer_at(0, me()),
        },
        Stmt::Load {
            local: 1,
            place: buffer_at(1, me()),
        },
        Stmt::Store {
            place: tile_at(me()),
            value: mul(E::Local(0), E::Local(1)),
        },
        Stmt::barrier(Scope::Block),
        Stmt::Let {
            local: 4,
            init: E::Binary(
                BinaryOp::BitAnd,
                Box::new(add(me(), word(1))),
                Box::new(word(THREADS as i128 - 1)),
            ),
        },
        Stmt::Load {
            local: 2,
            place: tile_at(E::Local(4)),
        },
        Stmt::barrier(Scope::Block),
        Stmt::Store {
            place: tile_at(me()),
            value: mul(mul(E::Local(2), E::Local(2)), E::Local(0)),
        },
        Stmt::barrier(Scope::Block),
        Stmt::Load {
            local: 3,
            place: tile_at(E::Local(4)),
        },
        Stmt::Store {
            place: buffer_at(2, me()),
            value: mul(E::Local(3), E::Local(2)),
        },
    ]
}

/// [`overwritten_tile`] with the tile indexed at `2 * threadIdx.x + 1`: thread `i` owns element `2 i + 1` of a tile of
/// `2 * THREADS` elements, and the neighbour's element is read at its own owner index.
fn strided_overwritten_tile() -> Vec<Stmt> {
    let owner = |t: E| add(mul(t, word(2)), word(1));
    let mut body = overwritten_tile();
    for s in &mut body {
        match s {
            Stmt::Store {
                place: Place::Alloc { index, .. },
                ..
            } => *index = owner(me()),
            Stmt::Load {
                place: Place::Alloc { index, .. },
                ..
            } => *index = owner(index.clone()),
            _ => {}
        }
    }
    body
}

fn buffer(values: &[f64]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f64_as(
        K::F64,
        &[values.len() as i64],
        values,
    ))
}

fn values(arg: &KernelArg) -> Vec<f64> {
    match arg {
        KernelArg::Buffer(b) => b.to_f64_vec(),
        other => panic!("not a buffer: {other:?}"),
    }
}

/// `sum_i SEED[i] * y[i]` of the original kernel.
fn objective(k: &KernelFn, x: &[f64], w: &[f64]) -> f64 {
    let mut args = [buffer(x), buffer(w), buffer(&[0.0; THREADS])];
    run_launch(k, &mut args).expect("the kernel runs");
    values(&args[2]).iter().zip(SEED).map(|(y, s)| y * s).sum()
}

/// The gradients of the objective with respect to `x` and `w`, by reverse mode.
fn pulled(k: &KernelFn) -> (Vec<f64>, Vec<f64>) {
    let d = reverse(k, &[0, 1, 2]).expect("reverse");
    let zero = [0.0; THREADS];
    let mut args = [
        buffer(&X),
        buffer(&W),
        buffer(&zero),
        buffer(&zero),
        buffer(&zero),
        buffer(&SEED),
    ];
    run_launch(&d, &mut args).expect("reverse runs");
    (values(&args[3]), values(&args[4]))
}

/// The same gradients by central differences of the original kernel.
fn differenced(k: &KernelFn) -> (Vec<f64>, Vec<f64>) {
    let h = 1e-6;
    let (mut gx, mut gw) = (vec![0.0; THREADS], vec![0.0; THREADS]);
    for i in 0..THREADS {
        let (mut up, mut down) = (X, X);
        up[i] += h;
        down[i] -= h;
        gx[i] = (objective(k, &up, &W) - objective(k, &down, &W)) / (2.0 * h);
        let (mut up, mut down) = (W, W);
        up[i] += h;
        down[i] -= h;
        gw[i] = (objective(k, &X, &up) - objective(k, &X, &down)) / (2.0 * h);
    }
    (gx, gw)
}

fn assert_matches_differences(k: &KernelFn) {
    let ((gx, gw), (fx, fw)) = (pulled(k), differenced(k));
    for (got, want) in gx.iter().chain(&gw).zip(fx.iter().chain(&fw)) {
        assert!(
            (got - want).abs() <= 1e-6 * want.abs().max(1.0),
            "{gx:?} {gw:?} against {fx:?} {fw:?}"
        );
    }
    assert!(
        fx.iter().chain(&fw).any(|v| v.abs() > 0.1),
        "the case does not discriminate"
    );
}

#[test]
fn a_tile_read_by_the_neighbour_has_the_gradient_of_finite_differences() {
    assert_matches_differences(&kernel(neighbour_product()));
}

#[test]
fn a_tile_read_by_every_thread_adds_every_reader_into_one_adjoint_element() {
    assert_matches_differences(&kernel(tiled_dot()));
}

#[test]
fn a_tile_overwritten_after_it_was_read_has_the_gradient_of_finite_differences() {
    assert_matches_differences(&kernel(overwritten_tile()));
}

#[test]
fn a_strided_owner_overwritten_after_a_read_has_the_gradient_of_finite_differences() {
    assert_matches_differences(&sized(strided_overwritten_tile(), 2 * THREADS as u32));
}

fn refusal(k: &KernelFn) -> String {
    match reverse(k, &[0, 1, 2]) {
        Err(AutodiffError::Unsupported(what)) => what,
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn a_tile_loaded_in_the_phase_that_stores_it_is_refused_by_name() {
    let mut body = neighbour_product();
    // Read the tile in the phase that also stores it: a load and a store of one allocation share a phase.
    body.insert(
        3,
        Stmt::Load {
            local: 6,
            place: tile_at(me()),
        },
    );
    let mut k = kernel(body);
    k.locals.push(LocalDecl::scalar(K::F64));
    let what = refusal(&k);
    assert!(what.contains("`tile`") && what.contains("phase"), "{what}");
}

#[test]
fn a_store_at_another_index_is_refused_by_name() {
    let mut body = neighbour_product();
    body[2] = Stmt::Store {
        place: tile_at(word(0)),
        value: mul(E::Local(0), E::Local(1)),
    };
    let what = refusal(&kernel(body));
    assert!(
        what.contains("`tile`") && what.contains("threadIdx.x"),
        "{what}"
    );
}

/// The store of `neighbour_product` at `index`, which must be refused by name.
fn refused_owner(index: E) {
    let mut body = neighbour_product();
    body[2] = Stmt::Store {
        place: tile_at(index),
        value: mul(E::Local(0), E::Local(1)),
    };
    let what = refusal(&kernel(body));
    assert!(
        what.contains("`tile`") && what.contains("threadIdx.x"),
        "{what}"
    );
}

#[test]
fn an_owner_index_that_two_threads_share_is_refused_by_name() {
    // `threadIdx.x & 1` names element 0 for threads 0 and 2: a race between two stores.
    refused_owner(E::Binary(
        BinaryOp::BitAnd,
        Box::new(me()),
        Box::new(word(1)),
    ));
}

#[test]
fn an_owner_index_times_zero_is_refused_by_name() {
    refused_owner(mul(me(), word(0)));
}

#[test]
fn an_owner_index_that_is_not_affine_is_refused_by_name() {
    refused_owner(add(me(), me()));
}

#[test]
fn a_barrier_in_a_branch_is_refused() {
    let body = vec![Stmt::If {
        cond: E::Const(1.0),
        then: Block(vec![Stmt::barrier(Scope::Block)]),
        els: Block(Vec::new()),
    }];
    assert!(refusal(&kernel(body)).contains("Barrier"));
}
