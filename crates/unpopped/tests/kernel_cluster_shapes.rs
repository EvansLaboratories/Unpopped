// SPDX-License-Identifier: MIT OR Apache-2.0
//! **One kernel under the cluster shape the launch picks** (union row CUTLASS 58: preferred, fallback and dynamic cluster
//! shapes). The kernel reads `%cluster_nctaid` instead of assuming a size: each block publishes a partial, a `Cluster`
//! barrier orders them, and each block sums the partials of its own cluster. The host's part is only the choice of shape: a
//! preferred shape that does not divide the grid is refused, and the fallback runs.
//!
//! The expected sums are worked from the partials `1, 2, 3, ..` by hand. A kernel that assumes clusters of 2 fails by value.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;

fn c(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}
fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn exec(id: ExecId) -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(id)),
        CastSpec {
            to: I32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}
fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

/// Add the partials of the blocks `local 1 .. local 1 + local 0` into local 4.
fn sum_cluster() -> Stmt {
    let step = vec![
        Stmt::Load {
            local: 3,
            place: at(0, add(l(1), l(2))),
        },
        Stmt::Assign {
            local: 4,
            value: add(l(4), l(3)),
        },
    ];
    Stmt::For {
        unroll: Unroll::None,
        local: 2,
        start: c(0),
        end: l(0),
        step: c(1),
        body: Block(step),
    }
}

/// `out[b] = ` the sum of `part` over the cluster of block `b`, one thread per block. `assumed` replaces the cluster size
/// the kernel reads (the mutant). Locals: 0 the size, 1 the cluster's first block, 2 the loop index, 3 a partial, 4 the sum.
fn cluster_sum(shape: LaunchShape, assumed: Option<i64>) -> KernelFn {
    let block = exec(ExecId::BlockIdx(0));
    let size = assumed.map_or_else(|| exec(ExecId::ClusterDim(0)), c);
    let first = ScalarExpr::Mul(
        Box::new(ScalarExpr::Div(Box::new(block.clone()), Box::new(l(0)))),
        Box::new(l(0)),
    );
    let body = vec![
        Stmt::Store {
            place: at(0, block.clone()),
            value: add(block.clone(), c(1)),
        },
        Stmt::barrier(Scope::Cluster),
        Stmt::Let {
            local: 0,
            init: size,
        },
        Stmt::Let {
            local: 1,
            init: first,
        },
        Stmt::Let {
            local: 4,
            init: c(0),
        },
        sum_cluster(),
        Stmt::Store {
            place: at(1, block),
            value: l(4),
        },
    ];
    let params = ["part", "out"]
        .map(|n| Param::buffer(n, I32, BufferRole::ReadWrite, Some(1)))
        .to_vec();
    let locals = [I32; 5].map(LocalDecl::scalar).to_vec();
    KernelFn::new("cluster_sum", I32, params, locals, Block(body)).with_launch(shape)
}

fn shape(grid: u32, cluster: u32) -> LaunchShape {
    LaunchShape::new([1, 1, 1], [grid, 1, 1]).with_cluster([cluster, 1, 1])
}

/// `out` after a launch, or why the launch was refused.
fn run(k: &KernelFn, grid: u32) -> Result<Vec<i32>, String> {
    check_kernel(k).map_err(|e| format!("{e:?}"))?;
    let zeros = || {
        KernelArg::Buffer(TypedBuffer::new(
            I32,
            vec![i64::from(grid)],
            vec![1],
            vec![0; 4 * grid as usize],
        ))
    };
    let mut args = vec![zeros(), zeros()];
    run_launch(k, &mut args).map_err(|e| format!("{e:?}"))?;
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(out
        .bytes
        .chunks(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

#[test]
fn one_kernel_is_right_under_every_cluster_size_that_divides_the_grid() {
    for (size, want) in [
        (1, [1, 2, 3, 4, 5, 6, 7, 8]),
        (2, [3, 3, 7, 7, 11, 11, 15, 15]),
        (4, [10, 10, 10, 10, 26, 26, 26, 26]),
        (8, [36; 8]),
    ] {
        let got = run(&cluster_sum(shape(8, size), None), 8);
        assert_eq!(got, Ok(want.to_vec()), "clusters of {size}");
    }
}

#[test]
fn a_preferred_shape_that_does_not_divide_the_grid_is_refused_and_the_fallback_runs() {
    let preferred = run(&cluster_sum(shape(6, 4), None), 6);
    assert_eq!(preferred, Err("BadLaunch".to_string()));
    let fallback = run(&cluster_sum(shape(6, 2), None), 6);
    assert_eq!(fallback, Ok(vec![3, 3, 7, 7, 11, 11]));
}

#[test]
fn a_kernel_that_assumes_clusters_of_two_fails_by_value() {
    let right = run(&cluster_sum(shape(8, 2), Some(2)), 8);
    assert_eq!(right, Ok(vec![3, 3, 7, 7, 11, 11, 15, 15]), "the control");
    let wrong = run(&cluster_sum(shape(8, 4), Some(2)), 8);
    assert_eq!(wrong, Ok(vec![3, 3, 7, 7, 11, 11, 15, 15]), "not 10 and 26");
}
