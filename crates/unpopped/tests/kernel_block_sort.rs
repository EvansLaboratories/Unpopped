// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A comparison sort of one value per thread** (union row CUDA 35, block sort): `CollectiveKind::Sort`.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{ScalarExpr, SortOrder};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, I64};

const N: usize = 64;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn kernel(elem: ElementKind, order: SortOrder, scope: Scope) -> KernelFn {
    let at = |buffer| Place::Logical {
        buffer,
        coords: vec![tid()],
    };
    KernelFn::new(
        "block_sort",
        elem,
        vec![
            Param::buffer("input", elem, BufferRole::Read, Some(1)),
            Param::buffer("out", elem, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(elem); 2],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Collective {
                kind: CollectiveKind::Sort { order },
                value: ScalarExpr::Local(0),
                result: 1,
                scope,
            },
            Stmt::Store {
                place: at(1),
                value: ScalarExpr::Local(1),
            },
        ]),
    )
    .with_launch(LaunchShape::new([N as u32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

fn run(k: &KernelFn, elem: ElementKind, input: Vec<u8>) -> Vec<u8> {
    let buffer = |bytes| TypedBuffer::new(elem, vec![N as i64], vec![1], bytes);
    let out = vec![0; input.len()];
    let mut args = [
        KernelArg::Buffer(buffer(input)),
        KernelArg::Buffer(buffer(out)),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes.clone()
}

/// Distinct in the low bits, past `f64` precision.
fn ints() -> Vec<i64> {
    (0..N as i64)
        .map(|i| (1 << 60) + (i * 37) % N as i64 - 20 * (i % 2))
        .collect()
}

#[test]
fn a_block_sorts_integers_exactly_in_both_orders() {
    let bytes = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    for order in [SortOrder::Asc, SortOrder::Desc] {
        let mut want = ints();
        want.sort_unstable();
        if order == SortOrder::Desc {
            want.reverse();
        }
        let k = kernel(I64, order, Scope::Block);
        assert_eq!(run(&k, I64, bytes(&ints())), bytes(&want), "{order:?}");
    }
}

#[test]
fn a_subgroup_sorts_its_own_lanes_stably_with_nan_greatest() {
    let input: Vec<f32> = (0..N)
        .map(|i| match i % 8 {
            0 => f32::NAN,
            1 => 0.0,
            2 => -0.0,
            r => r as f32 - 5.0,
        })
        .collect();
    let bytes: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let got = run(
        &kernel(F32, SortOrder::Asc, Scope::Subgroup),
        F32,
        bytes.clone(),
    );
    let mut want: Vec<f32> = input.clone();
    for lanes in want.chunks_mut(32) {
        // stable, and `-0.0 == 0.0`
        lanes.sort_by(|a, b| {
            a.partial_cmp(b)
                .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
        });
    }
    let want: Vec<u8> = want.iter().flat_map(|x| x.to_le_bytes()).collect();
    assert_eq!(got, want);
}

#[test]
fn a_masked_sort_is_refused() {
    let mut k = kernel(F32, SortOrder::Asc, Scope::Block);
    k.body.0[1] = Stmt::MaskedCollective {
        kind: CollectiveKind::Sort {
            order: SortOrder::Asc,
        },
        value: ScalarExpr::Local(0),
        result: 1,
        members: ScalarExpr::ConstInt(3, ElementKind::U32),
    };
    let err = check_kernel(&k).expect_err("refused");
    assert!(
        format!("{err:?}").contains("masked collective other than"),
        "{err:?}"
    );
}
