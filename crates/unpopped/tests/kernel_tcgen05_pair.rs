// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The two-block `tcgen05.mma`** (`Stmt::Tcgen05MmaPair`, ROADMAP U85): the checker's rules, each with the shape that
//! breaks it beside one that is admitted, and the interpreter's refusal by name. Only an NVIDIA emitter lowers the
//! statement, so there is no result to compare. The shapes are from PTX ISA 9.5 Tables 50 and 65.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, check_kernel,
};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, ElementKind::U32)
}

fn at(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

/// The two-block product at `rows x cols` inside thread 0's `if`, over `allocs` (`A`, `B`, tensor memory), in a launch
/// of 128 threads and two-block clusters.
fn product(rows: u32, cols: u32, input: ElementKind, allocs: Vec<AllocDecl>) -> KernelFn {
    let thread0 = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        Box::new(u(0)),
    );
    KernelFn::new(
        "pair",
        ElementKind::F32,
        vec![],
        vec![],
        Block(vec![Stmt::If {
            cond: thread0,
            then: Block(vec![Stmt::Tcgen05MmaPair {
                n: cols,
                m: rows,
                ab: input,
                b_ty: None,
                acc: ElementKind::F32,
                a: at(0),
                b: at(1),
                d: 2,
                d_col: u(0),
                scale_d: u(0),
                a_layout: OperandLayout::RowMajor,
                b_layout: OperandLayout::RowMajor,
                negate_a: false,
                negate_b: false,
            }]),
            els: Block(vec![]),
        }]),
    )
    .with_launch(
        LaunchShape::new([128, 1, 1], [2, 1, 1])
            .with_subgroup(32, 32)
            .with_cluster([2, 1, 1]),
    )
    .with_allocs(allocs)
}

fn decl(name: &str, space: MemorySpace, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, space, elem, Extent::Static(len))
}

/// The smallest shape with tiles exactly big enough for one block's share: 64 rows of `A`, 8 columns of `B`.
fn smallest() -> KernelFn {
    use ElementKind::{Bf16, F32};
    product(
        128,
        16,
        Bf16,
        vec![
            decl("a", MemorySpace::Shared, Bf16, 64 * 16),
            decl("b", MemorySpace::Shared, Bf16, 8 * 16),
            decl("tmem", MemorySpace::Tensor, F32, 128 * 8),
        ],
    )
}

/// Room in both tiles for the largest shape, so a refusal is about the shape and not the space.
fn roomy() -> KernelFn {
    use ElementKind::{Bf16, F32};
    product(
        128,
        16,
        Bf16,
        vec![
            decl("a", MemorySpace::Shared, Bf16, 128 * 32),
            decl("b", MemorySpace::Shared, Bf16, 128 * 32),
            decl("tmem", MemorySpace::Tensor, F32, 128 * 256),
        ],
    )
}

/// The statement inside thread 0's `if`.
fn statement(k: &mut KernelFn) -> &mut Stmt {
    let Some(Stmt::If { then, .. }) = k.body.0.last_mut() else {
        panic!("the product is inside thread 0's `if`");
    };
    &mut then.0[0]
}

fn shaped(rows: u32, cols: u32) -> KernelFn {
    let mut k = roomy();
    let Stmt::Tcgen05MmaPair { m, n, .. } = statement(&mut k) else {
        panic!("the product");
    };
    (*m, *n) = (rows, cols);
    k
}

fn typed(input: ElementKind, accumulator: ElementKind, cell: ElementKind, cols: u32) -> KernelFn {
    let mut k = shaped(128, cols);
    k.allocs[0].elem = input;
    k.allocs[1].elem = input;
    k.allocs[2].elem = cell;
    let Stmt::Tcgen05MmaPair { ab, acc, .. } = statement(&mut k) else {
        panic!("the product");
    };
    (*ab, *acc) = (input, accumulator);
    k
}

fn refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::Tcgen05Unsupported { what }) => what,
        other => panic!("want a tcgen05 refusal, got {other:?}"),
    }
}

#[test]
fn the_smallest_and_largest_shapes_are_admitted() {
    assert_eq!(check_kernel(&smallest()), Ok(()));
    for (m, n) in [(128, 16), (128, 256), (256, 16), (256, 256)] {
        assert_eq!(check_kernel(&shaped(m, n)), Ok(()), "m {m} n {n}");
    }
}

#[test]
fn m_is_128_or_256() {
    for m in [0, 64, 192, 512] {
        assert!(refusal(&shaped(m, 16)).contains("two-block m"), "m {m}");
    }
}

#[test]
fn n_steps_by_16_up_to_256() {
    for n in [0, 8, 24, 272] {
        assert!(refusal(&shaped(128, n)).contains("multiple of 16"), "n {n}");
    }
}

#[test]
fn integer_inputs_step_n_by_32() {
    use ElementKind::{I8, I32};
    assert_eq!(check_kernel(&typed(I8, I32, I32, 64)), Ok(()));
    for n in [16, 48, 80] {
        assert!(
            refusal(&typed(I8, I32, I32, n)).contains("multiple of 32"),
            "n {n}"
        );
    }
}

/// The one-block operand rules still hold for each block's share.
#[test]
fn the_one_block_operand_rules_apply_to_each_share() {
    use ElementKind::{F32, I32};
    let k = typed(ElementKind::Bf16, I32, I32, 16);
    assert!(refusal(&k).contains("accumulator"));
    assert_eq!(check_kernel(&typed(F32, F32, F32, 16)), Ok(()));
}

/// Each block supplies `m / 2` rows of `A`: an allocation of 64 rows holds a block's share of `m = 128` and not of
/// `m = 256`. A descriptor layout is what the checker sizes against the allocation.
#[test]
fn each_block_needs_room_for_half_of_a_only() {
    let sized = |rows| {
        let mut k = smallest();
        let Stmt::Tcgen05MmaPair { m, a_layout, .. } = statement(&mut k) else {
            panic!("the product");
        };
        *m = rows;
        *a_layout = OperandLayout::Canonical {
            major: Major::K,
            swizzle: Swizzle::None,
            lbo: Some(128),
            sbo: 256,
        };
        k
    };
    assert_eq!(check_kernel(&sized(128)), Ok(()));
    assert!(check_kernel(&sized(256)).is_err());
}

#[test]
fn the_cluster_must_hold_an_even_number_of_blocks() {
    for (cluster, admitted) in [
        (None, false),
        (Some([1, 1, 1]), false),
        (Some([3, 1, 1]), false),
        (Some([2, 1, 1]), true),
        (Some([1, 2, 1]), true),
        (Some([3, 4, 1]), true),
    ] {
        let mut k = smallest();
        let launch = k.launch.as_mut().expect("a launch");
        launch.cluster = cluster;
        launch.grid = cluster.unwrap_or([1, 1, 1]);
        if admitted {
            assert_eq!(check_kernel(&k), Ok(()), "{cluster:?}");
        } else {
            assert!(refusal(&k).contains("even number"), "{cluster:?}");
        }
    }
}

/// PTX: every `tcgen05` instruction of a kernel takes the same `.cta_group`.
#[test]
fn a_one_block_product_cannot_share_the_kernel() {
    let mut k = roomy();
    let single = Stmt::Tcgen05Mma {
        n: 8,
        ab: ElementKind::Bf16,
        acc: ElementKind::F32,
        a: at(0),
        b: at(1),
        d: 2,
        d_col: u(0),
        scale_d: u(0),
        a_layout: OperandLayout::RowMajor,
        b_layout: OperandLayout::RowMajor,
        m: 128,
        d_lane: 0,
        b_ty: None,
        negate_a: false,
        negate_b: false,
        disable_output_lane: [0; 4],
        block_scale: None,
        a_tmem: None,
        collector_a: None,
    };
    // nested one level down, so the search is not only of the top of the body
    let Some(Stmt::If { cond, .. }) = k.body.0.last().cloned() else {
        panic!("the product is inside thread 0's `if`");
    };
    k.body.0.push(Stmt::If {
        cond,
        then: Block(vec![single]),
        els: Block(vec![]),
    });
    assert!(refusal(&k).contains("same cta_group"));
}

#[test]
fn a_transposed_8_bit_b_steps_n_by_32() {
    let transposed = |n| {
        let mut k = typed(
            ElementKind::Fp8E4M3FN,
            ElementKind::F32,
            ElementKind::F32,
            n,
        );
        let Stmt::Tcgen05MmaPair { b_layout, .. } = statement(&mut k) else {
            panic!("the product");
        };
        *b_layout = OperandLayout::Canonical {
            major: Major::MN,
            swizzle: Swizzle::None,
            // each block's share is `n / 2` columns
            lbo: Some(128 * (n / 2 / 16)),
            sbo: 128,
        };
        k
    };
    assert_eq!(check_kernel(&transposed(64)), Ok(()));
    assert!(refusal(&transposed(48)).contains("multiple of 32"));
}

#[test]
fn the_interpreter_refuses_it_by_name() {
    let k = smallest();
    match run_launch(&k, &mut []) {
        Err(KernelTrap::Unsupported(why)) => {
            assert!(why.contains("Tcgen05MmaPair"), "{why}");
        }
        other => panic!("want a refusal by name, got {other:?}"),
    }
}
