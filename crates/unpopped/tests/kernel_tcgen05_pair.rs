// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The two-block `tcgen05.mma`** (`Stmt::Tcgen05MmaPair`, ROADMAP U85): the checker's rules, each with the shape that
//! breaks it beside one that is admitted, and the interpreter's refusal by name. Only an NVIDIA emitter lowers the
//! statement, so there is no result to compare. The shapes are from PTX ISA 9.5 Tables 50 and 65.

use unpopped::effects::effects;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, Tcgen05ATmem,
    Tcgen05BlockScale, Tcgen05CpShape, Tcgen05ScaleKind, check_kernel,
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
                a_tmem: None,
                block_scale: None,
                disable_output_lane: [0; 8],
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

/// `shaped(rows, 16)` with `A` from a tensor-memory allocation of `U32` words.
fn tensor_a(rows: u32) -> KernelFn {
    let mut k = shaped(rows, 16);
    k.allocs
        .push(decl("at", MemorySpace::Tensor, ElementKind::U32, 128 * 8));
    let Stmt::Tcgen05MmaPair { a, a_tmem, .. } = statement(&mut k) else {
        panic!("the product");
    };
    *a = at(3);
    *a_tmem = Some(Tcgen05ATmem {
        alloc: 3,
        col: u(0),
    });
    k
}

#[test]
fn a_comes_from_tensor_memory_at_m_256_only() {
    assert_eq!(check_kernel(&tensor_a(256)), Ok(()));
    assert_eq!(
        refusal(&tensor_a(128)),
        "a tensor-memory A in a two-block product with an m other than 256 (where A sits is not stated)"
    );
    // the one-block rules still apply to each block's share
    let mut k = tensor_a(256);
    k.allocs[3].elem = ElementKind::F32;
    assert_eq!(
        refusal(&k),
        "a tensor-memory A in an allocation that is not U32 words"
    );
}

/// A block-scaled product of `rows x 16` over `input` operands with the kind's scale factors in allocations 3 and 4.
fn scaled(rows: u32, input: ElementKind, kind: Tcgen05ScaleKind, scale_k: u32) -> KernelFn {
    use ElementKind::{F8E8M0, U8, U32};
    let mut k = shaped(rows, 16);
    let tile = if input == ElementKind::F4E2M1 {
        U8
    } else {
        input
    };
    k.allocs[0].elem = tile;
    k.allocs[1].elem = tile;
    for name in ["sfa", "sfb"] {
        k.allocs.push(decl(name, MemorySpace::Tensor, U32, 128 * 8));
    }
    let Stmt::Tcgen05MmaPair {
        ab, block_scale, ..
    } = statement(&mut k)
    else {
        panic!("the product");
    };
    *ab = input;
    *block_scale = Some(Tcgen05BlockScale {
        kind,
        vec: if kind == Tcgen05ScaleKind::Mxf8f6f4 {
            1
        } else {
            scale_k / 32
        },
        scale_ty: F8E8M0,
        sfa: 3,
        sfa_col: u(0),
        sfa_id: 0,
        sfb: 4,
        sfb_col: u(0),
        sfb_id: 0,
        k: scale_k,
        sfa_128_lane: false,
    });
    k
}

#[test]
fn block_scaling_takes_the_two_block_shapes_of_the_table() {
    use ElementKind::{F4E2M1, Fp8E4M3FN};
    use Tcgen05ScaleKind::{Mxf4, Mxf4Nvf4, Mxf8f6f4};
    for rows in [128, 256] {
        assert_eq!(
            check_kernel(&scaled(rows, Fp8E4M3FN, Mxf8f6f4, 32)),
            Ok(()),
            "m {rows}"
        );
        for kind in [Mxf4, Mxf4Nvf4] {
            assert_eq!(
                check_kernel(&scaled(rows, F4E2M1, kind, 64)),
                Ok(()),
                "m {rows} {kind:?}"
            );
        }
    }
    for scale_k in [96, 128] {
        assert_eq!(check_kernel(&scaled(256, F4E2M1, Mxf4, scale_k)), Ok(()));
        assert_eq!(
            refusal(&scaled(128, F4E2M1, Mxf4, scale_k)),
            "a two-block block-scaled K of 96 or 128 with an m other than 256"
        );
    }
    // the one-block rules: `.kind::mxf8f6f4` is `K = 32`
    assert!(
        refusal(&scaled(256, Fp8E4M3FN, Mxf8f6f4, 64))
            .starts_with("a K the block-scaled kind does not take")
    );
}

#[test]
fn a_block_scaled_product_takes_no_tensor_memory_a_and_reads_its_factors() {
    let scaled_k = scaled(256, ElementKind::Fp8E4M3FN, Tcgen05ScaleKind::Mxf8f6f4, 32);
    let mut both = scaled_k.clone();
    let Stmt::Tcgen05MmaPair { a_tmem, .. } = statement(&mut both) else {
        panic!("the product");
    };
    *a_tmem = Some(Tcgen05ATmem {
        alloc: 3,
        col: u(0),
    });
    assert_eq!(
        refusal(&both),
        "a tensor-memory A in a block-scaled product"
    );
    let plain = shaped(256, 16);
    assert_ne!(effects(&scaled_k), effects(&plain), "the factors are read");
}

#[test]
fn the_two_block_copy_takes_every_shape() {
    use Tcgen05CpShape as S;
    for shape in [
        S::L128B256,
        S::L128B128,
        S::L4B256,
        S::L64B128Pairs02And13,
        S::L64B128Pairs01And23,
        S::L32B128Warpx4,
    ] {
        let mut k = roomy();
        *statement(&mut k) = Stmt::Tcgen05Cp {
            shape,
            unpack: None,
            src: at(0),
            layout: OperandLayout::Canonical {
                major: Major::K,
                swizzle: Swizzle::None,
                lbo: Some(128),
                sbo: 256,
            },
            d: 2,
            d_col: u(0),
            two_block: true,
        };
        assert_eq!(check_kernel(&k), Ok(()), "{shape:?}");
    }
}

/// Set the pair's `disable-output-lane` vector.
fn masked(mut k: KernelFn, mask: [u32; 8]) -> KernelFn {
    let Stmt::Tcgen05MmaPair {
        disable_output_lane,
        ..
    } = statement(&mut k)
    else {
        panic!("the product");
    };
    *disable_output_lane = mask;
    k
}

/// One set bit in each of the eight words in turn, so no word is ignored by a rule below.
fn one_bit_masks() -> impl Iterator<Item = [u32; 8]> {
    (0..8).map(|word| {
        let mut mask = [0; 8];
        mask[word] = 1 << word;
        mask
    })
}

#[test]
fn an_output_lane_mask_is_admitted() {
    for mask in one_bit_masks().chain([[u32::MAX; 8]]) {
        assert_eq!(check_kernel(&masked(smallest(), mask)), Ok(()), "{mask:?}");
    }
}

#[test]
fn an_output_lane_mask_is_not_block_scaled() {
    let k = scaled(128, ElementKind::Fp8E4M3FN, Tcgen05ScaleKind::Mxf8f6f4, 32);
    assert_eq!(check_kernel(&k), Ok(()), "the control passes");
    for mask in one_bit_masks() {
        assert_eq!(
            refusal(&masked(k.clone(), mask)),
            "a block-scaled product with a disable-output-lane mask"
        );
    }
}

#[test]
fn an_output_lane_mask_shares_no_kernel_with_a_shift() {
    let shift = Stmt::Tcgen05Shift {
        d: 2,
        lane: u(0),
        col: u(0),
        two_block: true,
    };
    let mut beside = smallest();
    beside.body.0.push(shift.clone());
    // nested, so the search is not only of the top of the body
    let mut nested = smallest();
    let Some(Stmt::If { cond, .. }) = nested.body.0.last().cloned() else {
        panic!("the product is inside thread 0's `if`");
    };
    nested.body.0.insert(
        0,
        Stmt::If {
            cond,
            then: Block(vec![]),
            els: Block(vec![shift]),
        },
    );
    // `statement` reads the last `if`, which is still the product's
    assert_eq!(
        check_kernel(&nested),
        Ok(()),
        "no mask, so the shift may stay"
    );
    for mask in one_bit_masks() {
        assert_eq!(
            refusal(&masked(nested.clone(), mask)),
            "a two-block disable-output-lane mask in a kernel that holds a tcgen05.shift"
        );
    }
    assert_eq!(
        check_kernel(&beside),
        Ok(()),
        "no mask, so the shift may stay"
    );
    // the shift is now the last statement, so the mask is set through the `if` before it
    let Some(Stmt::If { then, .. }) = beside.body.0.iter_mut().rev().nth(1) else {
        panic!("the product is before the shift");
    };
    let Stmt::Tcgen05MmaPair {
        disable_output_lane,
        ..
    } = &mut then.0[0]
    else {
        panic!("the product");
    };
    disable_output_lane[7] = 1;
    assert_eq!(
        refusal(&beside),
        "a two-block disable-output-lane mask in a kernel that holds a tcgen05.shift"
    );
}
