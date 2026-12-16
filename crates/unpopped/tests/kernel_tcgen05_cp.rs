// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`tcgen05.cp`** (`Stmt::Tcgen05Cp`, ROADMAP U86): the checker's rules, each with the form that breaks it beside one
//! that is admitted, and the interpreter's refusal by name. Only an NVIDIA emitter lowers the statement, so there is no
//! result to compare.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle, Tcgen05CpShape,
    Tcgen05CpUnpack, check_kernel,
};
use unpopped::oracle::kernel_eval::KernelTrap;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U32};

const ALL_SHAPES: [Tcgen05CpShape; 6] = [
    Tcgen05CpShape::L128B256,
    Tcgen05CpShape::L128B128,
    Tcgen05CpShape::L4B256,
    Tcgen05CpShape::L64B128Pairs02And13,
    Tcgen05CpShape::L64B128Pairs01And23,
    Tcgen05CpShape::L32B128Warpx4,
];

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn decl(name: &str, space: MemorySpace, elem: ElementKind, len: u32) -> AllocDecl {
    AllocDecl::new(name, space, elem, Extent::Static(len))
}

fn layout() -> OperandLayout {
    OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo: Some(16),
        sbo: 128,
    }
}

fn copy(shape: Tcgen05CpShape, two_block: bool) -> Stmt {
    Stmt::Tcgen05Cp {
        shape,
        unpack: None,
        src: Place::Alloc {
            alloc: 0,
            index: u(0),
        },
        layout: layout(),
        d: 1,
        d_col: u(0),
        two_block,
    }
}

/// `body` run by thread 0, over a `Shared` source (0) and 32 columns of tensor memory (1), with two-block clusters.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let thread0 = ScalarExpr::Binary(
        BinaryOp::CmpEq,
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        Box::new(u(0)),
    );
    KernelFn::new(
        "cp",
        F32,
        vec![],
        vec![],
        Block(vec![Stmt::If {
            cond: thread0,
            then: Block(body),
            els: Block(vec![]),
        }]),
    )
    .with_launch(
        LaunchShape::new([128, 1, 1], [2, 1, 1])
            .with_subgroup(32, 32)
            .with_cluster([2, 1, 1]),
    )
    .with_allocs(vec![
        decl("source", MemorySpace::Shared, F32, 512),
        decl("tmem", MemorySpace::Tensor, F32, 128 * 32),
    ])
}

/// One copy, changed by `edit`.
fn edited(edit: impl FnOnce(&mut Stmt)) -> KernelFn {
    let mut st = copy(Tcgen05CpShape::L128B128, false);
    edit(&mut st);
    kernel(vec![st])
}

fn refusal(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::Tcgen05Unsupported { what }) => what,
        other => panic!("want a tcgen05 refusal, got {other:?}"),
    }
}

#[test]
fn every_shape_is_admitted_with_one_block_and_with_two() {
    for shape in ALL_SHAPES {
        for two_block in [false, true] {
            assert_eq!(
                check_kernel(&kernel(vec![copy(shape, two_block)])),
                Ok(()),
                "{shape:?} two_block {two_block}"
            );
        }
    }
}

#[test]
fn both_decompressions_are_admitted() {
    for from in [Tcgen05CpUnpack::From4Bit, Tcgen05CpUnpack::From6Bit] {
        let k = edited(|st| {
            let Stmt::Tcgen05Cp { unpack, .. } = st else {
                panic!("a copy");
            };
            *unpack = Some(from);
        });
        assert_eq!(check_kernel(&k), Ok(()), "{from:?}");
    }
}

/// A 256-bit shape fills 8 columns and a 128-bit one 4: an allocation of 4 columns takes only the second.
#[test]
fn the_destination_must_have_the_columns_the_shape_fills() {
    for shape in ALL_SHAPES {
        let mut k = kernel(vec![copy(shape, false)]);
        k.allocs[1].extent = Extent::Static(128 * 4);
        if shape.columns() == 4 {
            assert_eq!(check_kernel(&k), Ok(()), "{shape:?}");
        } else {
            assert!(refusal(&k).contains("fewer columns"), "{shape:?}");
        }
    }
}

#[test]
fn the_destination_is_tensor_memory() {
    let k = edited(|st| {
        let Stmt::Tcgen05Cp { d, .. } = st else {
            panic!("a copy");
        };
        *d = 0;
    });
    assert!(refusal(&k).contains("not a Tensor allocation"));
}

#[test]
fn the_source_is_shared_memory() {
    let k = edited(|st| {
        let Stmt::Tcgen05Cp { src, .. } = st else {
            panic!("a copy");
        };
        *src = Place::Alloc {
            alloc: 1,
            index: u(0),
        };
    });
    assert!(check_kernel(&k).is_err());
}

#[test]
fn the_layout_is_one_a_descriptor_can_name() {
    let with = |new: OperandLayout| {
        edited(|st| {
            let Stmt::Tcgen05Cp { layout, .. } = st else {
                panic!("a copy");
            };
            *layout = new;
        })
    };
    assert!(refusal(&with(OperandLayout::RowMajor)).contains("RowMajor"));
    let odd = OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo: Some(16),
        sbo: 100,
    };
    assert!(refusal(&with(odd)).contains("multiple of 16"));
}

#[test]
fn two_blocks_need_an_even_cluster_and_one_block_does_not() {
    for two_block in [false, true] {
        let mut k = kernel(vec![copy(Tcgen05CpShape::L128B128, two_block)]);
        let launch = k.launch.as_mut().expect("a launch");
        launch.cluster = None;
        if two_block {
            assert!(refusal(&k).contains("even number"));
        } else {
            assert_eq!(check_kernel(&k), Ok(()));
        }
    }
}

/// PTX: every `tcgen05` instruction of a kernel takes the same `.cta_group`.
#[test]
fn the_cta_group_of_two_copies_must_agree() {
    let shape = Tcgen05CpShape::L128B128;
    for (first, second) in [(false, true), (true, false)] {
        let k = kernel(vec![copy(shape, first), copy(shape, second)]);
        assert!(refusal(&k).contains("same cta_group"), "{first} {second}");
    }
}

/// The interpreter models the two unicast shapes (`kernel_tcgen05_cp_meaning.rs`); the others it refuses by name.
#[test]
fn the_interpreter_refuses_the_other_forms_by_name() {
    for shape in [
        Tcgen05CpShape::L4B256,
        Tcgen05CpShape::L64B128Pairs02And13,
        Tcgen05CpShape::L64B128Pairs01And23,
        Tcgen05CpShape::L32B128Warpx4,
    ] {
        match run_launch(&kernel(vec![copy(shape, false)]), &mut []) {
            Err(KernelTrap::Unsupported(why)) => assert!(why.contains("tcgen05.cp"), "{why}"),
            other => panic!("want a refusal by name, got {other:?}"),
        }
    }
}
