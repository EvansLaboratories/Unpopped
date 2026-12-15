//! Every later spelling of a tensor-memory access and the one-bit `wgmma` are refused by name on the serial C emitter
//! (NVIDIA only), each with a control that lowers. They are fields of statements this emitter already refuses, so
//! this guards that the refusal stays keyed on the statement and not on its default fields.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelFn, OperandLayout, Param, Place, Stmt, Tcgen05Reduce, TmemShape,
};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

fn kernel(body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "forms",
        ElementKind::F32,
        vec![Param::buffer(
            "out",
            ElementKind::F32,
            BufferRole::ReadWrite,
            Some(1),
        )],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        AllocDecl::new(
            "t",
            MemorySpace::Shared,
            ElementKind::U32,
            Extent::Static(32),
        ),
        AllocDecl::new(
            "r",
            MemorySpace::Private,
            ElementKind::U32,
            Extent::Static(8),
        ),
        AllocDecl::new(
            "a",
            MemorySpace::Shared,
            ElementKind::U32,
            Extent::Static(64),
        ),
        AllocDecl::new(
            "b",
            MemorySpace::Shared,
            ElementKind::U32,
            Extent::Static(64),
        ),
        AllocDecl::new(
            "d",
            MemorySpace::Private,
            ElementKind::I32,
            Extent::Static(4),
        ),
    ];
    k
}

fn col() -> ScalarExpr {
    ScalarExpr::ConstInt(0, ElementKind::U32)
}

fn ld(shape: TmemShape, pack: bool, red: Option<Tcgen05Reduce>) -> Stmt {
    Stmt::Tcgen05Ld {
        src: 0,
        col: col(),
        count: 1,
        dst: 1,
        shape,
        pack,
        red,
        compress: None,
    }
}

fn st(shape: TmemShape, pack: bool) -> Stmt {
    Stmt::Tcgen05St {
        dst: 0,
        col: col(),
        count: 1,
        src: 1,
        shape,
        pack,
    }
}

fn b1_wgmma() -> Stmt {
    let tile = |alloc| Place::Alloc {
        alloc,
        index: col(),
    };
    Stmt::Wgmma {
        n: 8,
        ab: ElementKind::U32,
        acc: ElementKind::I32,
        a: tile(2),
        b: tile(3),
        d: 4,
        scale_d: col(),
        a_layout: OperandLayout::RowMajor,
        b_layout: OperandLayout::RowMajor,
        a_regs: None,
        b_ty: None,
        satfinite: false,
    }
}

fn refused(stmt: Stmt, name: &str) {
    let err = CpuC.lower_kernel(&kernel(vec![stmt])).expect_err(name);
    assert!(
        format!("{err:?}")
            .to_lowercase()
            .contains(&name.to_lowercase()),
        "{name}: the refusal names it: {err:?}"
    );
}

#[test]
fn the_sixteen_lane_shapes_are_refused_by_name() {
    refused(
        ld(TmemShape::L16B64 { upper: true }, false, None),
        "tcgen05",
    );
    refused(
        ld(TmemShape::L16B256 { upper: false }, false, None),
        "tcgen05",
    );
    let split = TmemShape::L16B32X2 {
        upper: false,
        split_lanes: 16,
        split_cols: 0,
    };
    refused(ld(split, false, None), "tcgen05");
    refused(st(TmemShape::L16B128 { upper: true }, false), "tcgen05");
}

#[test]
fn pack_unpack_and_the_reducing_load_are_refused_by_name() {
    refused(ld(TmemShape::L32B32, true, None), "tcgen05");
    refused(st(TmemShape::L32B32, true), "tcgen05");
    let red = Tcgen05Reduce {
        max: true,
        abs: true,
        nan: true,
        dst: 1,
    };
    refused(ld(TmemShape::L32B32, false, Some(red)), "tcgen05");
}

#[test]
fn the_waits_and_the_one_bit_wgmma_are_refused_by_name() {
    refused(Stmt::Tcgen05WaitLd, "tcgen05");
    refused(Stmt::Tcgen05WaitSt, "tcgen05");
    refused(b1_wgmma(), "wgmma");
}

#[test]
fn the_control_without_them_lowers() {
    assert!(CpuC.lower_kernel(&kernel(vec![])).is_ok());
}
