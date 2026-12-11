// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Four-row tensor-map copies** (`Stmt::GatherTensor`, `Stmt::ScatterTensor`, ROADMAP U103): the checker's rules, each
//! with the form that breaks it beside one that is admitted, the effects, and the interpreter's refusal by name. Only an
//! NVIDIA emitter lowers the statements, so there is no result to compare.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U32, U64};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn at(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

fn global(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

fn rows() -> [ScalarExpr; 4] {
    [u(0), u(3), u(1), u(7)]
}

fn gather(dst: Place, src: u32, map: Place, bar: Place) -> Stmt {
    Stmt::GatherTensor {
        dst,
        src,
        map,
        col: u(0),
        rows: rows(),
        bar,
    }
}

fn scatter(dst: u32, src: Place) -> Stmt {
    Stmt::ScatterTensor {
        dst,
        map: global(1),
        col: u(0),
        rows: rows(),
        src,
    }
}

/// Buffers: the tensor (0, `F32`), its map (1, `U64`), a 32-bit buffer (2), an output (3, `U64`). Allocations: a tile
/// (0), a barrier (1), a private array (2), a `U32` shared array (3).
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let buffer = |name, elem, role| Param::buffer(name, elem, role, Some(1));
    let decl = |name, space, elem: ElementKind, len| {
        AllocDecl::new(name, space, elem, Extent::Static(len))
    };
    KernelFn::new(
        "gather_scatter",
        F32,
        vec![
            buffer("src", F32, BufferRole::Read),
            buffer("map", U64, BufferRole::Read),
            buffer("narrow", U32, BufferRole::Read),
            buffer("out", U64, BufferRole::Write),
        ],
        vec![],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![
        decl("tile", MemorySpace::Shared, F32, 16),
        decl("bar", MemorySpace::Shared, U64, 1),
        decl("private", MemorySpace::Private, F32, 16),
        decl("words", MemorySpace::Shared, U32, 16),
    ])
}

fn checked(s: Stmt) -> Result<(), KernelError> {
    check_kernel(&kernel(vec![s]))
}

fn good() -> Stmt {
    gather(at(0), 0, global(1), at(1))
}

#[test]
fn each_wrong_gather_operand_is_refused() {
    assert_eq!(checked(good()), Ok(()), "the control");
    let wrong = [
        ("a private destination", gather(at(2), 0, global(1), at(1))),
        ("another element type", gather(at(3), 0, global(1), at(1))),
        ("a shared map", gather(at(0), 0, at(1), at(1))),
        ("a 32-bit map", gather(at(0), 0, global(2), at(1))),
        ("a write-only map", gather(at(0), 0, global(3), at(1))),
        ("a write-only tensor", gather(at(0), 3, global(1), at(1))),
        ("no such tensor", gather(at(0), 9, global(1), at(1))),
        ("a 32-bit barrier", gather(at(0), 0, global(1), at(3))),
    ];
    for (what, s) in wrong {
        assert!(checked(s).is_err(), "{what} is admitted");
    }
}

#[test]
fn a_float_column_or_row_is_refused_in_either_statement() {
    let float = || ScalarExpr::Const(0.0);
    for slot in 0..5 {
        let with = |mut st: Stmt| {
            let (Stmt::GatherTensor { col, rows, .. } | Stmt::ScatterTensor { col, rows, .. }) =
                &mut st
            else {
                unreachable!()
            };
            if slot == 0 {
                *col = float();
            } else {
                rows[slot - 1] = float();
            }
            st
        };
        for st in [good(), scatter(3, at(1))] {
            assert!(
                matches!(
                    checked(with(st)),
                    Err(KernelError::BulkCopyUnsupported { .. })
                ),
                "slot {slot}"
            );
        }
    }
}

#[test]
fn each_wrong_scatter_operand_is_refused() {
    // buffer 3 is the writable `U64` one, so the barrier array (1) is the matching source
    assert_eq!(checked(scatter(3, at(1))), Ok(()), "the control");
    let wrong = [
        ("a read-only tensor", scatter(0, at(0))),
        ("another element type", scatter(3, at(0))),
        ("a global source", scatter(3, global(1))),
        ("no such tensor", scatter(9, at(1))),
    ];
    for (what, s) in wrong {
        assert!(checked(s).is_err(), "{what} is admitted");
    }
}

#[test]
fn the_gather_reads_the_tensor_and_the_map_and_writes_the_tile() {
    let e = effects(&kernel(vec![good()]));
    assert!(e.reads.contains(&Storage::Buffer(0)), "the tensor");
    assert!(e.reads.contains(&Storage::Buffer(1)), "the map");
    assert!(e.writes.contains(&Storage::Alloc(0)), "the tile");
    assert!(e.writes.contains(&Storage::Alloc(1)), "the barrier");
    assert!(e.ordering, "it completes on a barrier");
}

#[test]
fn the_scatter_writes_the_tensor_and_reads_the_map_and_the_tile() {
    let e = effects(&kernel(vec![scatter(3, at(1))]));
    assert!(e.writes.contains(&Storage::Buffer(3)), "the tensor");
    assert!(e.reads.contains(&Storage::Buffer(1)), "the map");
    assert!(e.reads.contains(&Storage::Alloc(1)), "the tile");
    // the control: a plain scatter is no atomic update
    assert!(!e.atomics.contains(&Storage::Buffer(3)));
}

#[test]
fn the_interpreter_refuses_both_by_name() {
    for (s, name) in [
        (good(), "GatherTensor"),
        (scatter(3, at(1)), "ScatterTensor"),
    ] {
        let k = kernel(vec![s]);
        assert_eq!(check_kernel(&k), Ok(()));
        let mut args: Vec<KernelArg> = [F32, U64, U32, U64]
            .into_iter()
            .map(|elem| {
                let bytes = vec![0; 16 * if elem == U64 { 8 } else { 4 }];
                KernelArg::Buffer(TypedBuffer::new(elem, vec![16], vec![1], bytes))
            })
            .collect();
        match run_launch(&k, &mut args) {
            Err(KernelTrap::Unsupported(why)) => assert!(why.starts_with(name), "{why}"),
            other => panic!("{name} ran: {other:?}"),
        }
    }
}
