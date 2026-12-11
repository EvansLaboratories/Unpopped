// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Stmt::BindlessLoad` and `Stmt::BindlessStore`: the checker and the oracle.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Module, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind::{self, F32, I32, U32};

fn int(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

/// `out[0] = [a, b][handle][1]`, then `[a, b][handle][0] = 7`.
fn kernel(handle: ScalarExpr) -> KernelFn {
    let params = vec![
        Param::buffer("a", F32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("b", F32, BufferRole::ReadWrite, Some(1)),
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
    ];
    let body = vec![
        Stmt::BindlessLoad {
            local: 0,
            table: vec![0, 1],
            handle: handle.clone(),
            coords: vec![int(1)],
            nonuniform: false,
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 2,
                coords: vec![int(0)],
            },
            value: ScalarExpr::Local(0),
        },
        Stmt::BindlessStore {
            table: vec![0, 1],
            handle,
            coords: vec![int(0)],
            value: ScalarExpr::Const(7.0),
            nonuniform: false,
        },
    ];
    KernelFn::new("k", F32, params, vec![LocalDecl::scalar(F32)], Block(body))
}

fn run(handle: i128) -> Result<[Vec<u8>; 3], KernelTrap> {
    let module = Module::new(vec![kernel(int(handle))]);
    let mut args: Vec<KernelArg> = [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]]
        .iter()
        .map(|v| KernelArg::Buffer(TypedBuffer::from_f32(&[2], v)))
        .collect();
    run_module(&module, 0, &mut args)?;
    Ok(std::array::from_fn(|i| {
        let KernelArg::Buffer(b) = &args[i] else {
            unreachable!("a buffer")
        };
        b.bytes.clone()
    }))
}

fn bytes(v: [f32; 2]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn the_handle_selects_the_buffer_read_and_written() {
    assert_eq!(
        run(0).expect("runs"),
        [bytes([7.0, 2.0]), bytes([3.0, 4.0]), bytes([2.0, 0.0])]
    );
    assert_eq!(
        run(1).expect("runs"),
        [bytes([1.0, 2.0]), bytes([7.0, 4.0]), bytes([4.0, 0.0])]
    );
}

#[test]
fn a_handle_past_the_table_traps() {
    assert_eq!(
        run(2).expect_err("no third entry"),
        KernelTrap::BindlessHandle {
            handle: 2,
            entries: 2
        }
    );
}

/// A load through `table`, with `coords` coordinates, from buffers of the given element types and roles.
fn load(
    buffers: &[(ElementKind, BufferRole)],
    table: Vec<u32>,
    handle: ScalarExpr,
    coords: usize,
) -> KernelFn {
    let params = buffers
        .iter()
        .map(|&(elem, role)| Param::buffer("b", elem, role, Some(1)))
        .collect();
    let body = vec![Stmt::BindlessLoad {
        local: 0,
        table,
        handle,
        coords: vec![int(0); coords],
        nonuniform: false,
    }];
    KernelFn::new("k", F32, params, vec![LocalDecl::scalar(F32)], Block(body))
}

#[test]
fn the_checker_refuses_a_malformed_table_or_handle() {
    let read = (F32, BufferRole::Read);
    assert_eq!(check_kernel(&load(&[read], vec![0], int(0), 1)), Ok(()));
    for (what, k) in [
        ("empty", load(&[read], vec![], int(0), 1)),
        ("no such parameter", load(&[read], vec![1], int(0), 1)),
        (
            "two element types",
            load(&[read, (I32, BufferRole::Read)], vec![0, 1], int(0), 1),
        ),
        ("rank", load(&[read], vec![0], int(0), 2)),
        (
            "a signed handle",
            load(&[read], vec![0], ScalarExpr::ConstInt(0, I32), 1),
        ),
        (
            "a write-only entry",
            load(&[read, (F32, BufferRole::Write)], vec![0, 1], int(0), 1),
        ),
    ] {
        assert!(check_kernel(&k).is_err(), "{what}");
    }
}

#[test]
fn a_store_needs_every_entry_writable() {
    let mut k = kernel(int(0));
    k.params[1] = Param::buffer("b", F32, BufferRole::Read, Some(1));
    assert_eq!(
        check_kernel(&k),
        Err(KernelError::WriteToReadOnly { buffer: 1 })
    );
}

/// `t = thread id; load [b0, b1][t]` in one warp.
fn per_lane(nonuniform: bool) -> KernelFn {
    let params = vec![
        Param::buffer("a", F32, BufferRole::Read, Some(1)),
        Param::buffer("b", F32, BufferRole::Read, Some(1)),
    ];
    let body = vec![Stmt::BindlessLoad {
        local: 0,
        table: vec![0, 1],
        handle: ScalarExpr::Exec(unpopped::exec::ExecId::ThreadIdx(0)),
        coords: vec![int(0)],
        nonuniform,
    }];
    KernelFn::new("k", F32, params, vec![LocalDecl::scalar(F32)], Block(body))
        .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
}

#[test]
fn a_handle_that_differs_between_lanes_needs_the_marker() {
    assert_eq!(check_kernel(&per_lane(true)), Ok(()));
    let refused = check_kernel(&per_lane(false)).expect_err("unmarked");
    assert!(format!("{refused:?}").contains("nonuniform"), "{refused:?}");
}
