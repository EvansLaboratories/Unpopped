// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The byte mask of a bulk copy from `Shared` to global memory** (ROADMAP CuTe 45; PTX ISA 9.7.10.28.4.1, `.cp_mask`):
//! bit `i` of the 16-bit mask says whether byte `i` of every 16-byte chunk of the source is copied. The ISA text does not
//! say what a clear byte's destination holds, so these tests read only the bytes the mask sets.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}
fn tile(i: i64) -> Place {
    Place::Alloc {
        alloc: 0,
        index: u(i),
    }
}
fn out(i: i64) -> Place {
    Place::Logical {
        buffer: 0,
        coords: vec![u(i)],
    }
}
fn on(t: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
            Box::new(u(t)),
        ),
        then: Block(body),
        els: Block(vec![]),
    }
}
fn fill() -> Vec<Stmt> {
    (0..4)
        .map(|i| Stmt::Store {
            place: tile(i),
            value: u(0x1122_3344 + i),
        })
        .collect()
}
fn fence() -> Stmt {
    Stmt::ProxyFence {
        space: MemorySpace::Shared,
    }
}
/// Two threads, four `u32` `Shared` cells and an eight-element output.
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let mut k = KernelFn::new(
        "bulk_store",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([2, 1, 1], [1, 1, 1]));
    k.allocs = vec![AllocDecl::new(
        "tile",
        MemorySpace::Shared,
        U32,
        Extent::Static(4),
    )];
    k
}

/// Thread 0 fills the tile, fences, then runs `rest`.
fn issuer(rest: Vec<Stmt>) -> KernelFn {
    let mut body = fill();
    body.push(fence());
    body.extend(rest);
    kernel(vec![on(0, body)])
}

fn run(k: &KernelFn) -> Result<Vec<u32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![8],
        vec![1],
        vec![0; 32],
    ))];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

fn masked(byte_mask: Option<u16>) -> Stmt {
    Stmt::CopyBulkStore {
        dst: out(0),
        src: tile(0),
        elems: 4,
        byte_mask,
    }
}
fn commit_wait() -> Vec<Stmt> {
    vec![
        Stmt::BulkCommit,
        Stmt::BulkWait {
            pending: 0,
            read: false,
        },
    ]
}
fn out_after(mask: Option<u16>) -> Vec<u32> {
    let mut rest = vec![masked(mask)];
    rest.extend(commit_wait());
    run(&issuer(rest)).expect("runs")
}

#[test]
fn a_set_bit_copies_its_byte_of_the_chunk() {
    let all = [0x1122_3344u32, 0x1122_3345, 0x1122_3346, 0x1122_3347];
    // control: no mask, and a full mask, copy every byte
    assert_eq!(out_after(None)[..4], all);
    assert_eq!(out_after(Some(0xFFFF))[..4], all);
    // bits 0 and 2: bytes 0 and 2 of the first word only
    assert_eq!(out_after(Some(0x0005))[..4], [0x0022_0044, 0, 0, 0]);
    // bits 12..16: the whole last word of the 16-byte chunk
    assert_eq!(out_after(Some(0xF000))[..4], [0, 0, 0, 0x1122_3347]);
}

#[test]
fn the_mask_repeats_for_every_chunk_of_the_copy() {
    let mut body = vec![];
    for i in 0..8 {
        body.push(Stmt::Store {
            place: tile(i),
            value: u(0x1122_3344 + i),
        });
    }
    body.push(fence());
    body.push(Stmt::CopyBulkStore {
        dst: out(0),
        src: tile(0),
        elems: 8,
        byte_mask: Some(0x0001),
    });
    body.extend(commit_wait());
    let mut k = kernel(vec![on(0, body)]);
    k.allocs[0] = AllocDecl::new("tile", MemorySpace::Shared, U32, Extent::Static(8));
    let got = run(&k).expect("runs");
    // bit 0 only: byte 0 of the first word of each 16-byte chunk, that is words 0 and 4
    assert_eq!((got[0], got[4]), (0x44, 0x48));
    assert_eq!(
        (got[1], got[2], got[3], got[5], got[6], got[7]),
        (0, 0, 0, 0, 0, 0)
    );
}

#[test]
fn a_masked_copy_that_is_not_a_whole_number_of_chunks_is_refused() {
    let k = kernel(vec![on(
        0,
        vec![Stmt::CopyBulkStore {
            dst: out(0),
            src: tile(0),
            elems: 3,
            byte_mask: Some(1),
        }],
    )]);
    assert!(
        matches!(
            check_kernel(&k),
            Err(KernelError::BulkCopyUnsupported { .. })
        ),
        "{:?}",
        check_kernel(&k)
    );
}
