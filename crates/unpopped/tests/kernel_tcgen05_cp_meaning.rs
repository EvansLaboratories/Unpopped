// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What `Stmt::Tcgen05Cp` computes** for the unicast shapes (ROADMAP U61, `docs/design-wgmma-descriptors.md` 5m): lane
//! `l = 8 i + r` of tensor memory receives the 16-byte words at byte offsets `16 r + i SBO + c LBO` of the source. Every
//! other form is refused by name. The expected values here are computed from that formula, not from the oracle.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Major, OperandLayout, Param, Place, Stmt, Swizzle,
    Tcgen05CpShape, Tcgen05CpUnpack, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, U32};

const WORDS: usize = 1024;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}
fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}
fn alloc(a: u32, i: ScalarExpr) -> Place {
    Place::Alloc { alloc: a, index: i }
}
fn buf(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}
fn on_thread0(body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0))),
        then: Block(body),
        els: Block(vec![]),
    }
}
fn counted(var: u32, end: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: unpopped::kernel::Unroll::None,
        local: var,
        start: u(0),
        end: u(end),
        step: u(1),
        body: Block(body),
    }
}

fn layout(lbo: u32, sbo: u32) -> OperandLayout {
    OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo: Some(lbo),
        sbo,
    }
}

fn word(k: usize) -> u32 {
    (k as u32).wrapping_mul(0x0100_0193).wrapping_add(7)
}

/// 128 threads: all fill the 4 KiB source (word `k` = `word(k)`), thread 0 allocates 32 columns, copies into column
/// its column and commits, every thread waits, then reads 8 columns from `read_col` of its lane into `out[t*8..]`.
fn kernel(cp: Stmt, read_col: i64, cols: u32) -> KernelFn {
    let fill = counted(
        0,
        8,
        vec![
            Stmt::Let {
                local: 1,
                init: ScalarExpr::Add(
                    Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(8)))),
                    Box::new(local(0)),
                ),
            },
            Stmt::Load {
                local: 2,
                place: buf(0, local(1)),
            },
            Stmt::Store {
                place: alloc(0, local(1)),
                value: local(2),
            },
            Stmt::ProxyFence {
                space: MemorySpace::Shared,
            },
        ],
    );
    let store_out = counted(
        0,
        i64::from(cols),
        vec![
            Stmt::Load {
                local: 3,
                place: alloc(3, local(0)),
            },
            Stmt::Store {
                place: buf(
                    1,
                    ScalarExpr::Add(
                        Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(8)))),
                        Box::new(local(0)),
                    ),
                ),
                value: local(3),
            },
        ],
    );
    let mut k = KernelFn::new(
        "cp_meaning",
        U32,
        vec![
            Param::buffer("src_in", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(vec![
            on_thread0(vec![
                Stmt::Tcgen05Alloc { d: 1, ncols: 32 },
                Stmt::MbarInit {
                    bar: alloc(2, u(0)),
                    count: u(1),
                },
            ]),
            fill,
            Stmt::barrier(Scope::Block),
            on_thread0(vec![
                cp,
                Stmt::Tcgen05Commit {
                    bar: alloc(2, u(0)),
                },
            ]),
            Stmt::MbarWait {
                bar: alloc(2, u(0)),
                parity: u(0),
            },
            Stmt::Tcgen05Ld {
                src: 1,
                col: u(read_col),
                count: cols,
                dst: 3,
                shape: Default::default(),
                red: None,
                compress: None,
                pack: false,
            },
            store_out,
            Stmt::barrier(Scope::Block),
            on_thread0(vec![Stmt::Tcgen05Dealloc { d: 1, ncols: 32 }]),
        ]),
    )
    .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        AllocDecl::new(
            "src",
            MemorySpace::Shared,
            U32,
            Extent::Static(WORDS as u32),
        ),
        AllocDecl::new("tmem", MemorySpace::Tensor, U32, Extent::Static(128 * 32)),
        AllocDecl::new(
            "bar",
            MemorySpace::Shared,
            ElementKind::U64,
            Extent::Static(1),
        ),
        AllocDecl::new("frag", MemorySpace::Private, U32, Extent::Static(8)),
    ];
    k
}

fn cp(shape: Tcgen05CpShape, layout: OperandLayout, d_col: i64) -> Stmt {
    Stmt::Tcgen05Cp {
        shape,
        unpack: None,
        src: alloc(0, u(0)),
        layout,
        d: 1,
        d_col: u(d_col),
        two_block: false,
    }
}

fn run(k: &KernelFn) -> Result<Vec<u32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let input: Vec<u8> = (0..WORDS).flat_map(|i| word(i).to_le_bytes()).collect();
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(U32, vec![WORDS as i64], vec![1], input)),
        KernelArg::Buffer(TypedBuffer::new(
            U32,
            vec![128 * 8],
            vec![1],
            vec![0; 128 * 8 * 4],
        )),
    ];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Cell `(lane, j)` of the copy from column 0, by the 5m formula: word `j % 4` of the 16-byte word at
/// `16 r + i SBO + (j / 4) LBO`; `None` where the shape does not reach column `j`.
fn expected(lane: usize, j: usize, lbo: usize, sbo: usize, wide: bool) -> Option<u32> {
    if j / 4 >= if wide { 2 } else { 1 } {
        return None;
    }
    let (i, r) = (lane / 8, lane % 8);
    Some(word((16 * r + i * sbo + (j / 4) * lbo + 4 * (j % 4)) / 4))
}

#[test]
fn the_wide_shape_follows_the_core_matrix_walk() {
    // 8 rows of 16 bytes make a group of 128; the two 16-byte words of a lane sit one group apart
    for (lbo, sbo) in [(128u32, 256u32), (2048, 128)] {
        let k = kernel(cp(Tcgen05CpShape::L128B256, layout(lbo, sbo), 0), 0, 8);
        let out = run(&k).expect("the copy runs");
        for lane in 0..128 {
            for j in 0..8 {
                assert_eq!(
                    Some(out[lane * 8 + j]),
                    expected(lane, j, lbo as usize, sbo as usize, true),
                    "lane {lane} column {j} (lbo {lbo}, sbo {sbo})"
                );
            }
        }
    }
}

#[test]
fn the_narrow_shape_fills_four_columns_and_leaves_the_rest() {
    let k = kernel(cp(Tcgen05CpShape::L128B128, layout(128, 256), 0), 0, 4);
    let out = run(&k).expect("the copy runs");
    for lane in 0..128 {
        for j in 0..4 {
            assert_eq!(Some(out[lane * 8 + j]), expected(lane, j, 128, 256, false));
        }
    }
}

#[test]
fn the_destination_column_moves_the_block() {
    let k = kernel(cp(Tcgen05CpShape::L128B128, layout(128, 256), 8), 8, 4);
    let out = run(&k).expect("the copy runs");
    for lane in 0..128 {
        for j in 0..4 {
            assert_eq!(Some(out[lane * 8 + j]), expected(lane, j, 128, 256, false));
        }
    }
}

#[test]
fn a_different_offset_gives_a_different_result() {
    let a = run(&kernel(
        cp(Tcgen05CpShape::L128B256, layout(128, 256), 0),
        0,
        8,
    ))
    .unwrap();
    let b = run(&kernel(
        cp(Tcgen05CpShape::L128B256, layout(2048, 128), 0),
        0,
        8,
    ))
    .unwrap();
    assert_ne!(a, b);
}

#[test]
fn the_forms_it_does_not_model_are_refused_by_name() {
    let refused = |st: Stmt| match run(&kernel(st, 0, 4)) {
        Err(KernelTrap::Unsupported(why)) => why,
        other => panic!("want a refusal by name, got {other:?}"),
    };
    for shape in [
        Tcgen05CpShape::L4B256,
        Tcgen05CpShape::L64B128Pairs02And13,
        Tcgen05CpShape::L64B128Pairs01And23,
        Tcgen05CpShape::L32B128Warpx4,
    ] {
        assert!(refused(cp(shape, layout(128, 256), 0)).contains("tcgen05.cp"));
    }
    let mut unpack = cp(Tcgen05CpShape::L128B128, layout(128, 256), 0);
    if let Stmt::Tcgen05Cp { unpack: u, .. } = &mut unpack {
        *u = Some(Tcgen05CpUnpack::From4Bit);
    }
    assert!(refused(unpack).contains("decompression"));
    let swizzled = OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::B128,
        lbo: None,
        sbo: 1024,
    };
    assert!(refused(cp(Tcgen05CpShape::L128B128, swizzled, 0)).contains("unswizzled"));
}
