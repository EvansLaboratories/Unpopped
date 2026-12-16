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

const WORDS: usize = 4096;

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

/// `t * stride + local(0)`.
fn thread_index(stride: i64) -> ScalarExpr {
    ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(stride)))),
        Box::new(local(0)),
    )
}

/// Every thread copies 32 words of the input into the source allocation, each followed by a proxy fence.
fn fill_source() -> Stmt {
    counted(
        0,
        32,
        vec![
            Stmt::Let {
                local: 1,
                init: thread_index(32),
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
    )
}

/// Every thread writes its `cols` read cells to `out[t * 8 ..]`.
fn store_out(cols: u32) -> Stmt {
    counted(
        0,
        i64::from(cols),
        vec![
            Stmt::Load {
                local: 3,
                place: alloc(3, local(0)),
            },
            Stmt::Store {
                place: buf(1, thread_index(8)),
                value: local(3),
            },
        ],
    )
}

fn declarations() -> Vec<AllocDecl> {
    vec![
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
    ]
}

/// 128 threads: all fill the 16 KiB source (word `k` = `word(k)`), thread 0 allocates 32 columns, copies and commits,
/// every thread waits, then reads `cols` columns from `read_col` of its lane into `out[t*8..]`.
fn kernel(cp: Stmt, read_col: i64, cols: u32) -> KernelFn {
    let ld = Stmt::Tcgen05Ld {
        src: 1,
        col: u(read_col),
        count: cols,
        dst: 3,
        shape: Default::default(),
        red: None,
        compress: None,
        pack: false,
    };
    let body = vec![
        on_thread0(vec![
            Stmt::Tcgen05Alloc { d: 1, ncols: 32 },
            Stmt::MbarInit {
                bar: alloc(2, u(0)),
                count: u(1),
            },
        ]),
        fill_source(),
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
        ld,
        store_out(cols),
        Stmt::barrier(Scope::Block),
        on_thread0(vec![Stmt::Tcgen05Dealloc { d: 1, ncols: 32 }]),
    ];
    let params = vec![
        Param::buffer("src_in", U32, BufferRole::Read, Some(1)),
        Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = vec![LocalDecl::scalar(U32); 4];
    let mut k = KernelFn::new("cp_meaning", U32, params, locals, Block(body))
        .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = declarations();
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
    let mn_major = OperandLayout::Canonical {
        major: Major::MN,
        swizzle: Swizzle::None,
        lbo: Some(16),
        sbo: 128,
    };
    assert!(refused(cp(Tcgen05CpShape::L128B128, mn_major, 0)).contains("K-major"));
}

/// The byte offset of the 4-byte word `w` of the `c`-th 16-byte word of `lane`, for a swizzled K-major source, as PTX
/// 9.7.17.5.1.2 gives it (design note 5m, 5c): the row is `16 s` bytes, `s = 2^B`, then `Swizzle<B,4,3>` on the address.
fn swizzled_offset(lane: usize, c: usize, w: usize, b: usize, sbo: usize) -> usize {
    let s = 1usize << b;
    let (i, r) = (lane / 8, lane % 8);
    let addr = 16 * s * r + i * sbo + 16 * c + 4 * w;
    addr ^ (((addr >> 7) & (s - 1)) << 4)
}

#[test]
fn the_swizzled_walks_follow_the_xor_of_the_address() {
    for (swizzle, b) in [
        (Swizzle::B32, 1usize),
        (Swizzle::B64, 2),
        (Swizzle::B128, 3),
    ] {
        // a group of 8 rows is `128 s` bytes; 16 groups fill `2048 s` bytes (at most 16 KiB for 128B)
        let sbo = 128usize << b;
        let l = OperandLayout::Canonical {
            major: Major::K,
            swizzle,
            lbo: None,
            sbo: sbo as u32,
        };
        let out = run(&kernel(cp(Tcgen05CpShape::L128B256, l, 0), 0, 8)).expect("the copy runs");
        for lane in 0..128 {
            for j in 0..8 {
                let at = swizzled_offset(lane, j / 4, j % 4, b, sbo) / 4;
                assert_eq!(
                    out[lane * 8 + j],
                    word(at),
                    "{swizzle:?} lane {lane} column {j}"
                );
            }
        }
    }
}

/// The control: a swizzle changes where the words come from (the 128B XOR moves rows 1..8), so an unswizzled read of the
/// same bytes differs.
#[test]
fn a_swizzle_changes_the_result() {
    let plain = run(&kernel(
        cp(Tcgen05CpShape::L128B256, layout(16, 1024), 0),
        0,
        8,
    ))
    .unwrap();
    let sw = OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::B128,
        lbo: None,
        sbo: 1024,
    };
    let swizzled = run(&kernel(cp(Tcgen05CpShape::L128B256, sw, 0), 0, 8)).unwrap();
    assert_ne!(plain, swizzled);
}
