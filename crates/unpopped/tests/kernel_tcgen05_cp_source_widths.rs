// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::Tcgen05Cp` over sources that are not 32-bit words** (ROADMAP U61, round 6). The copy's descriptor walk counts
//! bytes; the source allocation is indexed in elements. A 1-, 2- or 4-byte source holding the same bytes must give the same
//! result, and a start index (`src: Alloc { index }`) is a count of elements, never of bytes. The expected cells are computed
//! here from the byte formula (design-wgmma-descriptors.md 5m, PTX ISA 9.5 Figures 197-201), not from the oracle.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Major, OperandLayout, Param, Place, Stmt, Swizzle,
    Tcgen05CpShape, Tcgen05CpUnpack, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, U8, U16, U32};

/// Bytes of source memory; every width holds the same bytes.
const BYTES: usize = 16384;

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

/// How the source bytes are held: the allocation's element, the element the input buffer is read as, and the bytes one
/// element takes in memory. `mask` clears the bits a narrower element cannot hold.
#[derive(Clone, Copy, Debug)]
struct Held {
    alloc: ElementKind,
    input: ElementKind,
    width: usize,
    mask: u8,
}

const HELD: [Held; 3] = [
    Held {
        alloc: U8,
        input: U8,
        width: 1,
        mask: 0xFF,
    },
    Held {
        alloc: U16,
        input: U16,
        width: 2,
        mask: 0xFF,
    },
    Held {
        alloc: U32,
        input: U32,
        width: 4,
        mask: 0xFF,
    },
];

/// A sub-byte source: a 4-bit element occupies a one-byte container, so the bytes are the element values, 0..16.
const NIBBLE: Held = Held {
    alloc: ElementKind::U4,
    input: U8,
    width: 1,
    mask: 0x0F,
};

fn source(h: Held) -> Vec<u8> {
    (0..BYTES)
        .map(|b| {
            let w = (b as u32 / 4).wrapping_mul(0x0100_0193).wrapping_add(7);
            w.to_le_bytes()[b % 4] & h.mask
        })
        .collect()
}

/// The fill loop: each thread copies its share of the input into the source allocation, writing only the first `data` bytes of
/// every 16-byte source word (16: all of them); the rest stays unwritten, so a read of it traps.
fn fill_loop(h: Held, data: usize) -> Stmt {
    let per_thread = (BYTES / h.width / 128) as i64;
    let index = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(per_thread)))),
        Box::new(local(0)),
    );
    // the byte offset of an element within its 16-byte word is below `data`
    let byte_in_word = ScalarExpr::Binary(
        BinaryOp::BitAnd,
        Box::new(ScalarExpr::Mul(
            Box::new(local(1)),
            Box::new(u(h.width as i64)),
        )),
        Box::new(u(15)),
    );
    let in_data = ScalarExpr::Binary(
        BinaryOp::CmpLt,
        Box::new(byte_in_word),
        Box::new(u(data as i64)),
    );
    let copy = vec![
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
    ];
    let guarded = Stmt::If {
        cond: in_data,
        then: Block(copy),
        els: Block(vec![]),
    };
    let own_index = Stmt::Let {
        local: 1,
        init: index,
    };
    counted(0, per_thread, vec![own_index, guarded])
}

/// Every thread writes its `cols` read cells to `out[t * 8 ..]`.
fn store_out(cols: u32) -> Stmt {
    let at = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(8)))),
        Box::new(local(0)),
    );
    counted(
        0,
        i64::from(cols),
        vec![
            Stmt::Load {
                local: 3,
                place: alloc(3, local(0)),
            },
            Stmt::Store {
                place: buf(1, at),
                value: local(3),
            },
        ],
    )
}

/// Thread 0 allocates and copies; every thread reads `cols` columns back.
fn body(cp: Stmt, fill: Stmt, cols: u32, tm_cols: u32) -> Vec<Stmt> {
    let read_back = Stmt::Tcgen05Ld {
        src: 1,
        col: u(0),
        count: cols,
        dst: 3,
        shape: Default::default(),
        red: None,
        compress: None,
        pack: false,
    };
    vec![
        on_thread0(vec![
            Stmt::Tcgen05Alloc {
                d: 1,
                ncols: tm_cols,
            },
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
        read_back,
        store_out(cols),
        Stmt::barrier(Scope::Block),
        on_thread0(vec![Stmt::Tcgen05Dealloc {
            d: 1,
            ncols: tm_cols,
        }]),
    ]
}

fn declarations(h: Held, tm_cols: u32) -> Vec<AllocDecl> {
    let elems = (BYTES / h.width) as u32;
    vec![
        AllocDecl::new("src", MemorySpace::Shared, h.alloc, Extent::Static(elems)),
        AllocDecl::new(
            "tmem",
            MemorySpace::Tensor,
            U32,
            Extent::Static(128 * tm_cols),
        ),
        AllocDecl::new(
            "bar",
            MemorySpace::Shared,
            ElementKind::U64,
            Extent::Static(1),
        ),
        AllocDecl::new("frag", MemorySpace::Private, U32, Extent::Static(8)),
    ]
}

/// `data` is how many bytes of each 16-byte source word the fill writes (16: all of them); the tensor allocation is 32
/// columns wide.
fn kernel(cp: Stmt, h: Held, cols: u32, data: usize) -> KernelFn {
    kernel_in(cp, h, cols, data, 32)
}

/// The same with a tensor allocation of `tm_cols` columns, which is the stride between one lane's cells and the next's.
fn kernel_in(cp: Stmt, h: Held, cols: u32, data: usize, tm_cols: u32) -> KernelFn {
    let params = vec![
        Param::buffer("src_in", h.input, BufferRole::Read, Some(1)),
        Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = vec![
        LocalDecl::scalar(U32),
        LocalDecl::scalar(U32),
        LocalDecl::scalar(h.input),
        LocalDecl::scalar(U32),
    ];
    let stmts = body(cp, fill_loop(h, data), cols, tm_cols);
    let mut k = KernelFn::new("cp_widths", U32, params, locals, Block(stmts))
        .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = declarations(h, tm_cols);
    k
}

fn cp(unpack: Option<Tcgen05CpUnpack>, first: i64, lay: OperandLayout) -> Stmt {
    Stmt::Tcgen05Cp {
        shape: Tcgen05CpShape::L128B256,
        unpack,
        src: alloc(0, u(first)),
        layout: lay,
        d: 1,
        d_col: u(0),
        two_block: false,
    }
}

fn run(k: &KernelFn, h: Held) -> Result<Vec<u32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "{h:?}");
    let bytes = source(h);
    let n = (BYTES / h.width) as i64;
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(h.input, vec![n], vec![1], bytes)),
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

/// The byte offset of the 16-byte word lane `lane` reads as its column group `c`: `16 r + i SBO + c LBO`.
fn word_at(lane: usize, c: usize, lbo: usize, sbo: usize) -> usize {
    16 * (lane % 8) + (lane / 8) * sbo + c * lbo
}

/// Cell `j` (0..4) of a decompressing copy of the 16-byte word at `at`, bit by bit: element `e` is `bits` bits, low bits
/// first; a 4-bit element lands in bits 5..2 of its byte, a 6-bit one in bits 5..0.
fn unpacked_cell(src: &[u8], at: usize, j: usize, bits: usize) -> u32 {
    let src_bit = |n: usize| (src[at + n / 8] >> (n % 8)) & 1;
    let mut cell = 0u32;
    for b in 0..4 {
        let e = 4 * j + b;
        let v = (0..bits).fold(0u8, |v, k| v | (src_bit(bits * e + k) << k));
        let byte = if bits == 4 { v << 2 } else { v };
        cell |= u32::from(byte) << (8 * b);
    }
    cell
}

fn plain_cell(src: &[u8], at: usize, j: usize) -> u32 {
    u32::from_le_bytes(src[at + 4 * j..at + 4 * j + 4].try_into().unwrap())
}

const LBO: usize = 128;
const SBO: usize = 256;

fn check_plain(h: Held, start_bytes: usize) {
    check_plain_in(h, start_bytes, 32);
}

fn check_plain_in(h: Held, start_bytes: usize, tm_cols: u32) {
    let first_elems = (start_bytes / h.width) as i64;
    let k = kernel_in(
        cp(None, first_elems, layout(LBO as u32, SBO as u32)),
        h,
        8,
        16,
        tm_cols,
    );
    let out = run(&k, h).unwrap_or_else(|e| panic!("{h:?} first {first_elems}: {e:?}"));
    let src = source(h);
    let base = start_bytes;
    for lane in 0..128 {
        for j in 0..8 {
            let at = base + word_at(lane, j / 4, LBO, SBO);
            assert_eq!(
                out[lane * 8 + j],
                plain_cell(&src, at, j % 4),
                "{h:?} first {first_elems} lane {lane} column {j}"
            );
        }
    }
}

#[test]
fn the_plain_copy_reads_the_same_bytes_at_every_source_width() {
    for h in HELD {
        check_plain(h, 0);
    }
}

/// The start index counts elements: a start of 16 or 48 bytes is `16 / width` or `48 / width` elements.
#[test]
fn a_start_index_counts_elements_not_bytes() {
    for h in HELD {
        check_plain(h, 16);
        check_plain(h, 48);
    }
}

#[test]
fn decompression_reads_the_same_bytes_at_every_source_width() {
    for h in HELD {
        for (from, bits) in [
            (Tcgen05CpUnpack::From4Bit, 4),
            (Tcgen05CpUnpack::From6Bit, 6),
        ] {
            for start in [0usize, 16] {
                let first = (start / h.width) as i64;
                let k = kernel(
                    cp(Some(from), first, layout(LBO as u32, SBO as u32)),
                    h,
                    8,
                    16,
                );
                let out = run(&k, h).unwrap_or_else(|e| panic!("{h:?} {from:?}: {e:?}"));
                let src = source(h);
                let base = start;
                for lane in 0..128 {
                    for j in 0..8 {
                        let at = base + word_at(lane, j / 4, LBO, SBO);
                        assert_eq!(
                            out[lane * 8 + j],
                            unpacked_cell(&src, at, j % 4, bits),
                            "{h:?} {from:?} first {first} lane {lane} column {j}"
                        );
                    }
                }
            }
        }
    }
}

/// A sub-byte source cannot be filled by a kernel (shared sub-byte buffers are read-only), so a copy over one reads an
/// allocation nothing has written and traps as such, at any size and with or without decompression.
#[test]
fn a_four_bit_source_is_never_readable_because_nothing_can_write_it() {
    let h = NIBBLE;
    for unpack in [None, Some(Tcgen05CpUnpack::From4Bit)] {
        let mut k = kernel(cp(unpack, 0, layout(LBO as u32, SBO as u32)), h, 8, 16);
        let fill = k
            .body
            .0
            .iter()
            .position(|s| matches!(s, Stmt::For { .. }))
            .expect("the fill loop");
        k.body.0.remove(fill);
        assert!(
            matches!(
                run(&k, h),
                Err(KernelTrap::UninitializedShared { alloc: 0 })
            ),
            "{unpack:?}"
        );
    }
}

/// Decompression reads only the data bytes of each packed word (8 for 4-bit, 12 for 6-bit); the padding is never read. Here
/// the padding is never written, so a read of it would trap as an uninitialised read, and the result is still the
/// expansion of the data.
#[test]
fn decompression_never_reads_the_padding_of_a_packed_word() {
    for h in HELD {
        for (from, bits) in [
            (Tcgen05CpUnpack::From4Bit, 4),
            (Tcgen05CpUnpack::From6Bit, 6),
        ] {
            let data = bits * 2;
            let k = kernel(
                cp(Some(from), 0, layout(LBO as u32, SBO as u32)),
                h,
                8,
                data,
            );
            let out = run(&k, h).unwrap_or_else(|e| panic!("{h:?} {from:?}: {e:?}"));
            let src = source(h);
            for lane in 0..128 {
                for j in 0..8 {
                    let at = word_at(lane, j / 4, LBO, SBO);
                    assert_eq!(
                        out[lane * 8 + j],
                        unpacked_cell(&src, at, j % 4, bits),
                        "{h:?} {from:?} lane {lane} column {j}"
                    );
                }
            }
        }
    }
}

/// One lane's cells are `tm_cols` columns on from the previous lane's: a wider tensor allocation moves where every lane
/// after the first is written and read, and a copy still reads back what it wrote.
#[test]
fn a_wider_tensor_allocation_moves_each_lane_to_its_own_columns() {
    for tm_cols in [64, 128] {
        for h in HELD {
            check_plain_in(h, 0, tm_cols);
        }
    }
}

/// A copy needs the tensor memory allocated at that moment: before the allocation and after the release it is a misuse,
/// and nothing else (the source is never written here, so a copy that got past the check would trap on that instead).
#[test]
fn a_copy_outside_the_tensor_allocation_is_a_misuse() {
    let h = HELD[0];
    let copy = || on_thread0(vec![cp(None, 0, layout(LBO as u32, SBO as u32))]);
    let alloc = || Stmt::Tcgen05Alloc { d: 1, ncols: 32 };
    let dealloc = || Stmt::Tcgen05Dealloc { d: 1, ncols: 32 };
    let misuse = Err(KernelTrap::TmemMisuse {
        what: "tensor memory used before tcgen05.alloc or after tcgen05.dealloc",
    });
    for body in [
        vec![copy()],
        vec![on_thread0(vec![alloc(), dealloc()]), copy()],
    ] {
        let mut k = kernel(cp(None, 0, layout(LBO as u32, SBO as u32)), h, 8, 16);
        k.body = Block(body);
        assert_eq!(run(&k, h), misuse);
    }
    let mut ok = kernel(cp(None, 0, layout(LBO as u32, SBO as u32)), h, 8, 16);
    ok.body = Block(vec![
        on_thread0(vec![alloc()]),
        fill_loop(h, 16),
        Stmt::barrier(Scope::Block),
        copy(),
        on_thread0(vec![dealloc()]),
    ]);
    assert_eq!(run(&ok, h).map(|_| ()), Ok(()));
}
