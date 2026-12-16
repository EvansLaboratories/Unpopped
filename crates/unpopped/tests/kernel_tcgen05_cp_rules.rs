// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The unicast `tcgen05.cp` oracle (ROADMAP U61), pinned beyond its walk**: a source of one- and two-byte elements is read as the
//! same bytes, the narrow shape fills four columns and no more, the destination's column bound is exact, the source index and
//! an absent offset mean what they say, the source needs its proxy fence and is in flight until the commit, a source of elements
//! wider than 32 bits and a two-block copy are refused by name. Expected values come from the formula, not from the oracle.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Major, OperandLayout, Param, Place, Stmt, Swizzle,
    Tcgen05CpShape, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, U8, U16, U32, U64};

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
fn layout(lbo: Option<u32>, sbo: u32) -> OperandLayout {
    OperandLayout::Canonical {
        major: Major::K,
        swizzle: Swizzle::None,
        lbo,
        sbo,
    }
}
/// Bytes per element of the source types used here.
fn bytes_of(e: ElementKind) -> i64 {
    match e {
        U8 => 1,
        U16 => 2,
        U32 => 4,
        _ => 8,
    }
}
fn word(k: usize) -> u32 {
    (k as u32).wrapping_mul(0x0100_0193).wrapping_add(7)
}
fn thread_index(stride: i64) -> ScalarExpr {
    ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(Box::new(tid()), Box::new(u(stride)))),
        Box::new(local(0)),
    )
}

/// Every thread copies `8 * 4 / es` elements of the input into the source allocation (the 4 KiB image of `word(k)`), each
/// followed by a proxy fence when `fenced`.
fn fill_source(es: i64, fenced: bool) -> Stmt {
    let per_thread = if es > 4 { 0 } else { 8 * 4 / es };
    let mut body = vec![
        Stmt::Let {
            local: 1,
            init: thread_index(per_thread),
        },
        Stmt::Load {
            local: 2,
            place: buf(0, local(1)),
        },
        Stmt::Store {
            place: alloc(0, local(1)),
            value: local(2),
        },
    ];
    if fenced {
        body.push(Stmt::ProxyFence {
            space: MemorySpace::Shared,
        });
    }
    counted(0, per_thread, body)
}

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

/// 128 threads fill a source of `elem` elements, thread 0 allocates 32 columns, runs `cp` then `after`, commits; every thread
/// waits, then reads `cols` columns from `read_col` of its lane into `out[t * 8 ..]`.
struct Build {
    elem: ElementKind,
    fenced: bool,
    after: Vec<Stmt>,
}

/// `cols` columns of tensor memory from `read_col` into the private fragment.
fn read_back(read_col: i64, cols: u32) -> Stmt {
    Stmt::Tcgen05Ld {
        src: 1,
        col: u(read_col),
        count: cols,
        dst: 3,
        shape: Default::default(),
        red: None,
        compress: None,
        pack: false,
    }
}

fn build(cp: Stmt, read_col: i64, cols: u32, b: &Build) -> KernelFn {
    let es = bytes_of(b.elem);
    let ld = read_back(read_col, cols);
    let mut at_thread0 = vec![cp];
    at_thread0.extend(b.after.clone());
    at_thread0.push(Stmt::Tcgen05Commit {
        bar: alloc(2, u(0)),
    });
    let body = vec![
        on_thread0(vec![
            Stmt::Tcgen05Alloc { d: 1, ncols: 32 },
            Stmt::MbarInit {
                bar: alloc(2, u(0)),
                count: u(1),
            },
        ]),
        fill_source(es, b.fenced),
        Stmt::barrier(Scope::Block),
        on_thread0(at_thread0),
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
        Param::buffer("src_in", b.elem, BufferRole::Read, Some(1)),
        Param::buffer("out", U32, BufferRole::ReadWrite, Some(1)),
    ];
    let locals = vec![
        LocalDecl::scalar(U32),
        LocalDecl::scalar(U32),
        LocalDecl::scalar(b.elem),
        LocalDecl::scalar(U32),
    ];
    let mut k = KernelFn::new("cp_rules", U32, params, locals, Block(body))
        .with_launch(LaunchShape::new([128, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = declarations(b.elem, es);
    k
}

/// The source (of `elem` elements, `es` bytes each), 32 columns of tensor memory, the barrier and the read-back fragment.
fn declarations(elem: ElementKind, es: i64) -> Vec<AllocDecl> {
    vec![
        AllocDecl::new(
            "src",
            MemorySpace::Shared,
            elem,
            Extent::Static((WORDS as i64 * 4 / es) as u32),
        ),
        AllocDecl::new("tmem", MemorySpace::Tensor, U32, Extent::Static(128 * 32)),
        AllocDecl::new("bar", MemorySpace::Shared, U64, Extent::Static(1)),
        AllocDecl::new("frag", MemorySpace::Private, U32, Extent::Static(8)),
    ]
}

fn cp_at(shape: Tcgen05CpShape, layout: OperandLayout, src_index: i64, d_col: i64) -> Stmt {
    Stmt::Tcgen05Cp {
        shape,
        unpack: None,
        src: alloc(0, u(src_index)),
        layout,
        d: 1,
        d_col: u(d_col),
        two_block: false,
    }
}

fn run(k: &KernelFn, elem: ElementKind) -> Result<Vec<u32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let image: Vec<u8> = (0..WORDS).flat_map(|i| word(i).to_le_bytes()).collect();
    let n = image.len() as i64 / bytes_of(elem);
    let mut args = [
        KernelArg::Buffer(TypedBuffer::new(elem, vec![n], vec![1], image)),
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

/// Cell `(lane, j)` of a copy whose source starts `first` words in: word `j % 4` of the 16-byte word at
/// `16 r + i SBO + (j / 4) LBO`.
fn expected(lane: usize, j: usize, (lbo, sbo): (usize, usize), first: usize) -> u32 {
    let (i, r) = (lane / 8, lane % 8);
    word(first + (16 * r + i * sbo + (j / 4) * lbo + 4 * (j % 4)) / 4)
}

fn plain() -> Build {
    Build {
        elem: U32,
        fenced: true,
        after: vec![],
    }
}

const WIDE: Tcgen05CpShape = Tcgen05CpShape::L128B256;
const NARROW: Tcgen05CpShape = Tcgen05CpShape::L128B128;

#[test]
fn a_source_of_one_or_two_byte_elements_is_read_as_the_same_bytes() {
    for elem in [U8, U16, U32] {
        let b = Build { elem, ..plain() };
        let k = build(cp_at(WIDE, layout(Some(128), 256), 0, 0), 0, 8, &b);
        let out = run(&k, elem).unwrap_or_else(|e| panic!("{elem:?}: {e:?}"));
        for lane in 0..128 {
            for j in 0..8 {
                assert_eq!(
                    out[lane * 8 + j],
                    expected(lane, j, (128, 256), 0),
                    "{elem:?} lane {lane} column {j}"
                );
            }
        }
    }
}

#[test]
fn the_narrow_shape_fills_four_columns_and_no_more() {
    let narrow = |cols| {
        build(
            cp_at(NARROW, layout(Some(128), 256), 0, 0),
            0,
            cols,
            &plain(),
        )
    };
    let out = run(&narrow(4), U32).expect("the four columns it fills are readable");
    assert_eq!(out[3 * 8 + 2], expected(3, 2, (128, 256), 0));
    // a fifth column was never written, and tensor memory holds nothing there to read
    assert_eq!(
        run(&narrow(8), U32),
        Err(KernelTrap::UninitializedShared { alloc: 1 })
    );
    // control: the wide shape does write them
    let wide = build(cp_at(WIDE, layout(Some(128), 256), 0, 0), 0, 8, &plain());
    assert!(run(&wide, U32).is_ok());
}

#[test]
fn the_destinations_last_columns_are_reachable_and_one_past_them_is_not() {
    // 32 columns: the wide copy fills 8 of them, so column 24 is the last start that fits
    let k = build(cp_at(WIDE, layout(Some(128), 256), 0, 24), 24, 8, &plain());
    let out = run(&k, U32).expect("a copy that ends at the last column runs");
    assert_eq!(out[5 * 8 + 3], expected(5, 3, (128, 256), 0));
    let past = build(cp_at(WIDE, layout(Some(128), 256), 0, 25), 24, 8, &plain());
    assert!(
        matches!(
            run(&past, U32),
            Err(KernelTrap::AllocOutOfBounds { alloc: 1 })
        ),
        "{:?}",
        run(&past, U32)
    );
}

#[test]
fn the_source_index_moves_the_whole_walk() {
    let k = build(cp_at(WIDE, layout(Some(128), 128), 16, 0), 0, 8, &plain());
    let out = run(&k, U32).expect("the copy runs");
    for lane in [0usize, 9, 77, 127] {
        for j in 0..8 {
            assert_eq!(
                out[lane * 8 + j],
                expected(lane, j, (128, 128), 16),
                "{lane}/{j}"
            );
        }
    }
}

#[test]
fn a_source_written_without_its_proxy_fence_is_refused() {
    let unfenced = Build {
        fenced: false,
        ..plain()
    };
    let k = build(cp_at(WIDE, layout(Some(128), 256), 0, 0), 0, 8, &unfenced);
    assert_eq!(
        run(&k, U32),
        Err(KernelTrap::MissingProxyFence { alloc: 0 })
    );
    // control: the same kernel with the fence runs
    let ok = build(cp_at(WIDE, layout(Some(128), 256), 0, 0), 0, 8, &plain());
    assert!(run(&ok, U32).is_ok());
}

#[test]
fn a_source_word_the_copy_has_read_is_in_flight_until_the_commit() {
    let write = Stmt::Store {
        place: alloc(0, u(0)),
        value: ScalarExpr::ConstInt(1, U32),
    };
    let b = Build {
        after: vec![write],
        ..plain()
    };
    let k = build(cp_at(WIDE, layout(Some(128), 128), 0, 0), 0, 8, &b);
    let r = run(&k, U32);
    assert!(
        r.is_err(),
        "a write to a source word before the commit is a hazard: {r:?}"
    );
    // control: a word the copy did not read (the walk reaches words 0..64 of a 256-word window; word 900 is outside it)
    let far = Stmt::Store {
        place: alloc(0, u(900)),
        value: ScalarExpr::ConstInt(1, U32),
    };
    let b = Build {
        after: vec![far],
        ..plain()
    };
    let k = build(cp_at(WIDE, layout(Some(128), 128), 0, 0), 0, 8, &b);
    assert!(run(&k, U32).is_ok(), "{:?}", run(&k, U32));
}

#[test]
fn a_source_of_elements_wider_than_32_bits_is_refused_by_name() {
    let b = Build {
        elem: U64,
        ..plain()
    };
    let k = build(cp_at(WIDE, layout(Some(128), 256), 0, 0), 0, 8, &b);
    match run(&k, U64) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("wider than 32 bits"), "{why}"),
        other => panic!("want a refusal by name, got {other:?}"),
    }
}

/// One copy over a two-block cluster, on thread 0, with a source and 32 columns of tensor memory.
fn two_block_kernel(two_block: bool) -> KernelFn {
    let cp = Stmt::Tcgen05Cp {
        shape: NARROW,
        unpack: None,
        src: alloc(0, u(0)),
        layout: layout(Some(16), 128),
        d: 1,
        d_col: u(0),
        two_block,
    };
    let thread0 = ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0)));
    let decl =
        |name, space, len| AllocDecl::new(name, space, ElementKind::F32, Extent::Static(len));
    KernelFn::new(
        "cp2",
        ElementKind::F32,
        vec![],
        vec![],
        Block(vec![Stmt::If {
            cond: thread0,
            then: Block(vec![cp]),
            els: Block(vec![]),
        }]),
    )
    .with_launch(
        LaunchShape::new([128, 1, 1], [2, 1, 1])
            .with_subgroup(32, 32)
            .with_cluster([2, 1, 1]),
    )
    .with_allocs(vec![
        decl("source", MemorySpace::Shared, 512),
        decl("tmem", MemorySpace::Tensor, 128 * 32),
    ])
}

#[test]
fn a_two_block_copy_is_refused_by_name() {
    match run_launch(&two_block_kernel(true), &mut []) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("cta_group::2"), "{why}"),
        other => panic!("want a refusal by name, got {other:?}"),
    }
    // control: the same kernel with one block is not refused for that
    let one = run_launch(&two_block_kernel(false), &mut []);
    assert!(
        !matches!(&one, Err(KernelTrap::Unsupported(w)) if w.contains("cta_group::2")),
        "{one:?}"
    );
}
