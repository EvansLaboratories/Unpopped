// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The `.spcompress` of `Stmt::Tcgen05Ld`** (`tcgen05.ld.spcompress`, ROADMAP U7): each thread keeps two of every
//! four values it loads and indexes them. Interpreter and checker only; no emitter lowers it. Expected values are
//! worked by hand from the rule in `Tcgen05Compress`, not from the oracle's own helper.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, Tcgen05Compress,
    Tcgen05Reduce, TmemShape, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, I32, U32};

const NAN: u32 = 0x7fff_ffff;
const THREADS: u32 = 32;

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(alloc: u32, index: i128) -> Place {
    Place::Alloc {
        alloc,
        index: u(index),
    }
}

fn thread0(body: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0))),
        then: Block(body),
        els: Block(vec![]),
    }
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

fn lit(bits: u32) -> ScalarExpr {
    ScalarExpr::Bitcast(Box::new(ScalarExpr::ConstInt(i128::from(bits), U32)), F32)
}

/// What the kernel stores for thread 0: the kept values, the index words, and the `.red` value (when asked).
struct Out {
    kept: Vec<u32>,
    words: Vec<u32>,
    red: u32,
}

fn words_for(n: u32) -> u32 {
    n.div_ceil(32)
}

/// Allocations: tensor memory, the loaded registers, the kept values, the index words, the `.red` result.
fn allocs(n: u32, dst_len: u32, mdata_len: u32) -> Vec<AllocDecl> {
    let d = |name, space, elem, n| AllocDecl::new(name, space, elem, Extent::Static(n));
    vec![
        d("tmem", MemorySpace::Tensor, F32, 128 * 64),
        d("frag", MemorySpace::Private, F32, n),
        d("kept", MemorySpace::Private, F32, dst_len),
        d("mdata", MemorySpace::Private, U32, mdata_len),
        d("red", MemorySpace::Private, F32, 1),
    ]
}

fn load(count: u32, compress: Option<Tcgen05Compress>, red: Option<Tcgen05Reduce>) -> Stmt {
    Stmt::Tcgen05Ld {
        src: 0,
        col: u(0),
        count,
        dst: 2,
        shape: TmemShape::L32B32,
        pack: false,
        red,
        compress,
    }
}

/// Copy `len` elements of allocation `a` to `out[base ..]` as bit patterns, from thread 0, each through a new local.
fn copy_out(
    a: u32,
    len: u32,
    base: u32,
    elem: ElementKind,
    locals: &mut Vec<LocalDecl>,
) -> Vec<Stmt> {
    let mut v = Vec::new();
    for i in 0..len {
        let local = locals.len() as u32;
        locals.push(LocalDecl::scalar(elem));
        v.push(Stmt::Load {
            local,
            place: at(a, i128::from(i)),
        });
        let value = ScalarExpr::Local(local);
        v.push(Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![u(i128::from(base + i))],
            },
            value: if elem == F32 {
                ScalarExpr::Bitcast(Box::new(value), U32)
            } else {
                value
            },
        });
    }
    v
}

fn kernel(vals: &[u32], compress: Option<Tcgen05Compress>, red: Option<Tcgen05Reduce>) -> KernelFn {
    let n = vals.len() as u32;
    let mut body = vec![
        thread0(vec![Stmt::Tcgen05Alloc { d: 0, ncols: 64 }]),
        Stmt::barrier(Scope::Block),
    ];
    body.extend(vals.iter().enumerate().map(|(i, &v)| Stmt::Store {
        place: at(1, i as i128),
        value: lit(v),
    }));
    body.extend([
        Stmt::Tcgen05St {
            dst: 0,
            col: u(0),
            count: n,
            src: 1,
            shape: TmemShape::L32B32,
            pack: false,
        },
        Stmt::Tcgen05WaitSt,
        Stmt::barrier(Scope::Block),
        Stmt::Store {
            place: at(4, 0),
            value: lit(0),
        },
        load(n, compress, red),
    ]);
    let mut locals = Vec::new();
    let mut out = copy_out(2, n / 2, 0, F32, &mut locals);
    out.extend(copy_out(3, words_for(n), n / 2, U32, &mut locals));
    out.extend(copy_out(4, 1, n / 2 + words_for(n), F32, &mut locals));
    body.push(thread0(out));
    body.extend([
        Stmt::barrier(Scope::Block),
        thread0(vec![Stmt::Tcgen05Dealloc { d: 0, ncols: 64 }]),
    ]);
    let launch = LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let mut k = KernelFn::new(
        "spcompress",
        F32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        locals,
        Block(body),
    )
    .with_launch(launch);
    k.allocs = allocs(n, n / 2, words_for(n));
    k
}

fn run(k: &KernelFn, n: u32) -> Out {
    check_kernel(k).expect("checks");
    let total = (n / 2 + words_for(n) + 1) as usize;
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        U32,
        vec![total as i64],
        vec![1],
        vec![0; 4 * total],
    ))];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    let w: Vec<u32> = b
        .bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let h = (n / 2) as usize;
    Out {
        kept: w[..h].to_vec(),
        words: w[h..h + words_for(n) as usize].to_vec(),
        red: w[total - 1],
    }
}

fn comp(max: bool, abs: bool) -> Option<Tcgen05Compress> {
    Some(Tcgen05Compress { max, abs, mdata: 3 })
}

fn compressed(vals: &[f32], max: bool, abs: bool) -> Out {
    let bits: Vec<u32> = vals.iter().map(|&v| f(v)).collect();
    run(&kernel(&bits, comp(max, abs), None), bits.len() as u32)
}

/// The index word of kept columns `idx` (each 0 to 3, kept value `j` in bits `2 j`).
fn word(idx: &[u32]) -> u32 {
    idx.iter().enumerate().map(|(j, &i)| i << (2 * j)).sum()
}

#[test]
fn max_keeps_the_two_largest_in_column_order() {
    let o = compressed(&[1.0, -7.0, 3.0, 0.0], true, false);
    assert_eq!(o.kept, [f(1.0), f(3.0)]);
    assert_eq!(o.words, [word(&[0, 2])]);
}

#[test]
fn min_keeps_the_two_smallest() {
    let o = compressed(&[1.0, -7.0, 3.0, 0.0], false, false);
    assert_eq!(o.kept, [f(-7.0), f(0.0)]);
    assert_eq!(o.words, [word(&[1, 3])]);
}

#[test]
fn abs_compares_magnitudes_and_stores_the_values_as_loaded() {
    let v = [1.0, -7.0, 3.0, 0.5];
    let o = compressed(&v, true, true);
    assert_eq!(o.kept, [f(-7.0), f(3.0)]);
    assert_eq!(o.words, [word(&[1, 2])]);
    let o = compressed(&v, false, true);
    assert_eq!(o.kept, [f(1.0), f(0.5)]);
    assert_eq!(o.words, [word(&[0, 3])]);
}

#[test]
fn groups_are_four_consecutive_columns_and_indices_are_within_the_group() {
    // group 0 keeps columns 1, 2; group 1 keeps columns 0, 3 (indices 0 and 3 of its group)
    let o = compressed(&[0.0, 9.0, 8.0, 1.0, 7.0, 1.0, 2.0, 6.0], true, false);
    assert_eq!(o.kept, [f(9.0), f(8.0), f(7.0), f(6.0)]);
    assert_eq!(o.words, [word(&[1, 2, 0, 3])]);
}

#[test]
fn sixteen_kept_values_fill_a_word_and_the_next_starts_the_second() {
    // 64 columns: 32 kept; every group is [4, 3, 2, 1] so columns 0 and 1 are kept, then repeat [1, 2, 3, 4] once
    let mut v = [4.0, 3.0, 2.0, 1.0].repeat(15);
    v.extend([1.0, 2.0, 3.0, 4.0]);
    let o = compressed(&v, true, false);
    assert_eq!(o.kept.len(), 32);
    assert_eq!(o.words, [0x4444_4444, 0xe444_4444]);
}

/// Equal values keep the lower column first, so a tie at the cut keeps the earlier of the tied columns (max and min alike), and an
/// all-equal group keeps its first two.
#[test]
fn a_tie_at_the_cut_keeps_the_lower_column() {
    let o = compressed(&[5.0, 3.0, 3.0, 1.0], true, false);
    assert_eq!(o.kept, [f(5.0), f(3.0)]);
    assert_eq!(o.words, [word(&[0, 1])]);
    let o = compressed(&[1.0, 3.0, 3.0, 5.0], false, false);
    assert_eq!(o.kept, [f(1.0), f(3.0)]);
    assert_eq!(o.words, [word(&[0, 1])]);
    let o = compressed(&[2.0, 2.0, 2.0, 2.0], true, false);
    assert_eq!(o.words, [word(&[0, 1])]);
    // magnitudes tie too: -3 and 3 under .abs
    let o = compressed(&[0.0, -3.0, 3.0, 1.0], true, true);
    assert_eq!(o.kept, [f(-3.0), f(3.0)]);
    assert_eq!(o.words, [word(&[1, 2])]);
}

#[test]
fn a_nan_is_always_kept() {
    let n = f32::from_bits(NAN);
    let o = compressed(&[n, 1.0, 2.0, 3.0], true, false);
    assert_eq!(o.kept, [NAN, f(3.0)]);
    assert_eq!(o.words, [word(&[0, 3])]);
    let o = compressed(&[n, 1.0, 2.0, 3.0], false, false);
    assert_eq!(o.kept, [NAN, f(1.0)]);
    assert_eq!(o.words, [word(&[0, 1])]);
    let o = compressed(&[5.0, n, n, 6.0], true, false);
    assert_eq!(o.kept, [NAN, NAN]);
    assert_eq!(o.words, [word(&[1, 2])]);
}

#[test]
fn negative_zero_orders_below_positive_zero() {
    // min over [+0, -0, 5, -3]: -3 and -0 (column 1), not +0 (column 0)
    let o = compressed(&[0.0, -0.0, 5.0, -3.0], false, false);
    assert_eq!(o.kept, [f(-0.0), f(-3.0)]);
    assert_eq!(o.words, [word(&[1, 3])]);
}

#[test]
fn red_reduces_the_loaded_values_with_the_same_operator() {
    let v: Vec<u32> = [1.0, -7.0, 3.0, 0.5].iter().map(|&x| f(x)).collect();
    let red = |max, abs| {
        Some(Tcgen05Reduce {
            max,
            abs,
            nan: false,
            dst: 4,
        })
    };
    let o = run(&kernel(&v, comp(true, true), red(true, true)), 4);
    assert_eq!(o.red, f(7.0));
    assert_eq!(o.kept, [f(-7.0), f(3.0)]);
    let o = run(&kernel(&v, comp(false, false), red(false, false)), 4);
    assert_eq!(o.red, f(-7.0));
    assert_eq!(o.kept, [f(-7.0), f(0.5)]);
}

fn refused(edit: impl Fn(&mut KernelFn)) -> bool {
    let v = [f(1.0); 8];
    let mut k = kernel(&v, comp(true, false), None);
    edit(&mut k);
    check_kernel(&k).is_err()
}

fn ld_mut(k: &mut KernelFn) -> &mut Stmt {
    k.body
        .0
        .iter_mut()
        .find(|s| matches!(s, Stmt::Tcgen05Ld { .. }))
        .expect("a load")
}

#[test]
fn the_checker_applies_the_spcompress_rules() {
    let v = [f(1.0); 8];
    let ok = kernel(&v, comp(true, false), None);
    assert!(check_kernel(&ok).is_ok());
    // .num below 4
    let small = [f(1.0); 2];
    assert!(check_kernel(&kernel(&small, comp(true, false), None)).is_err());
    // a kept-value side one element short
    assert!(refused(|k| k.allocs[2].extent = Extent::Static(3)));
    // no index side, or one too small for 64 columns
    assert!(refused(|k| k.allocs[3].extent = Extent::Static(0)));
    let big = [f(1.0); 64];
    assert!(check_kernel(&kernel(&big, comp(true, false), None)).is_ok());
    let mut k = kernel(&big, comp(true, false), None);
    k.allocs[3].extent = Extent::Static(1);
    assert!(check_kernel(&k).is_err(), "64 columns need two index words");
    // an index side of the wrong type
    assert!(refused(|k| k.allocs[3].elem = I32));
    // .pack::16b
    assert!(refused(|k| {
        if let Stmt::Tcgen05Ld { pack, .. } = ld_mut(k) {
            *pack = true;
        }
    }));
    // .red with another operator or .abs
    let mut k = kernel(
        &v,
        comp(true, false),
        Some(Tcgen05Reduce {
            max: false,
            abs: false,
            nan: false,
            dst: 4,
        }),
    );
    assert!(check_kernel(&k).is_err(), "red min with compress max");
    if let Stmt::Tcgen05Ld { red: Some(r), .. } = ld_mut(&mut k) {
        r.max = true;
        r.abs = true;
    }
    assert!(check_kernel(&k).is_err(), "red .abs with compress without");
}

#[test]
fn an_uncompressed_load_stores_no_compress_in_its_text() {
    let ld = |c| load(4, c, None);
    assert!(
        !serde_json::to_string(&ld(None))
            .unwrap()
            .contains("compress")
    );
    let text = serde_json::to_string(&ld(comp(true, true))).unwrap();
    assert!(text.contains("compress"), "{text}");
    let back: Stmt = serde_json::from_str(&text).unwrap();
    assert_eq!(back, ld(comp(true, true)));
}

/// A bare load of `count` columns of `elem` with the given shape, pack and compress: the tensor allocation, a `dst` of
/// ample size, and the index side `mdata` (a `Private` `U32` word unless the caller edits it).
fn bare_load(
    elem: ElementKind,
    count: u32,
    edit: impl Fn(&mut Stmt, &mut Vec<AllocDecl>),
) -> KernelFn {
    let d = |name, space, e, n| AllocDecl::new(name, space, e, Extent::Static(n));
    let mut allocs = vec![
        d("tmem", MemorySpace::Tensor, elem, 128 * 64),
        d("dst", MemorySpace::Private, elem, 64),
        d("mdata", MemorySpace::Private, U32, 4),
    ];
    let mut ld = Stmt::Tcgen05Ld {
        src: 0,
        col: u(0),
        count,
        dst: 1,
        shape: TmemShape::L32B32,
        pack: false,
        red: None,
        compress: Some(Tcgen05Compress {
            max: true,
            abs: false,
            mdata: 2,
        }),
    };
    edit(&mut ld, &mut allocs);
    let launch = LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let mut k = KernelFn::new(
        "bare",
        F32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(vec![
            thread0(vec![Stmt::Tcgen05Alloc { d: 0, ncols: 64 }]),
            ld,
        ]),
    )
    .with_launch(launch);
    k.allocs = allocs;
    k
}

/// The checker refuses the load, and the refusal is the `.spcompress` rule's (not some other rule's).
fn names_spcompress(k: &KernelFn) -> bool {
    matches!(
        check_kernel(k),
        Err(KernelError::Tcgen05Unsupported { what }) if what.contains(".spcompress")
    )
}

/// Each rule of the `.spcompress` load is the checker's own refusal, shown by the message and not only by an error.
#[test]
fn each_spcompress_rule_refuses_in_its_own_words() {
    let nothing = |_: &mut Stmt, _: &mut Vec<AllocDecl>| {};
    assert_eq!(check_kernel(&bare_load(F32, 8, nothing)), Ok(()));
    // the shape
    let shape = |s: &mut Stmt, _: &mut Vec<AllocDecl>| {
        if let Stmt::Tcgen05Ld { shape, .. } = s {
            *shape = TmemShape::L16B64 { upper: false };
        }
    };
    assert!(names_spcompress(&bare_load(F32, 8, shape)));
    // the element type
    assert!(names_spcompress(&bare_load(U32, 8, nothing)));
    // `.num`
    assert!(names_spcompress(&bare_load(F32, 2, nothing)));
    // the index side: another space, another type
    let shared = |_: &mut Stmt, a: &mut Vec<AllocDecl>| a[2].space = MemorySpace::Shared;
    assert!(names_spcompress(&bare_load(F32, 8, shared)));
    let typed = |_: &mut Stmt, a: &mut Vec<AllocDecl>| a[2].elem = I32;
    assert!(names_spcompress(&bare_load(F32, 8, typed)));
    // `.pack::16b`: the 16-bit destination makes the rest of the load valid, so only this rule is left to refuse
    let pack = |s: &mut Stmt, a: &mut Vec<AllocDecl>| {
        if let Stmt::Tcgen05Ld { pack, .. } = s {
            *pack = true;
        }
        a[1].elem = ElementKind::F16;
    };
    assert!(names_spcompress(&bare_load(F32, 8, pack)));
}
