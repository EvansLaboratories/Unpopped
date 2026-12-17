// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The `.red` of `Stmt::Tcgen05Ld`** (`tcgen05.ld.red.{min,max}{.abs}{.NaN}`, ROADMAP U7): each thread reduces the
//! values it loaded to one. Interpreter and checker only; no emitter lowers it.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, Tcgen05Reduce,
    TmemShape, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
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

fn at(alloc: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc, index }
}

fn thread0(st: Stmt) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(tid()), Box::new(u(0))),
        then: Block(vec![st]),
        els: Block(vec![]),
    }
}

/// The element holding the 32-bit pattern `bits`.
fn lit(bits: u32, elem: ElementKind) -> ScalarExpr {
    match elem {
        U32 => ScalarExpr::ConstInt(i128::from(bits), U32),
        I32 => ScalarExpr::ConstInt(i128::from(bits as i32), I32),
        _ => ScalarExpr::Bitcast(Box::new(ScalarExpr::ConstInt(i128::from(bits), U32)), elem),
    }
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

/// The `Private` and `Tensor` allocations of [`kernel`], for `n` registers.
fn allocs(elem: ElementKind, n: u32) -> Vec<AllocDecl> {
    let decl = |name, space, n| AllocDecl::new(name, space, elem, Extent::Static(n));
    vec![
        decl("tmem", MemorySpace::Tensor, 128 * 32),
        decl("frag", MemorySpace::Private, n),
        decl("dst", MemorySpace::Private, n),
        decl("red", MemorySpace::Private, 1),
    ]
}

/// One warp: every thread stores `vals` into its own lane of tensor memory, loads them back with `red`, and writes
/// the reduced value to `out[t]`.
fn kernel(
    elem: ElementKind,
    vals: &[u32],
    shape: TmemShape,
    red: Option<Tcgen05Reduce>,
) -> KernelFn {
    let n = vals.len() as u32;
    let mut body = vec![
        thread0(Stmt::Tcgen05Alloc { d: 0, ncols: 32 }),
        Stmt::barrier(Scope::Block),
    ];
    body.extend(vals.iter().enumerate().map(|(i, &v)| Stmt::Store {
        place: at(1, u(i as i128)),
        value: lit(v, elem),
    }));
    body.extend(store_then_load(n, shape, red));
    let launch = LaunchShape::new([THREADS, 1, 1], [1, 1, 1]).with_subgroup(32, 32);
    let mut k = KernelFn::new(
        "red",
        elem,
        vec![Param::buffer("out", elem, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(elem)],
        Block(body),
    )
    .with_launch(launch);
    k.allocs = allocs(elem, n);
    k
}

/// Store the registers of `frag`, wait, load them back with `red`, write the result and free the columns.
fn store_then_load(n: u32, shape: TmemShape, red: Option<Tcgen05Reduce>) -> Vec<Stmt> {
    vec![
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
        Stmt::Tcgen05Ld {
            src: 0,
            col: u(0),
            count: n,
            dst: 2,
            shape,
            pack: false,
            red,
            compress: None,
        },
        Stmt::Load {
            local: 0,
            place: at(3, u(0)),
        },
        out_store(),
        Stmt::barrier(Scope::Block),
        thread0(Stmt::Tcgen05Dealloc { d: 0, ncols: 32 }),
    ]
}

/// `out[tid] = local 0`.
fn out_store() -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![tid()],
        },
        value: ScalarExpr::Local(0),
    }
}

fn red(max: bool, abs: bool, nan: bool) -> Option<Tcgen05Reduce> {
    Some(Tcgen05Reduce {
        max,
        abs,
        nan,
        dst: 3,
    })
}

/// Every thread's reduced value.
fn run(k: &KernelFn, elem: ElementKind) -> Result<Vec<u32>, KernelTrap> {
    check_kernel(k).expect("checks");
    let mut args = [KernelArg::Buffer(TypedBuffer::new(
        elem,
        vec![i64::from(THREADS)],
        vec![1],
        vec![0; 4 * THREADS as usize],
    ))];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn reduced(elem: ElementKind, vals: &[u32], r: Option<Tcgen05Reduce>) -> u32 {
    let out = run(&kernel(elem, vals, TmemShape::L32B32, r), elem).expect("runs");
    assert!(out.iter().all(|&v| v == out[0]), "{out:?}");
    out[0]
}

#[test]
fn a_float_reduces_to_its_min_or_max() {
    let v = [f(3.0), f(-5.0), f(2.0), f(1.0)];
    assert_eq!(reduced(F32, &v, red(true, false, false)), f(3.0));
    assert_eq!(reduced(F32, &v, red(false, false, false)), f(-5.0));
}

#[test]
fn abs_compares_and_returns_the_absolute_values() {
    let v = [f(3.0), f(-5.0), f(2.0), f(-1.0)];
    assert_eq!(reduced(F32, &v, red(true, true, false)), f(5.0));
    assert_eq!(reduced(F32, &v, red(false, true, false)), f(1.0));
}

#[test]
fn a_nan_is_skipped_unless_dot_nan_asks_for_it() {
    let v = [NAN, f(2.0), f(7.0), f(1.0)];
    assert_eq!(reduced(F32, &v, red(true, false, false)), f(7.0));
    assert_eq!(reduced(F32, &v, red(false, false, false)), f(1.0));
    assert_eq!(reduced(F32, &v, red(true, false, true)), NAN);
    assert_eq!(reduced(F32, &v, red(false, true, true)), NAN);
    let all = [NAN; 4];
    assert_eq!(reduced(F32, &all, red(true, false, false)), NAN);
}

#[test]
fn integers_compare_as_their_own_type() {
    let v = [3, (-5i32) as u32, 2, 1];
    assert_eq!(reduced(I32, &v, red(true, false, false)), 3);
    assert_eq!(reduced(I32, &v, red(false, false, false)), (-5i32) as u32);
    let w = [3, 0xffff_fffe, 2, 1];
    assert_eq!(reduced(U32, &w, red(true, false, false)), 0xffff_fffe);
    assert_eq!(reduced(U32, &w, red(false, false, false)), 1);
}

#[test]
fn the_reduction_spans_every_repetition() {
    // four .32x32b repetitions are one thread's four values; the reduction is over all of them
    let v = [f(1.0), f(9.0), f(4.0), f(2.0)];
    assert_eq!(reduced(F32, &v, red(true, false, false)), f(9.0));
}

#[test]
fn the_checker_refuses_what_ld_red_does_not_take() {
    let v = [f(1.0), f(2.0)];
    let refuses = |k: KernelFn| {
        matches!(
            check_kernel(&k),
            Err(KernelError::Tcgen05Unsupported { .. })
        )
    };
    let ok = kernel(F32, &v, TmemShape::L32B32, red(true, true, true));
    assert!(check_kernel(&ok).is_ok(), "the control");
    let split = TmemShape::L16B32X2 {
        upper: false,
        split_lanes: 16,
        split_cols: 0,
    };
    assert!(check_kernel(&kernel(F32, &v, split, red(true, false, false))).is_ok());
    let wide = TmemShape::L16B64 { upper: false };
    assert!(refuses(kernel(F32, &v, wide, red(true, false, false))));
    // .abs and .NaN are float-only
    assert!(
        check_kernel(&kernel(
            I32,
            &[1, 2],
            TmemShape::L32B32,
            red(true, false, false)
        ))
        .is_ok()
    );
    assert!(refuses(kernel(
        I32,
        &[1, 2],
        TmemShape::L32B32,
        red(true, true, false)
    )));
    assert!(refuses(kernel(
        U32,
        &[1, 2],
        TmemShape::L32B32,
        red(true, false, true)
    )));
    // the result is a Private allocation of the element type
    let mut bad = kernel(F32, &v, TmemShape::L32B32, red(true, false, false));
    bad.allocs[3].space = MemorySpace::Shared;
    assert!(refuses(bad));
    let mut bad = kernel(F32, &v, TmemShape::L32B32, red(true, false, false));
    bad.allocs[3].elem = U32;
    assert!(refuses(bad));
}

#[test]
fn an_unreduced_load_stores_no_red_in_its_text() {
    let ld = |red| Stmt::Tcgen05Ld {
        src: 0,
        col: u(0),
        count: 1,
        dst: 1,
        shape: TmemShape::L32B32,
        pack: false,
        red,
        compress: None,
    };
    assert!(!serde_json::to_string(&ld(None)).unwrap().contains("red"));
    let text = serde_json::to_string(&ld(red(true, false, false))).unwrap();
    assert!(text.contains("red"), "{text}");
    let back: Stmt = serde_json::from_str(&text).unwrap();
    assert_eq!(serde_json::to_string(&back).unwrap(), text);
}

/// The refusal text of the kernel's check, or `None` when it checks.
fn why(k: &KernelFn) -> Option<String> {
    match check_kernel(k) {
        Ok(()) => None,
        Err(KernelError::Tcgen05Unsupported { what }) => Some(what.to_string()),
        Err(other) => Some(format!("{other:?}")),
    }
}

#[test]
fn a_red_load_with_pack_is_refused_in_its_own_words() {
    let mut k = kernel(
        F32,
        &[f(1.0), f(2.0)],
        TmemShape::L32B32,
        red(true, false, false),
    );
    assert_eq!(why(&k), None, "the control");
    // a packed load reads into a 16-bit register side at least twice as long; the one thing wrong is the `.red`
    k.allocs[2] = AllocDecl::new(
        "dst",
        MemorySpace::Private,
        ElementKind::U16,
        Extent::Static(4),
    );
    for st in &mut k.body.0 {
        if let Stmt::Tcgen05Ld { pack, .. } = st {
            *pack = true;
        }
    }
    let why = why(&k).expect("refused");
    assert!(why.contains("a .red load with .pack::16b"), "{why}");
}

#[test]
fn a_red_over_a_two_byte_or_one_byte_element_is_refused_in_its_own_words() {
    // `.red` takes 32-bit elements only: f32, i32 and u32. A tensor-memory element of another width is refused before the
    // `.red` is looked at, in the rule for the tensor memory itself.
    for elem in [
        ElementKind::F16,
        ElementKind::Bf16,
        ElementKind::U16,
        ElementKind::I16,
        ElementKind::U8,
        ElementKind::I8,
    ] {
        let k = kernel(elem, &[1, 2], TmemShape::L32B32, red(true, false, false));
        let why = why(&k).unwrap_or_else(|| panic!("{elem:?} was admitted"));
        assert!(why.contains("not 32 bits"), "{elem:?}: {why}");
    }
}

#[test]
fn a_red_result_allocation_of_no_elements_or_a_launch_time_size_is_refused() {
    let mut k = kernel(
        F32,
        &[f(1.0), f(2.0)],
        TmemShape::L32B32,
        red(true, false, false),
    );
    // the generic allocation rule refuses a private allocation of no elements or of a launch-time size before the `.red` rule
    for extent in [Extent::Static(0), Extent::Param(0)] {
        k.allocs[3].extent = extent;
        assert_eq!(check_kernel(&k), Err(KernelError::AllocExtent { alloc: 3 }));
    }
}
