// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The AMD matrix atoms in the launch interpreter** (ROADMAP U114). Every built atom runs: each lane loads its A, B
//! and C fragments out of the host's logical matrices (placed by `MmaAtom::id`, whose tables `amd_mma_atoms.rs` holds
//! against AMD's calculator), and every lane's D fragment is compared with a plain loop over the blocks. So a wrong
//! block stride, a block reading another block's operand, or a replicated input gathered wrongly shows as a wrong
//! number.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::mma::{MmaAtom, MmaAtomError};
use unpopped::mma_amd::amd_instructions;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

/// Element `v` of this lane's `n` values, in a buffer holding every lane's in turn.
fn lane(v: u32, n: u32) -> ScalarExpr {
    ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(
            Box::new(ScalarExpr::Local(0)),
            Box::new(u(i64::from(n))),
        )),
        Box::new(u(i64::from(v))),
    )
}

fn frag(alloc: u32, v: u32) -> Place {
    Place::Alloc {
        alloc,
        index: u(i64::from(v)),
    }
}

fn logical(buffer: u32, v: u32, n: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![lane(v, n)],
    }
}

/// Copy `n` elements of type `ty` from `from` to `to`, each through a fresh local.
fn copy(
    ty: ElementKind,
    n: u32,
    from: impl Fn(u32) -> Place,
    to: impl Fn(u32) -> Place,
    locals: &mut Vec<LocalDecl>,
    body: &mut Vec<Stmt>,
) {
    for v in 0..n {
        let local = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        body.push(Stmt::Load {
            local,
            place: from(v),
        });
        body.push(Stmt::Store {
            place: to(v),
            value: ScalarExpr::Local(local),
        });
    }
}

/// The four fragment allocations `a`, `b`, `c` and `d`.
fn allocs(tys: [ElementKind; 4], vals: [u32; 4]) -> Vec<AllocDecl> {
    let names = ["a", "b", "c", "d"];
    (0..4)
        .map(|i| {
            let extent = Extent::Static(vals[i]);
            AllocDecl::new(names[i], MemorySpace::Private, tys[i], extent)
        })
        .collect()
}

fn kernel(atom: &MmaAtom) -> KernelFn {
    let (ta, tb, tacc) = atom.dtypes();
    let vals = [0, 1, 2, 2].map(|w| atom.values(w));
    let tys = [ta, tb, tacc, tacc];
    let mut locals = vec![LocalDecl::scalar(U32)];
    let mut body = vec![Stmt::Let {
        local: 0,
        init: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
    }];
    for which in 0..3u32 {
        let (ty, n) = (tys[which as usize], vals[which as usize]);
        let from = |v| logical(which, v, n);
        copy(ty, n, from, |v| frag(which, v), &mut locals, &mut body);
    }
    body.push(Stmt::Mma {
        atom: atom.clone(),
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        extra: vec![],
    });
    let to = |v| logical(3, v, vals[3]);
    copy(tacc, vals[3], |v| frag(3, v), to, &mut locals, &mut body);
    let buffer = |name, ty, role| Param::buffer(name, ty, role, Some(1));
    KernelFn::new(
        "amd_mma",
        tacc,
        vec![
            buffer("fa", ta, BufferRole::Read),
            buffer("fb", tb, BufferRole::Read),
            buffer("fc", tacc, BufferRole::Read),
            buffer("fd", tacc, BufferRole::ReadWrite),
        ],
        locals,
        Block(body),
    )
    .with_launch(
        LaunchShape::new([atom.lanes(), 1, 1], [1, 1, 1]).with_subgroup(atom.lanes(), atom.lanes()),
    )
    .with_allocs(allocs(tys, vals))
}

/// Small values, exact in every operand type here; unsigned types take `0..=4`.
fn val(ty: ElementKind, seed: u32, i: u32) -> i32 {
    let x = ((seed
        .wrapping_mul(2_654_435_761)
        .wrapping_add(i.wrapping_mul(40_503)))
        >> 7) as i32
        % 5;
    match ty {
        ElementKind::U8 | ElementKind::U4 => x.abs(),
        _ => x,
    }
}

fn buffer(ty: ElementKind, vals: &[i32]) -> TypedBuffer {
    let shape = [vals.len() as i64];
    match ty {
        ElementKind::I4 | ElementKind::U4 => {
            let small: Vec<i8> = vals.iter().map(|&v| v as i8).collect();
            TypedBuffer::from_sub_byte(ty, &shape, &small)
        }
        _ => {
            let wide: Vec<f64> = vals.iter().map(|&v| f64::from(v)).collect();
            TypedBuffer::from_f64_as(ty, &shape, &wide)
        }
    }
}

fn fragments(atom: &MmaAtom, which: usize, logical: &[i32]) -> Vec<i32> {
    let mut out = Vec::new();
    for lane in 0..atom.lanes() {
        for v in 0..atom.values(which) {
            out.push(logical[atom.id(which, lane, v).expect("a slot") as usize]);
        }
    }
    out
}

fn matrix(atom: &MmaAtom, which: usize, ty: ElementKind, seed: u32) -> Vec<i32> {
    let (r, c) = atom.dims(which);
    (0..r * c).map(|i| val(ty, seed, i)).collect()
}

/// `D = A.B + C`, block by block: block `b` takes `k` columns `b*k..` of `A` and columns `b*n..` of `B`/`C`.
fn reference(atom: &MmaAtom, a: &[i32], b: &[i32], c: &[i32]) -> Vec<i32> {
    let (m, n, k) = atom.mnk();
    let blocks = atom.blocks();
    let mut d = Vec::with_capacity(c.len());
    for col in 0..n * blocks {
        let block = col / n;
        for row in 0..m {
            let mut s = c[(row + m * col) as usize];
            for i in 0..k {
                s += a[(row + m * (block * k + i)) as usize] * b[(i + k * col) as usize];
            }
            d.push(s);
        }
    }
    d
}

#[test]
fn every_amd_atom_computes_d_block_by_block() {
    let mut ran = 0;
    for (arch, name, wave) in amd_instructions() {
        let atom = match MmaAtom::amd(arch, name, wave) {
            Err(MmaAtomError::Signedness(_)) => MmaAtom::amd_int(arch, name, wave, true, false),
            other => other,
        }
        .unwrap();
        let (ta, tb, tacc) = atom.dtypes();
        let (a, b, c) = (
            matrix(&atom, 0, ta, 1),
            matrix(&atom, 1, tb, 2),
            matrix(&atom, 2, ElementKind::I32, 3),
        );
        let want = fragments(&atom, 2, &reference(&atom, &a, &b, &c));
        let mut args = vec![
            KernelArg::Buffer(buffer(ta, &fragments(&atom, 0, &a))),
            KernelArg::Buffer(buffer(tb, &fragments(&atom, 1, &b))),
            KernelArg::Buffer(buffer(tacc, &fragments(&atom, 2, &c))),
            KernelArg::Buffer(buffer(tacc, &vec![0; want.len()])),
        ];
        run_launch(&kernel(&atom), &mut args).unwrap_or_else(|e| panic!("{}: {e:?}", atom.name()));
        let KernelArg::Buffer(out) = &args[3] else {
            panic!("fd is a buffer")
        };
        let got: Vec<i32> = out.to_f64_vec().iter().map(|&x| x as i32).collect();
        assert_eq!(got, want, "{}", atom.name());
        ran += 1;
    }
    assert_eq!(ran, amd_instructions().count());
}
