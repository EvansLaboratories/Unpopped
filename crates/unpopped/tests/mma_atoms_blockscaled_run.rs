// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The block-scaled `mma.sync` atoms run on the oracle**, scale fragments included: `D = (SF_A . A . B . SF_B) + C`, summed
//! per scale block of `k`, against a plain loop here. The fragment tables and scale ids are those of `mma_atoms_blockscaled.rs`
//! (CUTLASS `mma_traits_sm120.hpp`, single source). The scale codes are written here from the formats (`ue8m0`: exponent,
//! bias 127; `ue4m3`: 4 + 3 bits, bias 7), not taken from `cast_ref`.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::mma::{ExtraRole, MmaAtom};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{
    self, F4E2M1, F6E2M3, F6E3M2, F8E8M0, F8UE4M3, F32, Fp8E4M3FN as E4, Fp8E5M2 as E5, U32,
};

#[path = "support/mma_run.rs"]
#[allow(dead_code, reason = "shared helpers: each test file uses a subset")]
mod support;
use support::{Logical, Table, buffer, decode, fragments, logical};

fn k32(which: usize, lane: u32, i: u32) -> (u32, u32) {
    let (gid, tig) = (lane >> 2, lane % 4);
    match which {
        0 => (gid + 8 * ((i / 4) % 2), tig * 4 + (i % 4) + 16 * (i / 8)),
        1 => (tig * 4 + (i % 4) + 16 * (i / 4), gid),
        _ => (gid + 8 * (i / 2), tig * 2 + (i % 2)),
    }
}

fn k64(which: usize, lane: u32, i: u32) -> (u32, u32) {
    let (gid, tig) = (lane >> 2, lane % 4);
    match which {
        0 => (gid + 8 * ((i / 8) % 2), tig * 8 + i % 8 + 32 * (i / 16)),
        1 => (tig * 8 + i % 8 + 32 * (i / 8), gid),
        _ => (gid + 8 * (i / 2), tig * 2 + i % 2),
    }
}

/// Scale `i` of operand `seed`: one of 0.5, 1, 2, 4.
fn scale(seed: u32, i: u32) -> f64 {
    [0.5, 1.0, 2.0, 4.0][((i * 7 + i / 5 + seed) % 4) as usize]
}

fn code(sf: ElementKind, x: f64) -> u8 {
    let e = x.log2() as i32;
    match sf {
        F8E8M0 => (127 + e) as u8,
        _ => ((7 + e) << 3) as u8,
    }
}

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

/// Value `v` of this lane (local 0) in buffer `buffer`, which holds `vals[buffer]` values per lane.
fn slot(vals: &[u32], buffer: u32, v: u32) -> Place {
    let lane = ScalarExpr::Mul(
        Box::new(ScalarExpr::Local(0)),
        Box::new(u(vals[buffer as usize])),
    );
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Add(Box::new(lane), Box::new(u(v)))],
    }
}

/// Each lane copies its six fragments' worth of buffer slots into `Private` arrays, runs the atom and writes D.
fn kernel(atom: &MmaAtom) -> KernelFn {
    let (ta, tb, tacc) = atom.dtypes();
    let sf = atom.extras().next().expect("a scale operand").1;
    // allocations a, b, c, d, sfa, sfb; buffers likewise
    let tys = [ta, tb, tacc, tacc, sf, sf];
    let vals: Vec<u32> = [0, 1, 2, 2, 3, 4].map(|w| atom.values(w)).to_vec();
    let mut locals = vec![LocalDecl::scalar(U32)];
    let mut body = vec![Stmt::Let {
        local: 0,
        init: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
    }];
    let frag = |alloc: u32, v: u32| Place::Alloc { alloc, index: u(v) };
    let mut hop = |from: Place, to: Place, ty: ElementKind, body: &mut Vec<Stmt>| {
        let local = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        body.push(Stmt::Load { local, place: from });
        body.push(Stmt::Store {
            place: to,
            value: ScalarExpr::Local(local),
        });
    };
    for w in [0u32, 1, 2, 4, 5] {
        for v in 0..vals[w as usize] {
            hop(slot(&vals, w, v), frag(w, v), tys[w as usize], &mut body);
        }
    }
    body.push(Stmt::Mma {
        atom: atom.clone(),
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        extra: vec![4, 5],
    });
    for v in 0..vals[3] {
        hop(frag(3, v), slot(&vals, 3, v), tacc, &mut body);
    }
    KernelFn::new("mma", tacc, params(&tys), locals, Block(body))
        .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
        .with_allocs(allocs(&tys, &vals))
}

const NAMES: [&str; 6] = ["fa", "fb", "fc", "fd", "fsa", "fsb"];

/// The six buffer parameters; D (index 3) is written.
fn params(tys: &[ElementKind; 6]) -> Vec<Param> {
    (0..6)
        .map(|i| {
            let role = if i == 3 {
                BufferRole::ReadWrite
            } else {
                BufferRole::Read
            };
            Param::buffer(NAMES[i], tys[i], role, Some(1))
        })
        .collect()
}

/// The six `Private` fragment allocations.
fn allocs(tys: &[ElementKind; 6], vals: &[u32]) -> Vec<AllocDecl> {
    (0..6)
        .map(|i| {
            let len = Extent::Static(vals[i]);
            AllocDecl::new(NAMES[i], MemorySpace::Private, tys[i], len)
        })
        .collect()
}

/// `D = (SF_A . A . B . SF_B) + C` in a plain loop, one scale pair per block of `block` values of `k`.
fn reference(atom: &MmaAtom, l: &Logical, (sfa, sfb): (&[f64], &[f64]), block: u32) -> Vec<f64> {
    let (m, n, k) = atom.mnk();
    let kb = k / block;
    let mut want = vec![0.0; (m * n) as usize];
    for col in 0..n {
        for row in 0..m {
            let at = (row + m * col) as usize;
            want[at] = (0..k).fold(l.c[at], |s, i| {
                let b = i / block;
                s + sfa[(row + m * b) as usize]
                    * l.a[(row + m * i) as usize]
                    * l.b[(i + k * col) as usize]
                    * sfb[(b + kb * col) as usize]
            });
        }
    }
    want
}

/// The scale codes of the logical matrix `x`, in the order the 32 lanes hold them.
fn scale_buffer(atom: &MmaAtom, role: ExtraRole, x: &[f64]) -> KernelArg {
    let which = atom.extra_which(role).expect("a scale operand");
    let sf = atom.extras().next().expect("a scale operand").1;
    let bytes: Vec<u8> = (0..32)
        .flat_map(|lane| (0..atom.values(which)).map(move |v| (lane, v)))
        .map(|(lane, v)| code(sf, x[atom.id(which, lane, v).expect("an id") as usize]))
        .collect();
    let shape = vec![bytes.len() as i64];
    KernelArg::Buffer(TypedBuffer::new(sf, shape, vec![1], bytes))
}

fn runs(atom: &MmaAtom, table: Table, block: u32) {
    let name = atom.name();
    let (m, n, k) = atom.mnk();
    let (ta, tb, _) = atom.dtypes();
    let kb = k / block;
    let l = logical(atom);
    // SFA is `m x kb` column-major, SFB is `kb x n` column-major
    let sfa: Vec<f64> = (0..m * kb).map(|i| scale(1, i)).collect();
    let sfb: Vec<f64> = (0..kb * n).map(|i| scale(2, i)).collect();
    let want = reference(atom, &l, (&sfa, &sfb), block);
    let fc = fragments(table, 2, m, atom.values(2), &l.c);
    let mut args = vec![
        KernelArg::Buffer(buffer(ta, &fragments(table, 0, m, atom.values(0), &l.a))),
        KernelArg::Buffer(buffer(tb, &fragments(table, 1, k, atom.values(1), &l.b))),
        KernelArg::Buffer(buffer(F32, &fc)),
        KernelArg::Buffer(buffer(F32, &vec![0.0; fc.len()])),
        scale_buffer(atom, ExtraRole::ScaleA, &sfa),
        scale_buffer(atom, ExtraRole::ScaleB, &sfb),
    ];
    let kernel = kernel(atom);
    assert_eq!(check_kernel(&kernel), Ok(()), "{name}");
    run_launch(&kernel, &mut args).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    let KernelArg::Buffer(out) = &args[3] else {
        unreachable!("fd is a buffer")
    };
    let got: Vec<f64> = out.bytes.chunks(4).map(|b| decode(F32, b)).collect();
    assert_eq!(got, fragments(table, 2, m, atom.values(2), &want), "{name}");
}

#[test]
fn the_ue4m3_scaled_mxf4nvf4_atom_runs() {
    runs(&MmaAtom::nvidia_m16n8k64_mxf4nvf4_f32(F8UE4M3, 16), k64, 16);
}

#[test]
fn the_ue8m0_scaled_mxf4nvf4_atoms_run() {
    for block in [32, 16] {
        runs(
            &MmaAtom::nvidia_m16n8k64_mxf4nvf4_f32(F8E8M0, block),
            k64,
            block,
        );
    }
}

#[test]
fn the_ue8m0_scaled_mxf8f6f4_atoms_run() {
    let kinds = [E4, E5, F6E3M2, F6E2M3, F4E2M1];
    for a in kinds {
        for b in kinds {
            runs(&MmaAtom::nvidia_m16n8k32_mxf8f6f4_f32(a, b), k32, 32);
        }
    }
}

/// What the two-step NVFP4 GEMM gets wrong, if anything.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GemmFault {
    None,
    /// The second `k` step starts from `C` again, not from the first step's result.
    DropsCarry,
    /// The second `k` step reads the first step's block scales.
    StaleScales,
    /// The per-tensor scales are left out of the epilogue.
    NoGlobalScale,
}

/// The product of the two per-tensor `F32` scales of `a` and `b`.
const GLOBAL: f64 = 0.375;

/// Value `v` of this lane in buffer `w`, in `k` step `chunk`.
fn chunk_slot(vals: &[u32], w: u32, chunk: u32, v: u32) -> Place {
    let Place::Logical { buffer, mut coords } = slot(vals, w, v) else {
        unreachable!("a logical place")
    };
    let skip = u(chunk * 32 * vals[w as usize]);
    coords[0] = ScalarExpr::Add(Box::new(coords[0].clone()), Box::new(skip));
    Place::Logical { buffer, coords }
}

fn scaled_mma(atom: &MmaAtom) -> Stmt {
    Stmt::Mma {
        atom: atom.clone(),
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        extra: vec![4, 5],
    }
}

/// An `m16 x n8 x k128` NVFP4 GEMM: the `k64` atom twice, `D` carried into `C`, then the per-tensor scale. Every
/// operand buffer but `c` holds the two `k` steps one after the other.
fn nvfp4_gemm(atom: &MmaAtom, fault: GemmFault) -> KernelFn {
    let (ta, tb, tacc) = atom.dtypes();
    let sf = atom.extras().next().expect("a scale operand").1;
    let tys = [ta, tb, tacc, tacc, sf, sf];
    let vals: Vec<u32> = [0, 1, 2, 2, 3, 4].map(|w| atom.values(w)).to_vec();
    let mut locals = vec![LocalDecl::scalar(U32)];
    let mut body = vec![Stmt::Let {
        local: 0,
        init: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
    }];
    let frag = |alloc: u32, v: u32| Place::Alloc { alloc, index: u(v) };
    let mut hop = |from, to, ty, scaled: bool, body: &mut Vec<Stmt>| {
        let local = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        body.push(Stmt::Load { local, place: from });
        let mut value = ScalarExpr::Local(local);
        if scaled {
            value = ScalarExpr::Mul(Box::new(value), Box::new(ScalarExpr::Const(GLOBAL)));
        }
        body.push(Stmt::Store { place: to, value });
    };
    for v in 0..vals[2] {
        hop(slot(&vals, 2, v), frag(2, v), tacc, false, &mut body);
    }
    for step in 0..2 {
        for w in [0u32, 1, 4, 5] {
            let stale = fault == GemmFault::StaleScales && w >= 4;
            let chunk = if stale { 0 } else { step };
            for v in 0..vals[w as usize] {
                let from = chunk_slot(&vals, w, chunk, v);
                hop(from, frag(w, v), tys[w as usize], false, &mut body);
            }
        }
        body.push(scaled_mma(atom));
        if step == 0 && fault != GemmFault::DropsCarry {
            for v in 0..vals[3] {
                hop(frag(3, v), frag(2, v), tacc, false, &mut body);
            }
        }
    }
    for v in 0..vals[3] {
        let scaled = fault != GemmFault::NoGlobalScale;
        hop(frag(3, v), slot(&vals, 3, v), tacc, scaled, &mut body);
    }
    KernelFn::new("nvfp4_gemm", tacc, params(&tys), locals, Block(body))
        .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32))
        .with_allocs(allocs(&tys, &vals))
}

/// The second `k` step: the columns of `a` in reverse order, the same `b`.
fn second_step(atom: &MmaAtom, first: &Logical) -> Logical {
    let (m, _, k) = atom.mnk();
    let mut second = logical(atom);
    second.a = (0..k)
        .flat_map(|i| (0..m).map(move |row| (row, k - 1 - i)))
        .map(|(row, i)| first.a[(row + m * i) as usize])
        .collect();
    second
}

fn ue4m3(b: Vec<u8>) -> KernelArg {
    let shape = vec![b.len() as i64];
    KernelArg::Buffer(TypedBuffer::new(F8UE4M3, shape, vec![1], b))
}

fn run_nvfp4_gemm(fault: GemmFault) -> (Vec<f64>, Vec<f64>) {
    let atom = MmaAtom::nvidia_m16n8k64_mxf4nvf4_f32(F8UE4M3, 16);
    let (m, n, k) = atom.mnk();
    let (ta, tb, _) = atom.dtypes();
    let first = logical(&atom);
    let second = second_step(&atom, &first);
    let (mut fa, mut fb, mut sfa_args, mut sfb_args) = (vec![], vec![], vec![], vec![]);
    let mut want = first.c.clone();
    for (step, l) in [&first, &second].into_iter().enumerate() {
        let step = step as u32;
        let sfa: Vec<f64> = (0..m * 4).map(|i| scale(1 + step, i)).collect();
        let sfb: Vec<f64> = (0..4 * n).map(|i| scale(2 + 2 * step, i)).collect();
        let mut carried = logical(&atom);
        carried.a = l.a.clone();
        carried.c = want;
        want = reference(&atom, &carried, (&sfa, &sfb), 16);
        fa.extend(fragments(k64, 0, m, atom.values(0), &l.a));
        fb.extend(fragments(k64, 1, k, atom.values(1), &l.b));
        for (out, role, x) in [
            (&mut sfa_args, ExtraRole::ScaleA, &sfa),
            (&mut sfb_args, ExtraRole::ScaleB, &sfb),
        ] {
            let KernelArg::Buffer(buf) = scale_buffer(&atom, role, x) else {
                unreachable!("a buffer")
            };
            out.extend(buf.bytes);
        }
    }
    let fc = fragments(k64, 2, m, atom.values(2), &first.c);
    let mut args = vec![
        KernelArg::Buffer(buffer(ta, &fa)),
        KernelArg::Buffer(buffer(tb, &fb)),
        KernelArg::Buffer(buffer(F32, &fc)),
        KernelArg::Buffer(buffer(F32, &vec![0.0; fc.len()])),
        ue4m3(sfa_args),
        ue4m3(sfb_args),
    ];
    let kernel = nvfp4_gemm(&atom, fault);
    assert_eq!(check_kernel(&kernel), Ok(()), "{fault:?}");
    run_launch(&kernel, &mut args).unwrap_or_else(|e| panic!("{fault:?}: {e:?}"));
    let KernelArg::Buffer(out) = &args[3] else {
        unreachable!("fd is a buffer")
    };
    let got = out.bytes.chunks(4).map(|b| decode(F32, b)).collect();
    let want: Vec<f64> = want.iter().map(|x| x * GLOBAL).collect();
    (got, fragments(k64, 2, m, atom.values(2), &want))
}

#[test]
fn an_nvfp4_gemm_over_two_k_steps_runs() {
    let (got, want) = run_nvfp4_gemm(GemmFault::None);
    assert_eq!(got, want);
}

#[test]
fn a_wrong_nvfp4_gemm_gives_a_wrong_matrix() {
    for fault in [
        GemmFault::DropsCarry,
        GemmFault::StaleScales,
        GemmFault::NoGlobalScale,
    ] {
        let (got, want) = run_nvfp4_gemm(fault);
        assert_ne!(got, want, "{fault:?}");
    }
}
