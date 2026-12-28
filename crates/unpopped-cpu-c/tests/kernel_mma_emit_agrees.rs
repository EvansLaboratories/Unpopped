// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serialized thread-loop C of a `Stmt::Mma` agrees with the launch interpreter** (ROADMAP U7 S2). A warp of 32
//! lanes stores A, B and C fragments in `Private` arrays, the MMA runs, and each lane writes its D fragment out. The
//! C gathers and scatters through id tables baked from the atom (`MmaAtom::id`), forms `D = A.B + C` in `double` (or
//! `long long`), and is compiled with a real host C compiler and compared byte for byte with `run_launch`.
//!
//! Atoms are data, so besides the shipped s8 atom a **toy `F32` atom with the PTX m16n8k16 layouts** exercises the
//! float path (the shipped f16 and bf16 atoms have no C element type here and are refused with a typed error).

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::mma::{AtomSpec, MmaAtom};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped_vocab::ElementKind;
use unpopped_vocab::layout_algebra::Layout;

#[path = "support/cc.rs"]
mod cc;
// The shared compile-and-run drivers; this file uses a subset of them.
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[allow(
    dead_code,
    reason = "the shared support module is included whole by #[path]; each test file uses a subset of it"
)]
#[path = "support/launch_run.rs"]
mod launch_run;
use launch_run::agree_launch;

const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn at(lane: &ScalarExpr, vals: u32, v: u32) -> ScalarExpr {
    ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(
            Box::new(lane.clone()),
            Box::new(u(i64::from(vals))),
        )),
        Box::new(u(i64::from(v))),
    )
}

fn buf(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn frag(alloc: u32, v: u32) -> Place {
    Place::Alloc {
        alloc,
        index: u(i64::from(v)),
    }
}

/// Copy `vals` slots of buffer `which` into `Private` array `which`; return the statements.
fn copy_in(which: u32, ty: ElementKind, vals: u32, locals: &mut Vec<LocalDecl>) -> Vec<Stmt> {
    let lane = ScalarExpr::Local(0);
    let mut out = Vec::new();
    for v in 0..vals {
        let l = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        out.push(Stmt::Load {
            local: l,
            place: buf(which, at(&lane, vals, v)),
        });
        out.push(Stmt::Store {
            place: frag(which, v),
            value: ScalarExpr::Local(l),
        });
    }
    out
}

/// The four `Private` fragment arrays: A, B, C and D.
fn fragment_allocs(atom: &MmaAtom) -> Vec<AllocDecl> {
    let (ta, tb, tacc) = atom.dtypes();
    let tys = [ta, tb, tacc, tacc];
    let lens = [
        atom.values(0),
        atom.values(1),
        atom.values(2),
        atom.values(2),
    ];
    (0..4)
        .map(|i| {
            AllocDecl::new(
                ["a", "b", "c", "d"][i],
                MemorySpace::Private,
                tys[i],
                Extent::Static(lens[i]),
            )
        })
        .collect()
}

/// Write the D fragment (`Private` array 3) to buffer 3.
fn copy_out(ty: ElementKind, vals: u32, locals: &mut Vec<LocalDecl>) -> Vec<Stmt> {
    let mut out = Vec::new();
    for v in 0..vals {
        let l = locals.len() as u32;
        locals.push(LocalDecl::scalar(ty));
        out.push(Stmt::Load {
            local: l,
            place: frag(3, v),
        });
        out.push(Stmt::Store {
            place: buf(3, at(&ScalarExpr::Local(0), vals, v)),
            value: ScalarExpr::Local(l),
        });
    }
    out
}

fn kernel(atom: &MmaAtom) -> KernelFn {
    let (ta, tb, tacc) = atom.dtypes();
    let vals = [atom.values(0), atom.values(1), atom.values(2)];
    let tys = [ta, tb, tacc];
    let allocs = fragment_allocs(atom);
    let mut locals = vec![LocalDecl::scalar(U32)];
    let mut body = vec![Stmt::Let {
        local: 0,
        init: ScalarExpr::Exec(ExecId::ThreadIdx(0)),
    }];
    for w in 0..3 {
        body.extend(copy_in(w as u32, tys[w], vals[w], &mut locals));
    }
    body.push(Stmt::Mma {
        atom: atom.clone(),
        a: 0,
        b: 1,
        c: 2,
        d: 3,
        extra: vec![],
    });
    body.extend(copy_out(tacc, vals[2], &mut locals));
    let mut k = KernelFn::new(
        "mma",
        tacc,
        vec![
            Param::buffer("fa", ta, BufferRole::Read, Some(1)),
            Param::buffer("fb", tb, BufferRole::Read, Some(1)),
            Param::buffer("fc", tacc, BufferRole::Read, Some(1)),
            Param::buffer("fd", tacc, BufferRole::ReadWrite, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_allocs(allocs);
    k.launch = Some(
        LaunchShape::new([atom.lanes(), 1, 1], [1, 1, 1]).with_subgroup(atom.lanes(), atom.lanes()),
    );
    k
}

/// A small deterministic value in `-4..=4`, different per `(seed, i)`.
fn val(seed: u32, i: u32) -> i32 {
    ((seed
        .wrapping_mul(2_654_435_761)
        .wrapping_add(i.wrapping_mul(40_503)))
        >> 7) as i32
        % 9
        - 4
}

/// The `F16` pattern of a small multiple of 0.125 (exactly representable, so no rounding is needed).
fn f16_bits(x: f32) -> u16 {
    if x == 0.0 {
        return 0;
    }
    let b = x.to_bits();
    let (sign, exp, mant) = (
        (b >> 16) & 0x8000,
        ((b >> 23) & 0xFF) as i32 - 127 + 15,
        b & 0x7F_FFFF,
    );
    assert!(
        exp > 0 && mant & 0x1FFF == 0,
        "{x} is not a normal F16 value"
    );
    (sign | ((exp as u32) << 10) | (mant >> 13)) as u16
}

/// The bytes of the small multiple `v / 8` (or of `v` itself for an integer type) as `ty`.
fn encode(ty: ElementKind, v: i32) -> Vec<u8> {
    match ty {
        ElementKind::I8 => (v as i8).to_le_bytes().to_vec(),
        ElementKind::I32 => v.to_le_bytes().to_vec(),
        ElementKind::F32 => (v as f32 * 0.125).to_le_bytes().to_vec(),
        ElementKind::F64 => (f64::from(v) * 0.125).to_le_bytes().to_vec(),
        ElementKind::F16 => f16_bits(v as f32 * 0.125).to_le_bytes().to_vec(),
        ElementKind::Bf16 => ((v as f32 * 0.125).to_bits() >> 16).to_le_bytes()[..2].to_vec(),
        other => panic!("no host encoder for {other:?}"),
    }
}

fn buffer(ty: ElementKind, seed: u32, len: u32) -> TypedBuffer {
    let bytes: Vec<u8> = (0..len).flat_map(|i| encode(ty, val(seed, i))).collect();
    TypedBuffer::new(ty, vec![i64::from(len)], vec![1], bytes)
}

fn args(atom: &MmaAtom) -> Vec<KernelArg> {
    let (ta, tb, tacc) = atom.dtypes();
    let n = |w| atom.lanes() * atom.values(w);
    vec![
        KernelArg::Buffer(buffer(ta, 1, n(0))),
        KernelArg::Buffer(buffer(tb, 2, n(1))),
        KernelArg::Buffer(buffer(tacc, 3, n(2))),
        KernelArg::Buffer(buffer(tacc, 0, n(2))),
    ]
}

fn leaves(modes: &[(i64, i64)]) -> Layout {
    let l: Vec<Layout> = modes
        .iter()
        .map(|&(s, d)| Layout::leaf(s, d).unwrap())
        .collect();
    Layout::from_modes(&l).unwrap()
}

/// The PTX m16n8k16 fragment layouts with `F32` operands and accumulator: atoms are data.
fn toy_f32_atom() -> MmaAtom {
    let a = leaves(&[(4, 32), (8, 1), (2, 16), (2, 8), (2, 128)]);
    let b = leaves(&[(4, 2), (8, 16), (2, 1), (2, 8)]);
    let c = leaves(&[(4, 32), (8, 1), (2, 16), (2, 8)]);
    MmaAtom::new(
        AtomSpec {
            name: "toy.m16n8k16.f32.f32",
            mnk: (16, 8, 16),
            dtypes: (ElementKind::F32, ElementKind::F32, ElementKind::F32),
            scope: Scope::Subgroup,
            lanes: 32,
        },
        [&a, &b, &c],
    )
    .unwrap()
}

#[test]
fn the_s8_atom_agrees_with_the_oracle() {
    let atom = MmaAtom::nvidia_m16n8k32_s8_s32();
    agree_launch("mma_s8", &kernel(&atom), args(&atom));
}

#[test]
fn a_float_atom_agrees_with_the_oracle() {
    let atom = toy_f32_atom();
    agree_launch("mma_f32", &kernel(&atom), args(&atom));
}

#[test]
fn a_float_atom_that_rounds_agrees_with_the_oracle() {
    // C = 2^24 + products of 0.125 multiples: the f32 sum is inexact, so the order and the single rounding matter
    let atom = toy_f32_atom();
    let mut a = args(&atom);
    let c: Vec<u8> = (0..32 * atom.values(2))
        .flat_map(|_| 16_777_216.0_f32.to_le_bytes())
        .collect();
    a[2] = KernelArg::Buffer(TypedBuffer::new(
        ElementKind::F32,
        vec![i64::from(32 * atom.values(2))],
        vec![1],
        c,
    ));
    agree_launch("mma_f32_round", &kernel(&atom), a);
}

/// A narrow-float atom (`F16` or `Bf16` operands, `F32` accumulator): the gather decodes each fragment element, the
/// product and the sum run in `double`, and the accumulator is rounded once (ROADMAP U26; the C refused it before).
#[test]
fn the_narrow_float_atoms_agree_with_the_oracle() {
    for (tag, atom) in [
        ("mma_f16", MmaAtom::nvidia_m16n8k16_f16_f32()),
        ("mma_bf16", MmaAtom::nvidia_m16n8k16_bf16_f32()),
    ] {
        use unpopped::backend::Backend;
        let k = kernel(&atom);
        let lowered = unpopped_cpu_c::CpuC.lower_kernel(&k);
        assert!(lowered.is_ok(), "{tag}: {lowered:?}");
        agree_launch(tag, &k, args(&atom));
    }
}

/// The tf32 atom: A and B are rounded to tf32 (ties away) before the products, in the oracle and in the generated C.
/// Inputs are `1 + j * 2^-13`, so the dropped mantissa bits change the answer (a plain `0.125` multiple would not).
#[test]
fn the_tf32_atom_agrees_with_the_oracle() {
    let atom = MmaAtom::nvidia_m16n8k8_tf32_f32();
    let tf = |seed: u32, len: u32| {
        let bytes: Vec<u8> = (0..len)
            .flat_map(|i| {
                let j = (seed * 7 + i * 5 + 3) % 16;
                let v = 1.0 + j as f32 * f32::powi(2.0, -13);
                (if (seed + i) % 3 == 0 { -v } else { v }).to_le_bytes()
            })
            .collect();
        KernelArg::Buffer(TypedBuffer::new(
            ElementKind::F32,
            vec![i64::from(len)],
            vec![1],
            bytes,
        ))
    };
    let n = |w| 32 * atom.values(w);
    let args = vec![
        tf(1, n(0)),
        tf(2, n(1)),
        KernelArg::Buffer(buffer(ElementKind::F32, 3, n(2))),
        KernelArg::Buffer(buffer(ElementKind::F32, 0, n(2))),
    ];
    agree_launch("mma_tf32", &kernel(&atom), args);
}

/// The AMD atoms (ROADMAP U114): blocked ones (each block takes its own `A` columns), replicated inputs (every copy
/// holds the same value here), and narrow accumulators (encoded once from the `double` sum). The `F16`/`Bf16` values
/// are multiples of 0.125 with `|v| <= 0.5`, so every sum is exact and both sides round nothing but the last step.
#[test]
fn the_amd_atoms_agree_with_the_oracle() {
    use unpopped::mma_amd::AmdArch;
    for (tag, arch, name, wave) in [
        ("amd_i8_blocked", AmdArch::Cdna1, "v_mfma_i32_32x32x4i8", 64),
        (
            "amd_f16_16b",
            AmdArch::Cdna3,
            "v_mfma_f32_4x4x4_16b_f16",
            64,
        ),
        ("amd_f64_4b", AmdArch::Cdna2, "v_mfma_f64_4x4x4f64", 64),
        ("amd_f16_acc", AmdArch::Rdna3, "v_wmma_f16_16x16x16_f16", 64),
        (
            "amd_bf16_acc",
            AmdArch::Rdna4,
            "v_wmma_bf16_16x16x16_bf16",
            32,
        ),
    ] {
        let atom = MmaAtom::amd(arch, name, wave).unwrap();
        let mut a = args(&atom);
        // replicated inputs: the lanes that hold one element must hand over one value
        for which in 0..2 {
            if atom.input_copies(which) > 1 {
                let ty = [atom.dtypes().0, atom.dtypes().1][which];
                a[which] = KernelArg::Buffer(replicated(&atom, which, ty));
            }
        }
        agree_launch(tag, &kernel(&atom), a);
    }
}

/// Operand `which` with each logical element's value chosen by its id, so every copy agrees.
fn replicated(atom: &MmaAtom, which: usize, ty: ElementKind) -> TypedBuffer {
    let mut bytes = Vec::new();
    for lane in 0..atom.lanes() {
        for v in 0..atom.values(which) {
            let id = atom.id(which, lane, v).unwrap();
            bytes.extend(encode(ty, val(1 + which as u32, id)));
        }
    }
    let len = i64::from(atom.lanes() * atom.values(which));
    TypedBuffer::new(ty, vec![len], vec![1], bytes)
}
