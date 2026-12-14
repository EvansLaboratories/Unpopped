// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Packed values wider than 128 bits** (union row Mojo 52): four `F64` lanes and sixteen `F32` lanes are loaded, operated
//! on lane by lane and stored, by element and by byte offset. The interpreter and the serial C give the same bytes.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, F64, U32};

#[path = "support/cc.rs"]
mod cc;
#[expect(dead_code, reason = "this file runs one device")]
#[path = "support/devices_run.rs"]
mod devices_run;
#[expect(
    dead_code,
    reason = "the shared driver; this file uses the part that runs a launched kernel"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[expect(dead_code, reason = "this file checks no trap")]
#[path = "support/launch_run.rs"]
mod launch_run;

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn element(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(i)],
    }
}

fn bytes(buffer: u32, byte_offset: u32, elem: ElementKind) -> Place {
    Place::Raw {
        buffer,
        byte_offset: u(byte_offset),
        elem,
    }
}

/// `out = x * x + x` of the `lanes` elements of `in` at `from`, written at `to`.
fn kernel(elem: ElementKind, lanes: u8, from: Place, to: Place) -> KernelFn {
    let x = || Box::new(ScalarExpr::Local(0));
    let value = ScalarExpr::Add(Box::new(ScalarExpr::Mul(x(), x())), x());
    let body = vec![
        Stmt::Load {
            local: 0,
            place: from,
        },
        Stmt::Let {
            local: 1,
            init: value,
        },
        Stmt::Store {
            place: to,
            value: ScalarExpr::Local(1),
        },
    ];
    KernelFn::new(
        "wide",
        elem,
        vec![
            Param::buffer("in", elem, BufferRole::Read, Some(1)),
            Param::buffer("out", elem, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::packed(elem, lanes); 2],
        Block(body),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// `in = 0, 1, 2, ..` of `len` elements, and a zeroed `out` of as many.
fn args(elem: ElementKind, len: u32) -> Vec<KernelArg> {
    let counted: Vec<u8> = (0..len)
        .flat_map(|i| match elem {
            F64 => f64::from(i).to_le_bytes().to_vec(),
            _ => (i as f32).to_le_bytes().to_vec(),
        })
        .collect();
    let width = counted.len() / len as usize;
    let buffer = |bytes: Vec<u8>| {
        KernelArg::Buffer(TypedBuffer::new(elem, vec![len.into()], vec![1], bytes))
    };
    vec![buffer(counted), buffer(vec![0; width * len as usize])]
}

/// The interpreter's `out` as numbers, having checked that the serial C (with a compiler) writes the same.
fn run(tag: &str, k: &KernelFn, len: u32) -> Vec<f64> {
    assert_eq!(check_kernel(k), Ok(()), "{tag}");
    let args = args(k.compute, len);
    let mut interp = args.clone();
    run_launch(k, &mut interp).expect("runs");
    let lowered = unpopped::backend::Backend::lower_kernel(&unpopped_cpu_c::CpuC, k);
    assert!(lowered.is_ok(), "{tag}: {lowered:?}");
    if let Some(c) = kernel_run::run_c(tag, k, &args) {
        assert_eq!(c.status, 0, "{tag}");
        let (want, dtypes) = launch_run::written(k, &interp);
        kernel_run::same_bytes(tag, &c.outs, &want, &dtypes, 0);
    }
    numbers(k.compute, &interp[1])
}

/// The elements of the buffer `arg`.
fn numbers(elem: ElementKind, arg: &KernelArg) -> Vec<f64> {
    let KernelArg::Buffer(out) = arg else {
        unreachable!("a buffer")
    };
    let raw = out.raw_bytes();
    if elem == F64 {
        raw.chunks_exact(8)
            .map(|w| f64::from_le_bytes(w.try_into().expect("eight")))
            .collect()
    } else {
        raw.chunks_exact(4)
            .map(|w| f32::from_le_bytes(w.try_into().expect("four")).into())
            .collect()
    }
}

/// `x * x + x` at `to..to + lanes` for `x` from `from`, zero elsewhere.
fn expected(len: u32, from: u32, to: u32, lanes: u32) -> Vec<f64> {
    (0..len)
        .map(|i| match i.checked_sub(to) {
            Some(j) if j < lanes => f64::from((from + j) * (from + j) + (from + j)),
            _ => 0.0,
        })
        .collect()
}

#[test]
fn four_f64_lanes_are_one_value() {
    let named = kernel(F64, 4, element(0, 4), element(1, 0));
    assert_eq!(run("f64x4", &named, 8), expected(8, 4, 0, 4));
}

/// The serial C has no byte-offset access, so the interpreter alone.
#[test]
fn four_f64_lanes_move_by_byte_offset() {
    let k = kernel(F64, 4, bytes(0, 0, F64), bytes(1, 32, F64));
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = args(F64, 8);
    run_launch(&k, &mut args).expect("runs");
    assert_eq!(numbers(F64, &args[1]), expected(8, 0, 4, 4));
}

#[test]
fn sixteen_f32_lanes_move_as_one_value() {
    let k = kernel(F32, 16, element(0, 16), element(1, 0));
    assert_eq!(run("f32x16", &k, 32), expected(32, 16, 0, 16));
}

#[test]
fn a_wide_vector_access_keeps_the_alignment_rule() {
    for place in [element(0, 2), bytes(0, 16, F64)] {
        let k = kernel(F64, 4, place, element(1, 0));
        let ran = run_launch(&k, &mut args(F64, 8));
        let said = format!("{ran:?}");
        let trap = format!("{:?}", KernelTrap::UnalignedVectorAccess { lanes: 4 });
        assert!(said.contains(&trap), "{said}");
    }
}
