// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Masked and strided lane accesses** (`Stmt::LoadLanes`, `Stmt::StoreLanes`; union row Mojo 55): a strided load, a
//! masked load with a fill, a strided masked store, a masked lane that is out of range and never touched, and the accesses
//! `check_kernel` refuses. The interpreter and the serial C give the same bytes.

use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I32, U32};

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

/// Locals: 0 the loaded lanes, 1 the mask, 2 the fill.
const LANES: u32 = 0;
const MASK: u32 = 1;
const FILL: u32 = 2;

fn at(buffer: u32, i: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(i)],
    }
}

fn u(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn pack(values: [i32; 4]) -> ScalarExpr {
    ScalarExpr::Pack(values.map(|v| ScalarExpr::ConstInt(v.into(), I32)).to_vec())
}

/// `in` of 8 and `out` of 8, the three packed locals, the mask and the fill declared first.
fn kernel(mask: [i32; 4], body: Vec<Stmt>) -> KernelFn {
    let mut all = vec![
        Stmt::Let {
            local: MASK,
            init: pack(mask),
        },
        Stmt::Let {
            local: FILL,
            init: pack([-1, -2, -3, -4]),
        },
    ];
    all.extend(body);
    KernelFn::new(
        "lane_access",
        I32,
        vec![
            Param::buffer("in", I32, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::packed(I32, 4); 3],
        Block(all),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn load(at_index: u32, stride: u32, masked: bool) -> Stmt {
    Stmt::LoadLanes {
        local: LANES,
        place: at(0, at_index),
        stride: u(stride),
        mask: masked.then_some(MASK),
        fill: masked.then_some(FILL),
    }
}

fn store(at_index: u32, stride: u32, masked: bool) -> Stmt {
    Stmt::StoreLanes {
        place: at(1, at_index),
        value: LANES,
        stride: u(stride),
        mask: masked.then_some(MASK),
    }
}

/// `out` after the kernel over `in = 10..18`, from a zeroed `out`; the serial C (with a compiler) must write the same.
fn run(tag: &str, k: &KernelFn) -> Vec<i32> {
    assert_eq!(check_kernel(k), Ok(()), "{tag}");
    let buffer = |v: Vec<i32>| {
        let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        KernelArg::Buffer(TypedBuffer::new(I32, vec![8], vec![1], bytes))
    };
    let args = vec![buffer((10..18).collect()), buffer(vec![0; 8])];
    let mut interp = args.clone();
    run_launch(k, &mut interp).expect("runs");
    let resolved = k.resolve_aggregates();
    let lowered = unpopped::backend::Backend::lower_kernel(&unpopped_cpu_c::CpuC, &resolved);
    assert!(lowered.is_ok(), "{tag}: {lowered:?}");
    if let Some(c) = kernel_run::run_c(tag, &resolved, &args) {
        assert_eq!(c.status, 0, "{tag}");
        let (want, dtypes) = launch_run::written(&resolved, &interp);
        kernel_run::same_bytes(tag, &c.outs, &want, &dtypes, 0);
    }
    let KernelArg::Buffer(out) = &interp[1] else {
        unreachable!("a buffer")
    };
    out.raw_bytes()
        .chunks_exact(4)
        .map(|w| i32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}

#[test]
fn a_strided_load_and_a_strided_store_move_every_other_element() {
    let k = kernel([1; 4], vec![load(1, 2, false), store(0, 2, false)]);
    assert_eq!(run("strided", &k), vec![11, 0, 13, 0, 15, 0, 17, 0]);
}

#[test]
fn masked_lanes_take_the_fill_and_are_not_stored() {
    let loaded = kernel([1, 0, 1, 0], vec![load(0, 1, true), store(0, 1, false)]);
    assert_eq!(
        run("masked_load", &loaded),
        vec![10, -2, 12, -4, 0, 0, 0, 0]
    );
    let stored = kernel([0, 1, 0, 1], vec![load(0, 1, false), store(4, 1, true)]);
    assert_eq!(run("masked_store", &stored), vec![0, 0, 0, 0, 0, 11, 0, 13]);
}

#[test]
fn a_masked_lane_out_of_range_is_not_touched() {
    // lanes 2 and 3 name elements 9 and 12 of 8
    let k = kernel([1, 1, 0, 0], vec![load(3, 3, true), store(3, 3, true)]);
    assert_eq!(run("masked_range", &k), vec![0, 0, 0, 13, 0, 0, 16, 0]);
    let unmasked = kernel([1; 4], vec![load(3, 3, false)]);
    assert_eq!(check_kernel(&unmasked), Ok(()));
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::new(I32, vec![8], vec![1], vec![0; 32])),
        KernelArg::Buffer(TypedBuffer::new(I32, vec![8], vec![1], vec![0; 32])),
    ];
    assert!(run_launch(&unmasked, &mut args).is_err());
}

#[test]
fn of_two_lanes_naming_one_element_the_later_one_stays() {
    let k = kernel([1; 4], vec![load(0, 1, false), store(2, 0, false)]);
    assert_eq!(run("stride_zero", &k), vec![0, 0, 13, 0, 0, 0, 0, 0]);
}

#[test]
fn a_malformed_lane_access_is_refused() {
    let mut no_fill = load(0, 1, true);
    if let Stmt::LoadLanes { fill, .. } = &mut no_fill {
        *fill = None;
    }
    let mut scalar = kernel([1; 4], vec![load(0, 1, false)]);
    scalar.locals[0] = LocalDecl::scalar(I32);
    for k in [kernel([1; 4], vec![no_fill]), scalar] {
        assert!(matches!(
            check_kernel(&k),
            Err(KernelError::LaneAccess { .. })
        ));
    }
}
