// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A named struct of arrays in shared memory** (union row CuTe 19): `AllocDecl::struct_of_arrays` names the members of
//! one struct, each with its own type, length and alignment. The reference interpreter runs it and CPU C spells it.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{F32, U32};

const N: u32 = 8;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

/// Each thread writes both members at its index, then reads the key back after a barrier.
fn kernel(allocs: Vec<AllocDecl>) -> KernelFn {
    let at = |alloc| Place::Alloc {
        alloc,
        index: tid(),
    };
    KernelFn::new(
        "soa",
        U32,
        vec![Param::buffer("out", U32, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(U32)],
        Block(vec![
            Stmt::Store {
                place: at(0),
                value: ScalarExpr::Add(Box::new(tid()), Box::new(ScalarExpr::ConstInt(100, U32))),
            },
            Stmt::Store {
                place: at(1),
                value: ScalarExpr::Cast(
                    Box::new(tid()),
                    CastSpec {
                        to: F32,
                        round: RoundMode::NearestEven,
                        sat: Saturation::Wrap,
                    },
                ),
            },
            Stmt::barrier(Scope::Block),
            Stmt::Load {
                local: 0,
                place: at(0),
            },
            Stmt::Store {
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![tid()],
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([N, 1, 1], [1, 1, 1]))
    .with_allocs(allocs)
}

#[test]
fn the_members_are_named_aligned_and_separate() {
    let member = |name, elem| {
        AllocDecl::new(name, MemorySpace::Shared, elem, Extent::Static(N)).with_align_bytes(64)
    };
    let allocs =
        AllocDecl::struct_of_arrays("storage", vec![member("key", U32), member("value", F32)]);
    let names: Vec<&str> = allocs.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["storage.key", "storage.value"]);
    assert!(allocs.iter().all(|a| a.align_bytes == Some(64)));

    let kernel = kernel(allocs);

    let out = TypedBuffer::new(U32, vec![i64::from(N)], vec![1], vec![0; N as usize * 4]);
    let mut args = [KernelArg::Buffer(out)];
    run_launch(&kernel, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!("one buffer argument")
    };
    let want: Vec<u8> = (0..N).flat_map(|t| (t + 100).to_le_bytes()).collect();
    assert_eq!(out.bytes, want);
    // CPU C places no memory, so it refuses a stated alignment by name and spells the struct without one
    let err = CpuC.lower_kernel(&kernel).expect_err("an aligned member");
    assert!(err.to_string().contains("storage.key"), "{err}");
    let mut unaligned = kernel.clone();
    unaligned
        .allocs
        .iter_mut()
        .for_each(|a| a.align_bytes = None);
    CpuC.lower_kernel(&unaligned).expect("CPU C spells it");
}
