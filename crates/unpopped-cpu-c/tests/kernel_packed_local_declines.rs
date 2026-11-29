// SPDX-License-Identifier: MIT OR Apache-2.0
//! A packed local and a vector access (ROADMAP U15, slice 1) run in the launch oracle; `unpopped-cpu-c` has no spelling for either yet
//! (slice 2), so it **declines such a kernel by name**, never emits C that drops a lane or reads one element where the program
//! reads `lanes`.

use unpopped::backend::Backend;
use unpopped::exec::LaunchShape;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind;

const F32: ElementKind = ElementKind::F32;
const U32: ElementKind = ElementKind::U32;

fn at(buffer: u32, i: i64) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i, U32)],
    }
}

fn kernel(packed: bool) -> KernelFn {
    let p = if packed {
        LocalDecl::packed(F32, 4)
    } else {
        LocalDecl::scalar(F32)
    };
    KernelFn::new(
        "pk",
        F32,
        vec![
            Param::buffer("in", F32, BufferRole::Read, Some(1)),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![p],
        Block(vec![
            Stmt::Load {
                local: 0,
                place: at(0, 0),
            },
            Stmt::Store {
                place: at(1, 0),
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn a_packed_local_and_a_vector_access_are_declined_by_name_and_the_scalar_form_lowers() {
    assert!(CpuC.lower_kernel(&kernel(false)).is_ok(), "the control");
    let k = kernel(true);
    assert_eq!(check_kernel(&k), Ok(()), "well formed");
    let err = CpuC
        .lower_kernel(&k)
        .expect_err("a packed local is declined");
    let text = format!("{err:?}");
    assert!(text.to_lowercase().contains("packed"), "{text}");
}
