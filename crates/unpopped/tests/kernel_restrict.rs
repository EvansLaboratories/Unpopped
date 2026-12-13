// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`KernelFn::restrict_params`**: the fact, the checker's rule on the list, and the refusal of a launch that binds the
//! storage of a listed parameter a second time.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, BufferRole, KernelError, KernelFn, Param, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::U32;

/// Parameters `a`, `b`, a scalar, then a pointer array of one.
fn kernel() -> KernelFn {
    KernelFn::new(
        "restrict",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::Read, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
            Param::scalar("n", U32, 0),
            Param::ptr_array("ptrs", U32, BufferRole::Read, 1),
        ],
        vec![unpopped::kernel::LocalDecl::scalar(U32)],
        Block(vec![]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn run(k: &KernelFn, target: u32) -> Result<(), KernelTrap> {
    let buffer = || KernelArg::Buffer(TypedBuffer::new(U32, vec![1], vec![1], vec![0; 4]));
    let mut args = [
        buffer(),
        buffer(),
        KernelArg::Int(1),
        KernelArg::PtrArray(vec![(target, 0)]),
    ];
    run_launch(k, &mut args)
}

#[test]
fn a_launch_that_points_into_a_restrict_parameter_is_refused() {
    let k = kernel().with_restrict(0);
    check_kernel(&k).expect("well formed");
    assert!(matches!(
        run(&k, 0),
        Err(KernelTrap::RestrictAliased { param: 0 })
    ));
    run(&k, 1).expect("`b` is not restrict");
    run(&kernel(), 0).expect("no parameter is restrict");
}

#[test]
fn the_list_names_each_buffer_parameter_at_most_once() {
    let bad = |k: KernelFn, at: u32| {
        assert!(
            matches!(check_kernel(&k), Err(KernelError::BadRestrict { index }) if index == at),
            "{:?}",
            k.restrict_params
        );
    };
    bad(kernel().with_restrict(2), 0);
    bad(kernel().with_restrict(3), 0);
    bad(kernel().with_restrict(9), 0);
    bad(kernel().with_restrict(1).with_restrict(1), 1);
    check_kernel(&kernel().with_restrict(0).with_restrict(1)).expect("two buffers");
    let plain = serde_json::to_string(&kernel()).expect("serializes");
    assert!(!plain.contains("restrict_params"), "{plain}");
}
