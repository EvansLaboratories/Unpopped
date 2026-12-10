// SPDX-License-Identifier: MIT OR Apache-2.0
//! `GeneratedKernel::interface` (PM ruling 2026-11-11 on fishstringer#17): what a consumer needs to launch a lowered
//! kernel. `KernelInterface::of` derives the launch, the parameters and the dynamic `Shared` allocations from the `KernelFn`;
//! the emitter-set fields are empty until a `with_*` builder sets them. The expected values are worked by hand.

use unpopped::GeneratedKernel;
use unpopped::capability::DeviceLimits;
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace, SubgroupSize};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, ParamKind};
use unpopped::kernel_interface::{
    Binding, BufferGuarantee, DeviceLimitError, KernelInterface, LaunchBounds, ParamsBlock,
    ParamsBlockField, SharedSizeError, SpecConstant, SpecTarget, check_device_limits,
};
use unpopped_vocab::ElementKind::{F16, F32, I32, U32};

/// `inp` and `out` buffers, scalar `n` (local 0) and scalar `m` (local 1), a `tile` (`F32`, sized by `n`) and a `halves` (`F16`,
/// sized by `m`) in `Shared`, a `scratch` (`F32`, sized by `n`) in `Private`, a `fixed` (`U32`, 16 elements) in `Shared`.
fn kernel() -> KernelFn {
    KernelFn::new(
        "dyn_smem",
        F32,
        vec![
            Param::buffer("inp", F32, BufferRole::Read, Some(1)),
            Param::scalar("n", I32, 0),
            Param::buffer("out", F32, BufferRole::ReadWrite, Some(2)),
            Param::scalar("m", I32, 1),
        ],
        vec![LocalDecl::scalar(I32), LocalDecl::scalar(I32)],
        Block(vec![]),
    )
    .with_launch(LaunchShape::new([64, 2, 1], [8, 1, 1]))
    .with_allocs(vec![
        AllocDecl::new("tile", MemorySpace::Shared, F32, Extent::Param(0)),
        AllocDecl::new("fixed", MemorySpace::Shared, U32, Extent::Static(16)),
        AllocDecl::new("halves", MemorySpace::Shared, F16, Extent::Param(1)),
        AllocDecl::new("scratch", MemorySpace::Private, F32, Extent::Param(0)),
    ])
}

#[test]
fn the_core_derived_half_is_read_from_the_kernel() {
    let k = kernel();
    let i = KernelInterface::of(&k);
    assert_eq!(i.launch, k.launch);
    assert_eq!(i.params, k.params);
    // two dynamic Shared allocations, in allocation order: `tile` (alloc 0) sized by `n` (param 1) and `halves` (alloc 2) sized
    // by `m` (param 3); the static one and the Private one are not dynamic Shared memory
    let got: Vec<_> = i
        .dynamic_shared
        .iter()
        .map(|d| (d.alloc, d.name.as_str(), d.elem, d.size_param))
        .collect();
    assert_eq!(got, [(0, "tile", F32, 1), (2, "halves", F16, 3)]);
    assert!(matches!(
        i.params[i.dynamic_shared[1].size_param].kind,
        ParamKind::Scalar { local: 1, .. }
    ));
}

#[test]
fn a_kernel_with_no_launch_and_no_allocations_has_an_empty_interface() {
    let k = KernelFn::new("plain", F32, vec![], vec![], Block(vec![]));
    let i = KernelInterface::of(&k);
    assert_eq!(i.launch, None);
    assert!(i.params.is_empty() && i.dynamic_shared.is_empty());
    assert_eq!(i, KernelInterface::default());
}

#[test]
fn a_dynamic_extent_with_no_scalar_parameter_is_left_out_rather_than_guessed() {
    let k = KernelFn::new("orphan", F32, vec![], vec![], Block(vec![])).with_allocs(vec![
        AllocDecl::new("tile", MemorySpace::Shared, F32, Extent::Param(5)),
    ]);
    assert!(KernelInterface::of(&k).dynamic_shared.is_empty());
}

#[test]
fn the_emitter_set_half_is_empty_by_default() {
    let i = KernelInterface::of(&kernel());
    assert_eq!(i.entry_symbol, None);
    assert!(i.bindings.is_empty() && i.buffer_guarantees.is_empty());
    assert!(i.params_block.is_none() && i.launch_bounds.is_none() && i.max_regs.is_none());
    assert!(!i.cooperative);
    assert!(i.requires.is_empty() && i.compiler_args.is_empty());
    assert!(i.spec_constants.is_empty() && i.fidelity_notes.is_empty());
}

#[test]
fn every_emitter_set_field_is_set_by_its_builder() {
    let block = ParamsBlock::new(32, 16)
        .with_field(ParamsBlockField::new("n", 0, I32))
        .with_field(ParamsBlockField::new("grid_dim_x", 4, U32))
        .passed_by_address();
    let i = KernelInterface::of(&kernel())
        .with_entry_symbol("_Z8dyn_smemPfi")
        .with_binding(Binding::new(0, 0, 3))
        .with_binding(Binding::new(2, 1, 4))
        .with_params_block(block.clone())
        .with_buffer_guarantee(BufferGuarantee::new(0, Some(16), true))
        .with_launch_bounds(LaunchBounds::new(256, Some(2)))
        .with_max_regs(64)
        .cooperative()
        .with_requires("shaderInt64")
        .with_requires("16bit-arith")
        .with_compiler_arg("-denorm-mode-fp32")
        .with_compiler_arg("preserve")
        .with_spec_constant(SpecConstant::new(0, SpecTarget::BlockDim(0)))
        .with_spec_constant(SpecConstant::new(1, SpecTarget::DynamicShared(0)))
        .with_fidelity_note("an async copy is lowered synchronously");
    assert_eq!(i.entry_symbol.as_deref(), Some("_Z8dyn_smemPfi"));
    assert_eq!(
        i.bindings,
        [Binding::new(0, 0, 3), Binding::new(2, 1, 4)],
        "in the order set"
    );
    assert_eq!(i.params_block, Some(block));
    assert_eq!(
        i.buffer_guarantees,
        [BufferGuarantee::new(0, Some(16), true)]
    );
    assert_eq!(i.launch_bounds, Some(LaunchBounds::new(256, Some(2))));
    assert_eq!(i.max_regs, Some(64));
    assert!(i.cooperative);
    assert_eq!(i.requires, ["shaderInt64", "16bit-arith"]);
    assert_eq!(i.compiler_args, ["-denorm-mode-fp32", "preserve"]);
    assert_eq!(
        i.spec_constants,
        [
            SpecConstant::new(0, SpecTarget::BlockDim(0)),
            SpecConstant::new(1, SpecTarget::DynamicShared(0))
        ]
    );
    assert_eq!(i.fidelity_notes, ["an async copy is lowered synchronously"]);
    // the builders leave the core-derived half as it was
    assert_eq!(i.params, kernel().params);
    assert_eq!(i.dynamic_shared.len(), 2);
}

#[test]
fn a_generated_kernel_carries_its_interface_and_the_revision_does_not_see_it() {
    let bare = GeneratedKernel::new("k".into(), "src".into());
    assert!(bare.interface().is_none());
    let with = bare
        .clone()
        .with_interface(KernelInterface::of(&kernel()).with_requires("shaderInt64"));
    assert_eq!(with.interface().map(|i| i.requires.len()), Some(1));
    assert_eq!(with.revision_hash(), bare.revision_hash());
    // a subgroup requirement rides in the launch, whole
    let k = kernel().with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]));
    let mut shape = k.launch.unwrap();
    shape.subgroup = Some(SubgroupSize::new(32, 32));
    let i = KernelInterface::of(&k.with_launch(shape));
    assert_eq!(
        i.launch.and_then(|l| l.subgroup),
        Some(SubgroupSize::new(32, 32))
    );
}

// ---- ROADMAP row (CUDA 95): the static and dynamic `Shared` size against a target's per-block limit ----

#[test]
fn shared_bytes_sums_static_and_dynamic_allocations_and_skips_other_spaces() {
    use unpopped::kernel_interface::shared_bytes;
    // tile: 100 f32 = 400; fixed: 16 u32 = 64 (static); halves: 10 f16 = 20; the Private `scratch` is not shared memory
    assert_eq!(shared_bytes(&kernel(), &[100, 10]), Ok(484));
    // the static part alone when the dynamic counts are zero
    assert_eq!(shared_bytes(&kernel(), &[0, 0]), Ok(64));
}

#[test]
fn a_missing_dynamic_count_and_an_overflow_are_errors_not_zero() {
    use unpopped::kernel_interface::{SharedSizeError, shared_bytes};
    assert_eq!(
        shared_bytes(&kernel(), &[100]),
        Err(SharedSizeError::DynamicCountMissing {
            alloc: "halves".to_string()
        })
    );
    assert_eq!(
        shared_bytes(&kernel(), &[u64::MAX, 0]),
        Err(SharedSizeError::Overflow)
    );
}

#[test]
fn a_sub_byte_element_is_refused_by_name() {
    use unpopped::kernel_interface::{SharedSizeError, shared_bytes};
    let k = KernelFn::new("packed", F32, vec![], vec![], Block(vec![])).with_allocs(vec![
        AllocDecl::new(
            "nibbles",
            MemorySpace::Shared,
            unpopped_vocab::ElementKind::U4,
            Extent::Static(8),
        ),
    ]);
    assert_eq!(
        shared_bytes(&k, &[]),
        Err(SharedSizeError::UnsizedElement {
            alloc: "nibbles".to_string(),
            elem: unpopped_vocab::ElementKind::U4
        })
    );
}

#[test]
fn the_limit_is_the_targets_row_and_sm89_is_below_sm80() {
    use unpopped::capability::cuda_capabilities;
    use unpopped::kernel_interface::{SharedSizeError, check_shared_size};
    let (t80, t89) = (
        cuda_capabilities(8, 0).expect("sm80"),
        cuda_capabilities(8, 9).expect("sm89"),
    );
    // 131840 bytes: the figure from `TargetCapabilities`' doc (fits sm_80's 166912, not sm_89's 101376); 32960 f32 = 131840
    let k = kernel();
    let counts = [32_960u64, 0];
    let want = 32_960 * 4 + 64;
    assert_eq!(check_shared_size(&k, &counts, &t80), Ok(want));
    assert_eq!(
        check_shared_size(&k, &counts, &t89),
        Err(SharedSizeError::OverLimit {
            bytes: want,
            limit: t89.max_shared_mem_per_block
        })
    );
    // control: exactly at the limit passes
    let at = (u64::from(t89.max_shared_mem_per_block) - 64) / 4;
    assert_eq!(check_shared_size(&k, &[at, 0], &t89), Ok(at * 4 + 64));
}

#[test]
fn a_launch_is_checked_against_the_targets_thread_and_subgroup_limits() {
    use unpopped::capability::cuda_capabilities;
    use unpopped::kernel_interface::{LaunchLimitError, check_launch_limits};
    let t = cuda_capabilities(8, 9).expect("sm89");
    let with = |block: [u32; 3]| kernel().with_launch(LaunchShape::new(block, [1, 1, 1]));
    let mut none = kernel();
    none.launch = None;
    assert_eq!(
        check_launch_limits(&none, &t),
        Err(LaunchLimitError::NoLaunch)
    );
    // 32 x 32 = 1024 threads: exactly the limit passes (the control); 1025 does not
    assert_eq!(check_launch_limits(&with([32, 32, 1]), &t), Ok(1024));
    assert_eq!(
        check_launch_limits(&with([1025, 1, 1]), &t),
        Err(LaunchLimitError::OverThreads {
            threads: 1025,
            limit: t.max_threads_per_block
        })
    );
    assert_eq!(
        check_launch_limits(&with([0, 4, 1]), &t),
        Err(LaunchLimitError::EmptyBlock)
    );
    assert_eq!(
        check_launch_limits(&with([u32::MAX, u32::MAX, u32::MAX]), &t),
        Err(LaunchLimitError::Overflow)
    );
    // a subgroup range that excludes the target's warp size (32), and one that includes it
    let mut sg = LaunchShape::new([64, 1, 1], [1, 1, 1]);
    sg.subgroup = Some(SubgroupSize::new(64, 64));
    assert_eq!(
        check_launch_limits(&kernel().with_launch(sg), &t),
        Err(LaunchLimitError::SubgroupSize {
            min: 64,
            max: 64,
            warp_size: t.warp_size
        })
    );
    sg.subgroup = Some(SubgroupSize::new(16, 64));
    assert_eq!(check_launch_limits(&kernel().with_launch(sg), &t), Ok(64));
}

/// Every limit differs from every other, so a check that reads the wrong field or axis gives a different answer.
fn device() -> DeviceLimits {
    DeviceLimits::new([128, 96, 32], 256, 1000, SubgroupSize::new(8, 32))
}

fn with_block(block: [u32; 3]) -> KernelFn {
    kernel().with_launch(LaunchShape::new(block, [1, 1, 1]))
}

#[test]
fn a_devices_shared_memory_limit_is_checked() {
    let d = device();
    // `tile` n f32, `fixed` 16 u32, `halves` m f16: 4n + 64 + 2m bytes. n = 200, m = 68 is exactly 1000.
    let fit = check_device_limits(&with_block([64, 2, 1]), &[200, 68], &d).expect("fits");
    assert_eq!(
        (fit.invocations, fit.shared_bytes, fit.subgroup),
        (128, 1000, None)
    );
    assert_eq!(
        check_device_limits(&with_block([64, 2, 1]), &[200, 69], &d),
        Err(DeviceLimitError::Shared(SharedSizeError::OverLimit {
            bytes: 1002,
            limit: 1000
        }))
    );
    assert_eq!(
        check_device_limits(&with_block([64, 2, 1]), &[200], &d),
        Err(DeviceLimitError::Shared(
            SharedSizeError::DynamicCountMissing {
                alloc: "halves".into()
            }
        ))
    );
}

#[test]
fn a_devices_per_axis_block_limits_are_checked() {
    let d = device();
    let mut none = kernel();
    none.launch = None;
    assert_eq!(
        check_device_limits(&none, &[0, 0], &d),
        Err(DeviceLimitError::NoLaunch)
    );
    assert_eq!(
        check_device_limits(&with_block([4, 0, 1]), &[0, 0], &d),
        Err(DeviceLimitError::EmptyBlock)
    );
    // each axis at its own limit passes, one over is named
    for (axis, limit) in [(0, 128), (1, 96), (2, 32)] {
        let mut block = [1, 1, 1];
        block[axis] = limit;
        assert!(check_device_limits(&with_block(block), &[0, 0], &d).is_ok());
        block[axis] = limit + 1;
        assert_eq!(
            check_device_limits(&with_block(block), &[0, 0], &d),
            Err(DeviceLimitError::OverAxis {
                axis,
                extent: limit + 1,
                limit
            })
        );
    }
}

#[test]
fn a_devices_thread_limit_is_checked() {
    let d = device();
    // inside every axis limit, 256 threads passes and 384 does not
    assert!(check_device_limits(&with_block([128, 2, 1]), &[0, 0], &d).is_ok());
    assert_eq!(
        check_device_limits(&with_block([128, 3, 1]), &[0, 0], &d),
        Err(DeviceLimitError::OverInvocations {
            invocations: 384,
            limit: 256
        })
    );
    // the product of three u32 extents can pass u64
    let huge = DeviceLimits::new([u32::MAX; 3], u32::MAX, 1000, SubgroupSize::new(8, 32));
    assert_eq!(
        check_device_limits(&with_block([u32::MAX; 3]), &[0, 0], &huge),
        Err(DeviceLimitError::Overflow)
    );
}

#[test]
fn a_required_subgroup_range_must_overlap_the_devices() {
    let d = device();
    let sub = |min, max| {
        let mut l = LaunchShape::new([64, 1, 1], [1, 1, 1]);
        l.subgroup = Some(SubgroupSize::new(min, max));
        check_device_limits(&kernel().with_launch(l), &[0, 0], &d).map(|f| f.subgroup)
    };
    // the answer is the overlap, from whichever side is narrower; touching ends overlap
    assert_eq!(sub(4, 16), Ok(Some(SubgroupSize::new(8, 16))));
    assert_eq!(sub(16, 64), Ok(Some(SubgroupSize::new(16, 32))));
    assert_eq!(sub(32, 64), Ok(Some(SubgroupSize::new(32, 32))));
    assert_eq!(sub(4, 8), Ok(Some(SubgroupSize::new(8, 8))));
    for (min, max) in [(64, 64), (4, 4)] {
        assert_eq!(
            sub(min, max),
            Err(DeviceLimitError::NoCommonSubgroupSize {
                kernel: SubgroupSize::new(min, max),
                device: d.subgroup
            })
        );
    }
}
