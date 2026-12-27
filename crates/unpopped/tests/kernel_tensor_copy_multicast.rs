// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The multicast tensor-map copy** (`Stmt::CopyTensorMulticast`): one issued copy with a program-supplied mask over the
//! blocks of a cluster, landing at the same shared offset in each, completing on each receiving block's own barrier at
//! the same offset. The checker's rules, each with the form that breaks it beside one that is admitted, the effects, the
//! serialized form, and the interpreter's refusal by name. Only an NVIDIA emitter lowers it, so there is no result to compare.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, KernelError, KernelFn, L2Eviction, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F32, U32, U64};

fn u(v: i128) -> ScalarExpr {
    ScalarExpr::ConstInt(v, U32)
}

fn at(alloc: u32) -> Place {
    Place::Alloc { alloc, index: u(0) }
}

fn global(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![u(0)],
    }
}

fn multicast(dst: Place, dims: usize, mask: ScalarExpr) -> Stmt {
    Stmt::CopyTensorMulticast {
        dst,
        src: 0,
        map: global(1),
        coords: vec![u(0); dims],
        bar: at(1),
        im2col_offsets: vec![],
        l2: None,
        cta_mask: mask,
        mask32: false,
    }
}

fn good() -> Stmt {
    multicast(at(0), 2, u(3))
}

/// Buffers: the tensor (0, `F32`), its map (1, `U64`), a 32-bit buffer (2), an output (3). Allocations: a tile (0), a
/// barrier (1), a `U32` shared array (2).
fn kernel(body: Vec<Stmt>, launch: LaunchShape) -> KernelFn {
    let buffer = |name, elem, role| Param::buffer(name, elem, role, Some(1));
    let decl = |name, elem: ElementKind, len| {
        AllocDecl::new(name, MemorySpace::Shared, elem, Extent::Static(len))
    };
    KernelFn::new(
        "tensor_multicast",
        F32,
        vec![
            buffer("src", F32, BufferRole::Read),
            buffer("map", U64, BufferRole::Read),
            buffer("narrow", U32, BufferRole::Read),
            buffer("out", U64, BufferRole::Write),
        ],
        vec![],
        Block(body),
    )
    .with_launch(launch)
    .with_allocs(vec![
        decl("tile", F32, 16),
        decl("bar", U64, 1),
        decl("words", U32, 16),
    ])
}

fn clustered() -> LaunchShape {
    LaunchShape::new([1, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1])
}

fn checked(s: Stmt, launch: LaunchShape) -> Result<(), KernelError> {
    check_kernel(&kernel(vec![s], launch))
}

fn refused(r: Result<(), KernelError>) -> bool {
    matches!(r, Err(KernelError::BulkCopyUnsupported { .. }))
}

#[test]
fn a_clustered_launch_with_a_u32_mask_is_admitted_in_both_mask_widths() {
    assert_eq!(checked(good(), clustered()), Ok(()));
    let mut wide = good();
    if let Stmt::CopyTensorMulticast { mask32, .. } = &mut wide {
        *mask32 = true;
    }
    assert_eq!(checked(wide, clustered()), Ok(()));
}

#[test]
fn a_launch_that_names_no_cluster_is_refused() {
    let plain = LaunchShape::new([1, 1, 1], [2, 1, 1]);
    assert!(refused(checked(good(), plain)));
}

#[test]
fn a_mask_that_is_not_u32_is_refused() {
    let wide = ScalarExpr::ConstInt(3, U64);
    assert!(refused(checked(multicast(at(0), 2, wide), clustered())));
}

#[test]
fn the_copy_tensor_rules_still_apply() {
    // a destination of another element type, a tensor of no coordinates and a barrier that is not 64 bits
    assert!(matches!(
        checked(multicast(at(2), 2, u(3)), clustered()),
        Err(KernelError::TypeMismatch { .. })
    ));
    assert!(refused(checked(multicast(at(0), 0, u(3)), clustered())));
    let mut narrow_bar = good();
    if let Stmt::CopyTensorMulticast { bar, .. } = &mut narrow_bar {
        *bar = at(2);
    }
    assert!(refused(checked(narrow_bar, clustered())));
}

#[test]
fn an_im2col_multicast_takes_the_offsets_the_plain_copy_does() {
    let mut s = good();
    if let Stmt::CopyTensorMulticast {
        coords,
        im2col_offsets,
        ..
    } = &mut s
    {
        *coords = vec![u(0); 3];
        *im2col_offsets = vec![u(1)];
    }
    assert_eq!(checked(s.clone(), clustered()), Ok(()));
    if let Stmt::CopyTensorMulticast { im2col_offsets, .. } = &mut s {
        im2col_offsets.clear();
        im2col_offsets.extend([u(1), u(1)]);
    }
    assert!(refused(checked(s, clustered())));
}

#[test]
fn the_effects_read_the_map_and_the_tensor_and_write_the_tile() {
    let e = effects(&kernel(vec![good()], clustered()));
    assert!(e.reads.contains(&Storage::Buffer(0)), "the tensor");
    assert!(e.reads.contains(&Storage::Buffer(1)), "the map");
    assert!(e.writes.contains(&Storage::Alloc(0)), "the tile");
}

#[test]
fn a_statement_without_the_defaulted_fields_still_loads() {
    let mut s = good();
    if let Stmt::CopyTensorMulticast { l2, .. } = &mut s {
        *l2 = Some(L2Eviction::Last.into());
    }
    let json = serde_json::to_value(&s).expect("serializes");
    let back: Stmt = serde_json::from_value(json.clone()).expect("loads");
    assert_eq!(back, s);
    let mut bare = json;
    let fields = bare
        .get_mut("CopyTensorMulticast")
        .and_then(serde_json::Value::as_object_mut)
        .expect("the variant's fields");
    for key in ["im2col_offsets", "l2", "mask32"] {
        fields.remove(key).expect(key);
    }
    let loaded: Stmt = serde_json::from_value(bare).expect("loads without them");
    let Stmt::CopyTensorMulticast {
        im2col_offsets,
        l2,
        mask32,
        ..
    } = loaded
    else {
        panic!("the same statement");
    };
    assert!(im2col_offsets.is_empty() && l2.is_none() && !mask32);
}

#[test]
fn the_interpreter_refuses_it_by_name() {
    let k = kernel(vec![good()], clustered());
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args: Vec<KernelArg> = [F32, U64, U32, U64]
        .into_iter()
        .map(|elem| {
            let bytes = vec![0; 16 * if elem == U64 { 8 } else { 4 }];
            KernelArg::Buffer(TypedBuffer::new(elem, vec![16], vec![1], bytes))
        })
        .collect();
    match run_launch(&k, &mut args) {
        Err(KernelTrap::Unsupported(why)) => {
            assert!(why.starts_with("CopyTensorMulticast"), "{why}");
        }
        other => panic!("it ran: {other:?}"),
    }
}
