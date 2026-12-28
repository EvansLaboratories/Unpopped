// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Tensor-map copies** (`Stmt::CopyTensor`, `Stmt::PrefetchTensor`, `Stmt::CopyTensorStore`, ROADMAP U82): the
//! checker's rules, each with the form that breaks it beside one that is admitted, the effects, and the interpreter's
//! refusal by name. Only an NVIDIA emitter lowers the statements, so there is no result to compare.

use unpopped::effects::{Storage, effects};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelError, KernelFn, L2Eviction, L2Fraction, L2Hint, L2Policy,
    L2Secondary, Param, Place, Stmt, check_kernel,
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

fn copy(dst: Place, src: u32, map: Place, dims: usize, bar: Place) -> Stmt {
    Stmt::CopyTensor {
        dst,
        src,
        map,
        coords: vec![u(0); dims],
        bar,
        im2col_offsets: vec![],
        l2: None,
    }
}

fn good() -> Stmt {
    copy(at(0), 0, global(1), 2, at(1))
}

/// Buffers: the tensor (0, `F32`), its map (1, `U64`), a 32-bit buffer (2), an output (3). Allocations: a tile (0), a
/// barrier (1), a private array (2), a `U32` shared array (3).
fn kernel(body: Vec<Stmt>) -> KernelFn {
    let buffer = |name, elem, role| Param::buffer(name, elem, role, Some(1));
    let decl = |name, space, elem: ElementKind, len| {
        AllocDecl::new(name, space, elem, Extent::Static(len))
    };
    KernelFn::new(
        "tensor_map",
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
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![
        decl("tile", MemorySpace::Shared, F32, 16),
        decl("bar", MemorySpace::Shared, U64, 1),
        decl("private", MemorySpace::Private, F32, 16),
        decl("words", MemorySpace::Shared, U32, 16),
    ])
}

fn checked(s: Stmt) -> Result<(), KernelError> {
    check_kernel(&kernel(vec![s]))
}

#[test]
fn one_to_five_coordinates_are_admitted_and_none_or_six_are_not() {
    for dims in 1..=5 {
        assert_eq!(checked(copy(at(0), 0, global(1), dims, at(1))), Ok(()));
    }
    for dims in [0, 6] {
        assert!(matches!(
            checked(copy(at(0), 0, global(1), dims, at(1))),
            Err(KernelError::BulkCopyUnsupported { .. })
        ));
    }
}

#[test]
fn each_wrong_operand_is_refused() {
    assert_eq!(checked(good()), Ok(()), "the control");
    let wrong = [
        ("a private destination", copy(at(2), 0, global(1), 1, at(1))),
        ("another element type", copy(at(3), 0, global(1), 1, at(1))),
        ("a shared map", copy(at(0), 0, at(1), 1, at(1))),
        ("a 32-bit map", copy(at(0), 0, global(2), 1, at(1))),
        ("a write-only map", copy(at(0), 0, global(3), 1, at(1))),
        ("a write-only tensor", copy(at(0), 3, global(1), 1, at(1))),
        ("no such tensor", copy(at(0), 9, global(1), 1, at(1))),
        ("a 32-bit barrier", copy(at(0), 0, global(1), 1, at(3))),
    ];
    for (what, s) in wrong {
        assert!(checked(s).is_err(), "{what} is admitted");
    }
}

#[test]
fn a_float_coordinate_is_refused() {
    let s = Stmt::PrefetchTensor {
        src: 0,
        map: global(1),
        coords: vec![ScalarExpr::Const(0.0)],
        l2: None,
    };
    assert!(matches!(
        checked(s),
        Err(KernelError::BulkCopyUnsupported { .. })
    ));
}

#[test]
fn the_effects_read_the_map_and_the_tensor() {
    let e = effects(&kernel(vec![good()]));
    assert!(e.reads.contains(&Storage::Buffer(0)), "the tensor");
    assert!(e.reads.contains(&Storage::Buffer(1)), "the map");
    assert!(e.writes.contains(&Storage::Alloc(0)), "the tile");
}

#[test]
fn the_interpreter_refuses_both_by_name() {
    let prefetch = Stmt::PrefetchTensor {
        src: 0,
        map: global(1),
        coords: vec![u(0)],
        l2: None,
    };
    for (s, name) in [(good(), "CopyTensor"), (prefetch, "PrefetchTensor")] {
        let k = kernel(vec![s]);
        assert_eq!(check_kernel(&k), Ok(()));
        let mut args: Vec<KernelArg> = [F32, U64, U32, U64]
            .into_iter()
            .map(|elem| {
                let bytes = vec![0; 16 * if elem == U64 { 8 } else { 4 }];
                KernelArg::Buffer(TypedBuffer::new(elem, vec![16], vec![1], bytes))
            })
            .collect();
        match run_launch(&k, &mut args) {
            Err(KernelTrap::Unsupported(why)) => assert!(why.starts_with(name), "{why}"),
            other => panic!("{name} ran: {other:?}"),
        }
    }
}

fn store(dst: u32, src: Place, reduce: Option<AtomicOp>) -> Stmt {
    Stmt::CopyTensorStore {
        dst,
        map: global(1),
        coords: vec![u(0)],
        src,
        reduce,
        im2col: false,
        l2: None,
    }
}

#[test]
fn a_store_needs_a_writable_tensor_and_a_shared_source_of_its_type() {
    // buffer 3 is the writable `U64` one, so the barrier array (1) is the matching source
    assert_eq!(checked(store(3, at(1), None)), Ok(()), "the control");
    assert!(
        checked(store(0, at(0), None)).is_err(),
        "a read-only tensor"
    );
    assert!(
        checked(store(3, at(0), None)).is_err(),
        "another element type"
    );
    assert!(
        checked(store(3, global(1), None)).is_err(),
        "a global source"
    );
}

#[test]
fn every_reduce_but_exchange_is_admitted_where_the_type_has_it() {
    use AtomicOp::{Add, And, Dec, Exchange, Inc, Max, Min, Or, Xor};
    for op in [Add, Max, Min, And, Or, Xor] {
        assert_eq!(checked(store(3, at(1), Some(op))), Ok(()), "{op:?}");
    }
    // `Inc` and `Dec` are `U32` only, and the tensor here is `U64`
    for op in [Exchange, Inc, Dec] {
        assert!(checked(store(3, at(1), Some(op))).is_err(), "{op:?}");
    }
}

#[test]
fn a_reducing_store_is_an_atomic_effect_and_a_plain_one_is_not() {
    let plain = effects(&kernel(vec![store(3, at(1), None)]));
    assert!(plain.writes.contains(&Storage::Buffer(3)));
    assert!(!plain.atomics.contains(&Storage::Buffer(3)));
    let reducing = effects(&kernel(vec![store(3, at(1), Some(AtomicOp::Add))]));
    assert!(reducing.atomics.contains(&Storage::Buffer(3)));
}

#[test]
fn the_interpreter_refuses_a_store_by_name() {
    let k = kernel(vec![store(3, at(1), None)]);
    let mut args: Vec<KernelArg> = [F32, U64, U32, U64]
        .into_iter()
        .map(|elem| {
            let bytes = vec![0; 16 * if elem == U64 { 8 } else { 4 }];
            KernelArg::Buffer(TypedBuffer::new(elem, vec![16], vec![1], bytes))
        })
        .collect();
    match run_launch(&k, &mut args) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.starts_with("CopyTensorStore"), "{why}"),
        other => panic!("it ran: {other:?}"),
    }
}

fn im2col(dims: usize, offsets: Vec<ScalarExpr>) -> Stmt {
    Stmt::CopyTensor {
        dst: at(0),
        src: 0,
        map: global(1),
        coords: vec![u(0); dims],
        bar: at(1),
        im2col_offsets: offsets,
        l2: None,
    }
}

#[test]
fn an_im2col_load_takes_two_offsets_fewer_than_its_three_to_five_coordinates() {
    for dims in 3..=5 {
        assert_eq!(
            checked(im2col(dims, vec![u(0); dims - 2])),
            Ok(()),
            "{dims}"
        );
        for wrong in [dims - 1, dims - 3] {
            // zero offsets is the tile mode, which is admitted
            if wrong != 0 {
                assert!(
                    checked(im2col(dims, vec![u(0); wrong])).is_err(),
                    "{dims}/{wrong}"
                );
            }
        }
    }
    assert!(checked(im2col(2, vec![u(0)])).is_err(), "two dimensions");
    let float = vec![ScalarExpr::Const(0.0)];
    assert!(checked(im2col(3, float)).is_err(), "a float offset");
}

#[test]
fn an_im2col_store_needs_three_dimensions() {
    let with = |dims| Stmt::CopyTensorStore {
        dst: 3,
        map: global(1),
        coords: vec![u(0); dims],
        src: at(1),
        reduce: None,
        im2col: true,
        l2: None,
    };
    assert_eq!(checked(with(3)), Ok(()), "the control");
    assert!(checked(with(2)).is_err());
}

/// `s` with `priority` as its L2 eviction priority.
fn with_l2(mut s: Stmt, priority: L2Eviction) -> Stmt {
    match &mut s {
        Stmt::CopyTensor { l2, .. }
        | Stmt::PrefetchTensor { l2, .. }
        | Stmt::CopyTensorStore { l2, .. } => *l2 = Some(priority.into()),
        other => panic!("no L2 priority on {other:?}"),
    }
    s
}

#[test]
fn every_l2_priority_is_admitted_on_the_load_the_prefetch_and_the_store() {
    let prefetch = Stmt::PrefetchTensor {
        src: 0,
        map: global(1),
        coords: vec![u(0)],
        l2: None,
    };
    for priority in [
        L2Eviction::Normal,
        L2Eviction::Unchanged,
        L2Eviction::First,
        L2Eviction::Last,
    ] {
        for s in [good(), prefetch.clone(), store(3, at(1), None)] {
            assert_eq!(checked(with_l2(s, priority)), Ok(()), "{priority:?}");
        }
    }
}

#[test]
fn a_priority_survives_serialization_and_a_statement_without_one_still_loads() {
    let s = with_l2(good(), L2Eviction::First);
    let mut json = serde_json::to_value(&s).unwrap();
    assert_eq!(serde_json::from_value::<Stmt>(json.clone()).unwrap(), s);
    assert!(
        json["CopyTensor"]
            .as_object_mut()
            .unwrap()
            .remove("l2")
            .is_some()
    );
    assert_eq!(serde_json::from_value::<Stmt>(json).unwrap(), good());
}

fn range(base: Place, primary_bytes: u32, total_bytes: u32) -> L2Policy {
    L2Policy::Range {
        base,
        primary: L2Eviction::Last,
        secondary: L2Secondary::First,
        primary_bytes,
        total_bytes,
    }
}

/// The load, the prefetch and the store, each with `policy`.
fn each_with(policy: &L2Policy) -> [Stmt; 3] {
    let prefetch = Stmt::PrefetchTensor {
        src: 0,
        map: global(1),
        coords: vec![u(0)],
        l2: None,
    };
    [good(), prefetch, store(3, at(1), None)].map(|mut s| {
        match &mut s {
            Stmt::CopyTensor { l2, .. }
            | Stmt::PrefetchTensor { l2, .. }
            | Stmt::CopyTensorStore { l2, .. } => *l2 = Some(policy.clone()),
            other => panic!("no L2 policy on {other:?}"),
        }
        s
    })
}

#[test]
fn a_fraction_policy_is_admitted_on_each_tensor_map_statement() {
    let policy = L2Policy::Hint(L2Hint::Fraction {
        primary: L2Eviction::Last,
        secondary: L2Secondary::Unchanged,
        fraction: L2Fraction::new(0.25).unwrap(),
    });
    for s in each_with(&policy) {
        assert_eq!(checked(s.clone()), Ok(()), "{s:?}");
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<Stmt>(&json).unwrap(), s);
    }
}

#[test]
fn a_fraction_is_above_zero_and_at_most_one_also_when_deserialized() {
    for ok in [f32::from_bits(1), 0.5, 1.0] {
        assert_eq!(L2Fraction::new(ok).map(L2Fraction::get), Some(ok));
        let json = ok.to_bits().to_string();
        assert!(serde_json::from_str::<L2Fraction>(&json).is_ok(), "{ok}");
    }
    let above_one = f32::from_bits(1.0f32.to_bits() + 1);
    for bad in [0.0, -0.0, -0.5, above_one, f32::INFINITY, f32::NAN] {
        assert_eq!(L2Fraction::new(bad), None, "{bad}");
        let json = bad.to_bits().to_string();
        assert!(serde_json::from_str::<L2Fraction>(&json).is_err(), "{bad}");
    }
}

#[test]
fn a_range_policy_takes_a_global_element_and_a_first_size_within_the_total() {
    // the control: a range on a readable and on a writable buffer, the two sizes equal or not, up to the type's bound
    for ok in [
        range(global(0), 64, 256),
        range(global(3), 256, 256),
        range(global(2), 0, u32::MAX),
    ] {
        for s in each_with(&ok) {
            assert_eq!(checked(s), Ok(()), "{ok:?}");
        }
    }
    for (what, bad) in [
        ("a first size above the total", range(global(0), 257, 256)),
        ("a shared element", range(at(0), 64, 256)),
        ("no such buffer", range(global(9), 64, 256)),
        (
            "a float coordinate",
            range(
                Place::Logical {
                    buffer: 0,
                    coords: vec![ScalarExpr::Const(0.0)],
                },
                64,
                256,
            ),
        ),
    ] {
        for s in each_with(&bad) {
            assert!(checked(s).is_err(), "{what} is admitted");
        }
    }
}

#[test]
fn a_range_base_is_not_a_read_of_its_buffer() {
    let [load, ..] = each_with(&range(global(2), 64, 256));
    let e = effects(&kernel(vec![load]));
    assert!(!e.reads.contains(&Storage::Buffer(2)));
    assert!(e.reads.contains(&Storage::Buffer(0)), "the control");
}
