// SPDX-License-Identifier: MIT OR Apache-2.0
//! A layout and a swizzle on an allocation (ROADMAP T1, `docs/design-swizzled-allocation.md`): `AllocDecl::layout` and
//! `align_bytes`, the checker rules with an accepted control beside each refusal, the oracle's meaning (a layout permutes the
//! storage, so a kernel that only uses `Place::Alloc` computes the same result, and `Place::AllocRaw` sees the physical bytes),
//! and the serde default (a document written before the field loads with `None`).

use unpopped::exec::{AllocDecl, AllocLayout, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, U8, U32};
use unpopped_vocab::layout_algebra::Swizzle;

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn layout(text: &str) -> AllocLayout {
    text.parse().unwrap_or_else(|e| panic!("{text}: {e:?}"))
}

/// `out[t] = sh[63 - t]` after every thread stored `in[t]` to `sh[t]`: 64 threads, one `U32` shared array.
fn kernel(alloc: AllocDecl) -> KernelFn {
    let rev = ScalarExpr::Sub(Box::new(ScalarExpr::ConstInt(63, U32)), Box::new(tid()));
    let body = vec![
        Stmt::Load {
            local: 0,
            place: at(0, tid()),
        },
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: tid(),
            },
            value: ScalarExpr::Local(0),
        },
        Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        },
        Stmt::Load {
            local: 1,
            place: Place::Alloc {
                alloc: 0,
                index: rev,
            },
        },
        Stmt::Store {
            place: at(1, tid()),
            value: ScalarExpr::Local(1),
        },
    ];
    KernelFn::new(
        "layout",
        ElementKind::I32,
        vec![
            Param::buffer("in", U32, BufferRole::Read, Some(1)),
            Param::buffer("out", U32, BufferRole::Write, Some(1)),
        ],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
    .with_allocs(vec![alloc])
}

fn shared_u32(extent: u32) -> AllocDecl {
    AllocDecl::new("sh", MemorySpace::Shared, U32, Extent::Static(extent))
}

fn run(k: &KernelFn) -> Vec<u32> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let data: Vec<u8> = (0..64u32).flat_map(|i| (i * 7 + 3).to_le_bytes()).collect();
    let buf = |bytes| KernelArg::Buffer(TypedBuffer::new(U32, vec![64], vec![1], bytes));
    let mut args = vec![buf(data), buf(vec![0u8; 256])];
    run_launch(k, &mut args).unwrap_or_else(|e| panic!("{e:?}"));
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!()
    };
    out.bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn refused(k: &KernelFn) -> &'static str {
    match check_kernel(k) {
        Err(KernelError::AllocLayout { why, .. }) => why,
        other => panic!("expected an AllocLayout refusal, got {other:?}"),
    }
}

#[test]
fn a_layout_permutes_storage_and_changes_no_result() {
    let plain = run(&kernel(shared_u32(64)));
    let want: Vec<u32> = (0..64u32).map(|t| (63 - t) * 7 + 3).collect();
    assert_eq!(plain, want, "the unlaid-out run");
    // a transpose, an identity, and a swizzle on top of each (byte swz(2,2,3): period 128 bytes = 32 U32 elements)
    let swz = Swizzle::new(2, 2, 3).unwrap();
    for text in ["(8,8):(1,8)", "(8,8):(8,1)", "64:1", "(4,16):(16,1)"] {
        let l = layout(text);
        let decl = shared_u32(64).with_layout(l.clone());
        assert_eq!(run(&kernel(decl)), want, "layout {text}");
        let decl = shared_u32(64)
            .with_layout(l.with_swizzle(swz))
            .with_align_bytes(128);
        assert_eq!(run(&kernel(decl)), want, "layout {text} under {swz}");
    }
}

/// The probe kernel: store `value` at logical `store_at`, then read the PHYSICAL byte `raw_at` through `AllocRaw`.
fn raw_kernel(
    decl: &AllocDecl,
    elem: ElementKind,
    (store_at, value): (i64, i64),
    raw_at: i64,
) -> KernelFn {
    let stored = ScalarExpr::Cast(
        Box::new(ScalarExpr::ConstInt(i128::from(value), U32)),
        CastSpec {
            to: elem,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    );
    let place = |index| Place::Alloc { alloc: 0, index };
    let k = KernelFn::new(
        "raw",
        ElementKind::I32,
        vec![Param::buffer("out", elem, BufferRole::Write, Some(1))],
        vec![LocalDecl::scalar(elem)],
        Block(vec![
            Stmt::Store {
                place: place(ScalarExpr::ConstInt(i128::from(store_at), U32)),
                value: stored,
            },
            Stmt::Load {
                local: 0,
                place: Place::AllocRaw {
                    alloc: 0,
                    byte_offset: ScalarExpr::ConstInt(i128::from(raw_at), U32),
                    elem,
                },
            },
            Stmt::Store {
                place: at(0, ScalarExpr::ConstInt(0, U32)),
                value: ScalarExpr::Local(0),
            },
        ]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
    .with_allocs(vec![decl.clone()]);
    assert_eq!(check_kernel(&k), Ok(()));
    k
}

/// Run `raw_kernel` once:
/// `Some(bytes)` when the byte holds the stored value, `None` when the read traps (a byte never stored is uninitialised).
fn raw_probe(
    decl: &AllocDecl,
    elem: ElementKind,
    store: (i64, i64),
    raw_at: i64,
) -> Option<Vec<u8>> {
    let k = raw_kernel(decl, elem, store, raw_at);
    let zero = vec![0; if elem == U8 { 1 } else { 4 }];
    let mut args = vec![KernelArg::Buffer(TypedBuffer::new(
        elem,
        vec![1],
        vec![1],
        zero,
    ))];
    run_launch(&k, &mut args).ok()?;
    let KernelArg::Buffer(out) = &args[0] else {
        unreachable!()
    };
    Some(out.bytes.clone())
}

#[test]
fn the_layout_is_observable_through_alloc_raw_at_the_physical_byte() {
    // swz(3,4,3) over a 1024-byte U8 array: logical index 0x80 lands at byte 0x90 (bit 7 XORed into bit 4)
    let shared = || AllocDecl::new("sh", MemorySpace::Shared, U8, Extent::Static(1024));
    let swizzled = shared()
        .with_layout(layout("swz(3,4,3)(1024:1)"))
        .with_align_bytes(1024);
    let store = (0x80, 0xab);
    assert_eq!(
        raw_probe(&swizzled, U8, store, 0x90),
        Some(vec![0xab]),
        "byte 0x90 holds the stored value"
    );
    // the control: byte 0x80, where the unswizzled array would hold it, was never written
    assert_eq!(raw_probe(&swizzled, U8, store, 0x80), None);
    // and without the layout the value is at byte 0x80
    assert_eq!(raw_probe(&shared(), U8, store, 0x80), Some(vec![0xab]));
}

#[test]
fn the_swizzle_is_read_over_elements_for_a_wide_element() {
    // byte swz(2,2,3) over 64 U32 (256 bytes) is the element swizzle (2,0,3): bits [3,5) XORed into bits [0,2), so logical index
    // 8 lands at element 9 (byte 36). Read over bytes without the element conversion it would stay at element 8 (byte 32).
    let swizzled = shared_u32(64)
        .with_layout(layout("swz(2,2,3)(64:1)"))
        .with_align_bytes(128);
    let store = (8, 77);
    assert_eq!(
        raw_probe(&swizzled, U32, store, 36),
        Some(77u32.to_le_bytes().to_vec()),
        "element 9 (byte 36) holds the stored value"
    );
    assert_eq!(
        raw_probe(&swizzled, U32, store, 32),
        None,
        "element 8 (byte 32) was never written"
    );
}

/// A kernel with no body, one parameter and one allocation: the shape the dynamic-extent rule needs.
fn empty_kernel(alloc: AllocDecl) -> KernelFn {
    KernelFn::new(
        "d",
        ElementKind::I32,
        vec![Param::scalar("n", ElementKind::I32, 0)],
        vec![LocalDecl::scalar(ElementKind::I32)],
        Block(vec![]),
    )
    .with_launch(LaunchShape::new([64, 1, 1], [1, 1, 1]))
    .with_allocs(vec![alloc])
}

#[test]
fn a_layout_needs_a_shared_static_allocation_of_its_own_size() {
    let ok = shared_u32(64).with_layout(layout("(8,8):(1,8)"));
    assert_eq!(check_kernel(&kernel(ok)), Ok(()));
    // 1. space: a layout belongs to a Shared or a Private allocation (a Private array is one per thread; docs/design-dynamic-layout.md section 9)
    let private = AllocDecl::new("p", MemorySpace::Private, U32, Extent::Static(64))
        .with_layout(layout("(8,8):(1,8)"));
    assert_eq!(
        check_kernel(&kernel(private.clone())),
        Ok(()),
        "a Private layout is accepted"
    );
    // but a swizzle is a shared-memory bank pattern: refused by name on a Private array
    let swz = Swizzle::new(2, 2, 3).unwrap();
    let swizzled = AllocDecl::new("p", MemorySpace::Private, U32, Extent::Static(64))
        .with_layout(layout("(8,8):(1,8)").with_swizzle(swz))
        .with_align_bytes(128);
    assert!(refused(&kernel(swizzled)).contains("no banks"));
    let constant = AllocDecl::new("c", MemorySpace::Constant, U32, Extent::Static(64))
        .with_layout(layout("(8,8):(1,8)"));
    assert!(refused(&kernel(constant)).contains("Shared or Private"));
    // 2. size: the layout's size equals the extent, and a dynamic extent is refused with a layout
    let small = shared_u32(32).with_layout(layout("(8,8):(1,8)"));
    assert!(refused(&kernel(small)).contains("size"));
    let dynamic = AllocDecl::new("d", MemorySpace::Shared, U32, Extent::Param(0));
    assert!(
        refused(&empty_kernel(
            dynamic.clone().with_layout(layout("(8,8):(1,8)"))
        ))
        .contains("Static")
    );
    // the control: the same dynamic allocation without a layout is accepted
    assert_eq!(check_kernel(&empty_kernel(dynamic)), Ok(()));
}

#[test]
fn a_layout_must_stay_in_range_and_be_injective() {
    // 3. range: a layout whose cosize exceeds the extent
    let wide = shared_u32(64).with_layout(layout("(8,8):(1,9)"));
    assert!(refused(&kernel(wide)).contains("cosize"));
    // 4. injective: (2,2):(1,0) aliases; the control (2,2):(1,2) does not
    let four = |text| {
        AllocDecl::new("a", MemorySpace::Shared, U32, Extent::Static(4)).with_layout(layout(text))
    };
    assert!(refused(&kernel(four("(2,2):(1,0)"))).contains("injective"));
    assert_eq!(check_kernel(&kernel(four("(2,2):(1,2)"))), Ok(()));
}

#[test]
fn a_swizzle_must_divide_the_extent_clear_the_element_and_be_aligned() {
    // 5. swizzle: the period must divide the byte extent, the base must be at or above the element width, and the allocation
    // must be aligned to the period
    let swz = |bits, base, shift| Swizzle::new(bits, base, shift).unwrap();
    let swizzled = |text: &str, s: Swizzle| AllocLayout::new(layout(text).layout).with_swizzle(s);
    let aligned = shared_u32(64)
        .with_layout(swizzled("(8,8):(1,8)", swz(2, 2, 3)))
        .with_align_bytes(128);
    assert_eq!(
        check_kernel(&kernel(aligned)),
        Ok(()),
        "the swizzled control"
    );
    let unaligned = shared_u32(64).with_layout(swizzled("64:1", swz(2, 2, 3)));
    assert!(refused(&kernel(unaligned)).contains("align_bytes"));
    let misaligned = shared_u32(64)
        .with_layout(swizzled("64:1", swz(2, 2, 3)))
        .with_align_bytes(64);
    assert!(refused(&kernel(misaligned)).contains("align_bytes"));
    // a base below the element width: a U32 element is 4 bytes, so base 1 would mix bits inside one element
    let low = shared_u32(64)
        .with_layout(swizzled("64:1", swz(2, 1, 3)))
        .with_align_bytes(128);
    assert!(refused(&kernel(low)).contains("below the element width"));
    // an extent the period does not divide (48 elements against a 32-element period)
    let ragged = AllocDecl::new("r", MemorySpace::Shared, U32, Extent::Static(48))
        .with_layout(swizzled("48:1", swz(2, 2, 3)))
        .with_align_bytes(128);
    assert!(refused(&kernel(ragged)).contains("divide"));
    // align_bytes is a power of two on any allocation
    assert!(refused(&kernel(shared_u32(64).with_align_bytes(12))).contains("power of two"));
    assert_eq!(
        check_kernel(&kernel(shared_u32(64).with_align_bytes(16))),
        Ok(())
    );
}

#[test]
fn the_field_round_trips_and_a_document_without_it_loads_with_none() {
    let decl = shared_u32(64)
        .with_layout(layout("swz(2,2,3)((8,8):(1,8))"))
        .with_align_bytes(128);
    let text = serde_json::to_string(&decl).unwrap();
    assert!(text.contains("swz(2,2,3)((8,8):(1,8))"), "{text}");
    let back: AllocDecl = serde_json::from_str(&text).unwrap();
    assert_eq!(back, decl);
    // a plain layout is its bare text
    let plain = shared_u32(64).with_layout(layout("(8,8):(1,8)"));
    let back: AllocDecl = serde_json::from_str(&serde_json::to_string(&plain).unwrap()).unwrap();
    assert_eq!(back, plain);
    // the document before the field: no `layout`, no `align_bytes`
    let old = serde_json::to_value(shared_u32(64)).unwrap();
    assert!(
        old.get("layout").is_none() && old.get("align_bytes").is_none(),
        "{old}"
    );
    let loaded: AllocDecl = serde_json::from_value(old).unwrap();
    assert_eq!((loaded.layout, loaded.align_bytes), (None, None));
    // a malformed layout text is a load error, not a silent identity
    let bad = serde_json::json!({"name":"s","space":"Shared","elem":"u32","extent":{"Static":4},"layout":"not a layout"});
    assert!(serde_json::from_value::<AllocDecl>(bad).is_err());
}
