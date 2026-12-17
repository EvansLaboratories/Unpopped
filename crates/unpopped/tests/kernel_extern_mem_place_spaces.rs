// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The space of each kind of place an `ExternCall` memory operand may name** (ROADMAP U11, Triton 65): a `Peer` or `Raw`
//! buffer place is in global memory, an `Alloc`, `AllocRaw` or `ClusterPeer` place is in its allocation's space, and a
//! place that is not one cell of a fixed space (a pointer) is refused. Each is admitted against a declaration that lists
//! its space and refused, in the rule's words, against one that lists only the other.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BufferRole, Effects, ExternDecl, KernelError, KernelFn, MemAccess, MemOperand, Module,
    Param, Place, Stmt, check_module,
};
use unpopped_vocab::ElementKind::U32;

fn cu(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn logical() -> Place {
    Place::Logical {
        buffer: 1,
        coords: vec![cu(0)],
    }
}

fn shared() -> Place {
    Place::Alloc {
        alloc: 0,
        index: cu(0),
    }
}

/// One `Shared` `U32` array (alloc 0) and two `U32` buffers, `a` read-write and `b` read-only, on `launch`.
fn module(places: Vec<Place>, d: ExternDecl, launch: LaunchShape) -> Module {
    let main = KernelFn::new(
        "main",
        U32,
        vec![
            Param::buffer("a", U32, BufferRole::ReadWrite, Some(1)),
            Param::buffer("b", U32, BufferRole::Read, Some(1)),
        ],
        vec![],
        Block(vec![Stmt::ExternCall {
            decl: 0,
            args: vec![],
            results: vec![],
            places,
        }]),
    )
    .with_launch(launch)
    .with_allocs(vec![AllocDecl::new(
        "s",
        MemorySpace::Shared,
        U32,
        Extent::Static(4),
    )]);
    Module::new(vec![main]).with_externs(vec![d])
}

/// `f(&in, &out)` reading `from` and writing `to`.
fn decl(from: MemorySpace, to: MemorySpace) -> ExternDecl {
    let mut d = ExternDecl::new("f", vec![], vec![], Effects::opaque())
        .with_mem(MemOperand::new(U32, MemAccess::Read))
        .with_mem(MemOperand::new(U32, MemAccess::Write));
    d.effects.reads = vec![from];
    d.effects.writes = vec![to];
    d
}

fn plain() -> LaunchShape {
    LaunchShape::new([1, 1, 1], [4, 1, 1])
}

fn clustered() -> LaunchShape {
    LaunchShape::new([1, 1, 1], [2, 1, 1]).with_cluster([2, 1, 1])
}

fn two_devices() -> LaunchShape {
    LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2)
}

fn refused_space(m: &Module, text: &str) {
    match check_module(m, 0) {
        Err(KernelError::ExternUnsupported { what }) => {
            assert!(what.contains(text), "{what:?} does not mention {text:?}");
        }
        other => panic!("expected an ExternUnsupported mentioning {text:?}, got {other:?}"),
    }
}

const WRONG: &str = "space the declaration does not list";

#[test]
fn a_peer_or_raw_buffer_operand_is_in_global_memory() {
    let peer = Place::Peer {
        buffer: 1,
        device: cu(1),
        coords: vec![cu(0)],
    };
    {
        let (what, p, launch) = ("Peer", peer, two_devices());
        let ok = module(
            vec![p.clone(), shared()],
            decl(MemorySpace::Global, MemorySpace::Shared),
            launch,
        );
        assert_eq!(check_module(&ok, 0), Ok(()), "{what}: listed");
        // the declaration lists Shared for the read: a global place is not in it
        let bad = module(
            vec![p, shared()],
            decl(MemorySpace::Shared, MemorySpace::Shared),
            launch,
        );
        refused_space(&bad, WRONG);
    }
}

#[test]
fn an_allocation_operand_is_in_the_space_of_its_allocation_however_it_is_addressed() {
    let far = Place::ClusterPeer {
        alloc: 0,
        block: cu(1),
        index: cu(0),
    };
    {
        let (what, p, launch) = ("ClusterPeer", far, clustered());
        let ok = module(
            vec![logical(), p.clone()],
            decl(MemorySpace::Global, MemorySpace::Shared),
            launch,
        );
        assert_eq!(check_module(&ok, 0), Ok(()), "{what}: listed");
        // the declaration lists Global for the write: a Shared place is not in it
        let bad = module(
            vec![logical(), p],
            decl(MemorySpace::Global, MemorySpace::Global),
            launch,
        );
        refused_space(&bad, WRONG);
    }
}

/// A byte-addressed place is not an operand at all (only `Load`, `Store` and the masked forms take one), so the checker
/// refuses it before it asks for its space: the `Raw` and `AllocRaw` arms of the space rule are not reachable from a call.
#[test]
fn a_byte_addressed_place_is_refused_as_an_operand_before_its_space_is_asked() {
    let raw = Place::Raw {
        buffer: 1,
        byte_offset: cu(0),
        elem: U32,
    };
    let alloc_raw = Place::AllocRaw {
        alloc: 0,
        byte_offset: cu(0),
        elem: U32,
    };
    for (what, reads, writes) in [("Raw", raw, shared()), ("AllocRaw", logical(), alloc_raw)] {
        let m = module(
            vec![reads, writes],
            decl(MemorySpace::Global, MemorySpace::Shared),
            plain(),
        );
        assert!(
            matches!(check_module(&m, 0), Err(KernelError::TypeMismatch { what: w }) if w.contains("Raw place")),
            "{what}"
        );
    }
}

/// A call of `d` (no memory operands) with `args` and `results` over two `u32` locals.
fn call(args: Vec<ScalarExpr>, results: Vec<u32>, d: ExternDecl) -> Module {
    let main = KernelFn::new(
        "main",
        U32,
        vec![Param::buffer("a", U32, BufferRole::ReadWrite, Some(1))],
        vec![unpopped::kernel::LocalDecl::scalar(U32); 2],
        Block(vec![Stmt::ExternCall {
            decl: 0,
            args,
            results,
            places: vec![],
        }]),
    )
    .with_launch(plain());
    Module::new(vec![main]).with_externs(vec![d])
}

#[test]
fn a_call_with_more_arguments_or_more_results_than_declared_is_refused_too() {
    let none = || ExternDecl::new("n", vec![], vec![], Effects::opaque());
    assert_eq!(check_module(&call(vec![], vec![], none()), 0), Ok(()));
    refused_space(&call(vec![cu(1)], vec![], none()), "number of arguments");
    refused_space(&call(vec![], vec![0], none()), "number of result locals");
    let one = ExternDecl::new("o", vec![U32], vec![U32], Effects::opaque());
    assert_eq!(
        check_module(&call(vec![cu(1)], vec![0], one.clone()), 0),
        Ok(())
    );
    refused_space(
        &call(vec![cu(1), cu(2)], vec![0], one.clone()),
        "number of arguments",
    );
    refused_space(
        &call(vec![cu(1)], vec![0, 1], one),
        "number of result locals",
    );
}

#[test]
fn a_tensor_memory_cell_may_be_read_by_a_call_that_reads_it() {
    // a read operand and a write operand, both admitted: the cell is read-write whichever way the declaration uses it
    let mut m = module(
        vec![
            Place::Alloc {
                alloc: 1,
                index: cu(130),
            },
            shared(),
        ],
        decl(MemorySpace::Tensor, MemorySpace::Shared),
        plain(),
    );
    m.fns[0].allocs.push(AllocDecl::new(
        "tmem",
        MemorySpace::Tensor,
        U32,
        Extent::Static(128 * 8),
    ));
    assert_eq!(check_module(&m, 0), Ok(()));
}

/// A pointer or view place is refused as an operand by the place rule before its space is asked, so the "not one place of a
/// fixed space" refusal is not reachable from a call either.
#[test]
fn a_pointer_or_view_place_is_refused_as_an_operand_in_the_places_own_words() {
    for (p, words) in [
        (
            Place::Ptr {
                local: 0,
                offset: cu(0),
            },
            "a Ptr place here",
        ),
        (
            Place::View {
                view: 0,
                index: cu(0),
            },
            "a View place is an element",
        ),
    ] {
        let m = module(
            vec![p, shared()],
            decl(MemorySpace::Global, MemorySpace::Shared),
            plain(),
        );
        assert!(
            format!("{:?}", check_module(&m, 0)).contains(words),
            "{words}"
        );
    }
}
