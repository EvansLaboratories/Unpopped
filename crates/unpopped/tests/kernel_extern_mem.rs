// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Memory operands of `Stmt::ExternCall`** (ROADMAP U11, union row Triton 65: inline asm with memory operands). A
//! declaration lists its memory operands (an element type and a declared access each), a call passes one [`Place`] per
//! operand, and the checker holds the call to the declaration: the count, the element type, the role the access
//! needs, and a space the declaration lists. A place, never a view value. The oracle and `unpopped-cpu-c` do not run
//! such a call, so they refuse it by name; the effects analysis counts each place as read and written.

use unpopped::effects::{Storage, module_effects};
use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    Block, BodyText, BufferRole, Effects, ExternDecl, KernelError, KernelFn, MemAccess, MemOperand,
    Module, Param, Place, Stmt, TargetBody, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_module;
use unpopped_vocab::ElementKind::{F32, U32};

fn cu(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn global(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![cu(0)],
    }
}

fn shared() -> Place {
    Place::Alloc {
        alloc: 0,
        index: cu(0),
    }
}

/// `main(a: U32 read-write, b: U32 read-only)` with one `Shared` `U32` array, on one block of four threads.
fn main_fn(places: Vec<Place>) -> KernelFn {
    KernelFn::new(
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
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]))
    .with_allocs(vec![AllocDecl::new(
        "s",
        MemorySpace::Shared,
        U32,
        Extent::Static(4),
    )])
}

/// `stage(&global in, &shared out)`: reads a global word and writes a `Shared` one.
fn stage() -> ExternDecl {
    let mut d = ExternDecl::new("stage", vec![], vec![], Effects::opaque())
        .with_mem(MemOperand::new(U32, MemAccess::Read))
        .with_mem(MemOperand::new(U32, MemAccess::Write));
    d.effects.reads = vec![MemorySpace::Global];
    d.effects.writes = vec![MemorySpace::Shared];
    d
}

fn module(places: Vec<Place>, d: ExternDecl) -> Module {
    Module::new(vec![main_fn(places)]).with_externs(vec![d])
}

fn refused(m: &Module, text: &str) {
    match check_module(m, 0) {
        Err(KernelError::ExternUnsupported { what }) => {
            assert!(what.contains(text), "{what:?} does not mention {text:?}");
        }
        other => panic!("expected an ExternUnsupported mentioning {text:?}, got {other:?}"),
    }
}

#[test]
fn a_call_with_a_place_per_operand_checks() {
    let m = module(vec![global(1), shared()], stage());
    assert_eq!(check_module(&m, 0), Ok(()));
}

#[test]
fn a_call_is_held_to_the_operands_of_its_declaration() {
    let d = stage;
    refused(&module(vec![global(1)], d()), "different number of places");
    refused(
        &module(vec![global(1), shared(), shared()], d()),
        "different number of places",
    );
    // the declared access needs a role: `a` reads and writes, `b` only reads
    refused(
        &module(vec![global(1), global(1)], d()),
        "role the declaration uses",
    );
    // a space the declaration does not list: the write goes to global memory, the declaration lists Shared
    refused(
        &module(vec![global(1), global(0)], d()),
        "space the declaration does not list",
    );
    refused(
        &module(vec![shared(), shared()], d()),
        "space the declaration does not list",
    );
    // the element type
    let mut f32_out = d();
    f32_out.mem[1] = MemOperand::new(F32, MemAccess::Write);
    match check_module(&module(vec![global(1), shared()], f32_out), 0) {
        Err(KernelError::TypeMismatch { what }) => assert!(what.contains("memory operand")),
        other => panic!("expected a type mismatch, got {other:?}"),
    }
}

fn with_mem(f: impl FnOnce(&mut ExternDecl)) -> Module {
    let mut d = stage();
    f(&mut d);
    module(vec![global(1), shared()], d)
}

#[test]
fn a_declaration_agrees_with_its_operands_in_both_directions() {
    // an operand that reads, and no read space declared
    refused(
        &with_mem(|d| d.effects.reads.clear()),
        "memory operands do not match",
    );
    refused(
        &with_mem(|d| d.effects.writes.clear()),
        "memory operands do not match",
    );
    // a declared space and no operand that uses it
    refused(
        &with_mem(|d| d.mem[0] = MemOperand::new(U32, MemAccess::Write)),
        "memory operands do not match",
    );
    refused(&with_mem(|d| d.mem.clear()), "memory operands do not match");
    // read-write operands satisfy both lists
    let both = with_mem(|d| {
        d.mem[1] = MemOperand::new(U32, MemAccess::ReadWrite);
        d.effects.reads.push(MemorySpace::Shared);
    });
    assert_eq!(check_module(&both, 0), Ok(()));
}

#[test]
fn a_pure_call_has_no_memory_and_some_spaces_cannot_be_named() {
    let pure = ExternDecl::new("p", vec![], vec![U32], Effects::pure())
        .with_mem(MemOperand::new(U32, MemAccess::Read));
    refused(
        &module(vec![global(1)], pure),
        "pure declaration with a memory",
    );
    refused(
        &with_mem(|d| d.effects.reads.push(MemorySpace::Tile)),
        "cannot name",
    );
    refused(
        &with_mem(|d| d.effects.writes.push(MemorySpace::Constant)),
        "cannot name",
    );
}

#[test]
fn a_reference_is_refused_beside_memory_operands() {
    let reference = KernelFn::new("r", U32, vec![], vec![], Block(vec![]));
    let d = stage().with_reference(1);
    let m = Module::new(vec![main_fn(vec![global(1), shared()]), reference]).with_externs(vec![d]);
    refused(&m, "reference on a declaration with memory operands");
}

#[test]
fn an_asm_body_numbers_its_memory_operands_after_the_parameters() {
    // one parameter, two memory operands, no result: operands 0, 1, 2
    let with = |t: &str| {
        let mut d = stage().with_body(TargetBody::new(
            "cuda-ptx",
            BodyText::Asm {
                template: t.into(),
                constraints: String::new(),
            },
        ));
        d.params = vec![U32];
        let mut m = module(vec![global(1), shared()], d);
        if let Stmt::ExternCall { args, .. } = &mut m.fns[0].body.0[0] {
            args.push(cu(1));
        }
        m
    };
    assert_eq!(check_module(&with("st {2}, {1}, {0};"), 0), Ok(()));
    refused(&with("st {3}, {1}, {0};"), "past the declaration's");
}

fn buffer() -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(U32, vec![4], vec![1], vec![0; 16]))
}

#[test]
fn the_oracle_refuses_a_call_with_memory_operands_by_name() {
    let m = module(vec![global(1), shared()], stage());
    assert_eq!(check_module(&m, 0), Ok(()));
    let mut args = [buffer(), buffer()];
    match run_launch_module(&m, 0, &mut args) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("memory operands"), "{why}"),
        other => panic!("expected the refusal, got {other:?}"),
    }
}

#[test]
fn the_effects_count_each_place_as_read_and_written() {
    let m = module(vec![global(1), shared()], stage());
    let e = module_effects(&m, 0).expect("entry");
    assert!(e.reads.contains(&Storage::Buffer(1)), "{:?}", e.reads);
    assert!(e.writes.contains(&Storage::Buffer(1)), "{:?}", e.writes);
    assert!(e.writes.contains(&Storage::Alloc(0)), "{:?}", e.writes);
    // control: the same call with no operands touches no buffer
    let none = Module::new(vec![main_fn(vec![])]).with_externs(vec![ExternDecl::new(
        "n",
        vec![],
        vec![],
        Effects::opaque(),
    )]);
    let e = module_effects(&none, 0).expect("entry");
    assert!(e.reads.is_empty() && e.writes.is_empty());
}

/// `main` with a `Tensor` allocation of `lanes` cells beside the `Shared` array, and a call that writes one cell of it.
fn tensor_module(cells: u32, index: ScalarExpr) -> Module {
    let mut m = module(vec![global(1), Place::Alloc { alloc: 1, index }], stage());
    m.fns[0].allocs.push(AllocDecl::new(
        "tmem",
        MemorySpace::Tensor,
        U32,
        Extent::Static(cells),
    ));
    m.externs[0].effects.writes = vec![MemorySpace::Tensor];
    m
}

#[test]
fn a_tensor_memory_cell_is_a_memory_operand() {
    let m = tensor_module(128 * 8, cu(130));
    assert_eq!(check_module(&m, 0), Ok(()));
    let e = module_effects(&m, 0).expect("entry");
    assert!(e.writes.contains(&Storage::Alloc(1)), "{:?}", e.writes);
    let mut args = [buffer(), buffer()];
    match run_launch_module(&m, 0, &mut args) {
        Err(KernelTrap::Unsupported(why)) => assert!(why.contains("memory operands"), "{why}"),
        other => panic!("expected the refusal, got {other:?}"),
    }
}

#[test]
fn a_tensor_operand_is_held_to_the_tensor_memory_rules() {
    // not 128 lanes of whole columns
    assert!(matches!(
        check_module(&tensor_module(64, cu(0)), 0),
        Err(KernelError::Tcgen05Unsupported { .. })
    ));
    // a cell index that is not an integer
    assert!(matches!(
        check_module(
            &tensor_module(128, ScalarExpr::Bitcast(Box::new(cu(0)), F32)),
            0
        ),
        Err(KernelError::BadPlace { buffer: 1 })
    ));
    // the space has to be listed like any other
    let mut m = tensor_module(128, cu(0));
    m.externs[0].effects.writes = vec![MemorySpace::Shared];
    refused(&m, "space the declaration does not list");
    // no launch, no tensor memory
    let mut m = tensor_module(128, cu(0));
    m.fns[0].launch = None;
    assert!(check_module(&m, 0).is_err());
}

/// An operand the declaration reads needs a buffer that can be read: a write-only buffer is refused, a readable one
/// admitted.
#[test]
fn a_read_operand_needs_a_readable_buffer() {
    let with_c = |place: Place| {
        let mut m = module(vec![place, shared()], stage());
        m.fns[0]
            .params
            .push(Param::buffer("c", U32, BufferRole::Write, Some(1)));
        m
    };
    refused(&with_c(global(2)), "role the declaration uses");
    assert_eq!(check_module(&with_c(global(1)), 0), Ok(()));
}
