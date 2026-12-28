// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the element and address places (round 73): the subscripts and indices a place declines, the place and scope an
//! atomic takes from how its address is written, and an address that is not `&p[i]`.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::kernel::{KernelFn, Place, Stmt};
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    // a same-length qualifier keeps each node where the walker reads the original text
    p.parse(src.replace("__shared__", "volatile  "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const HEAD: &str = "__shared__ int s[4]; __shared__ int g[2][2]; ";

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("void k(int* out) {{ {HEAD}{body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn decline(body: &str) -> String {
    match lift(body) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("{body} lifted"),
    }
}

/// The place and scope of the kernel's first atomic.
fn atomic(body: &str) -> (Place, Scope) {
    let k = lift(body).unwrap_or_else(|e| panic!("{body}: {e}"));
    k.body
        .0
        .iter()
        .find_map(|s| match s {
            Stmt::AtomicRmw { place, scope, .. } => Some((place.clone(), *scope)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{body}: no atomic in {:?}", k.body))
}

#[test]
fn a_place_takes_one_integer_subscript() {
    assert!(lift("out[s[1]] = g[1][0];").is_ok(), "the control");
    for body in ["out[0, 1] = 1;", "int* p = out; p[0, 1] = 1;"] {
        let why = decline(body);
        assert!(why.contains("other than one subscript"), "{body}: {why}");
    }
    for body in ["out[d] = 1.0f;", "g[d][0] = 1;"] {
        let src = format!("void k(float* out) {{ {HEAD}float d = 1.0f; {body} }}");
        let got = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]));
        let why = got.expect_err(body).to_string();
        assert!(why.contains("floating-point index"), "{body}: {why}");
    }
}

#[test]
fn an_atomic_on_an_element_keeps_its_typed_place_and_its_scope() {
    let (place, scope) = atomic("atomicAdd(&out[1], 1);");
    assert!(matches!(place, Place::Logical { .. }), "{place:?}");
    assert_eq!(scope, Scope::Device);
    let (place, scope) = atomic("atomicAdd((&out[1]), 1);");
    assert!(matches!(place, Place::Logical { .. }), "{place:?}");
    assert_eq!(scope, Scope::Device);
    let (place, scope) = atomic("atomicAdd(&s[1], 1);");
    assert!(matches!(place, Place::Alloc { .. }), "{place:?}");
    assert_eq!(scope, Scope::Block);
    let (place, scope) = atomic("atomicAdd(&g[1][1], 1);");
    assert!(matches!(place, Place::Alloc { .. }), "{place:?}");
    assert_eq!(scope, Scope::Block);
}

#[test]
fn an_atomic_through_a_pointer_into_a_buffer_has_device_scope() {
    let (_, scope) = atomic("atomicAdd(out + 1, 1);");
    assert_eq!(scope, Scope::Device);
}

#[test]
fn an_address_that_is_not_of_an_element_declines() {
    decline("atomicAdd(*out[1], 1);");
    decline("atomicAdd(out[1], 1);");
}
