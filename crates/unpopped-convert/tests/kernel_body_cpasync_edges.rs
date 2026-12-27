// SPDX-License-Identifier: MIT OR Apache-2.0
//! Edges of the `cp.async` lifts (round 60): the spellings of the shared address, the cache hints of the `ca` and `cg` forms,
//! the sizes the lift does not read and the predicate operand. Each refusal sits beside a control that lifts.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{CacheHint, KernelFn, Stmt};
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src.replace("__shared__", "static    "), None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!(
        "void k(float* out, const float* g, int pred) {{ extern __shared__ float s[]; {body} out[0] = s[0]; }}"
    );
    let ctx =
        LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_dynamic_shared_bytes(64);
    lift_kernel_in(&C, &src, "k", &ctx)
}

fn declines(body: &str, needle: &str) {
    let e = lift(body).expect_err(body).to_string();
    assert!(e.contains(needle), "{body}: {e}");
}

/// A `cp.async` asm statement: `template` over operands `%0` the shared address, `%1` the source, `%2` the size, `%3` the
/// predicate.
fn asm(address: &str, template: &str, size: &str) -> String {
    format!(
        "uint32_t si = {address}; asm volatile(\"{template}\\n\" ::\"r\"(si), \"l\"(g), \"n\"({size}), \"r\"(pred));"
    )
}

const ADDRESS: &str = "static_cast<uint32_t>(__cvta_generic_to_shared(s))";
const CA: &str = "cp.async.ca.shared.global [%0], [%1], %2;";

fn hints(k: &KernelFn) -> Vec<(CacheHint, Option<u32>, u32)> {
    k.body
        .0
        .iter()
        .filter_map(|s| match s {
            Stmt::CopyAsync {
                cache,
                l2_prefetch,
                elems,
                ..
            } => Some((*cache, *l2_prefetch, *elems)),
            _ => None,
        })
        .collect()
}

#[test]
fn every_spelling_of_the_shared_address_is_read() {
    for address in [
        ADDRESS,
        "__cvta_generic_to_shared(s)",
        "static_cast<uint32_t>((__cvta_generic_to_shared(s)))",
        "(uint32_t)__cvta_generic_to_shared(s)",
        "(uint32_t)(__cvta_generic_to_shared(s))",
    ] {
        let k = lift(&asm(address, CA, "16")).unwrap_or_else(|e| panic!("{address}: {e}"));
        assert_eq!(hints(&k), [(CacheHint::All, None, 4)], "{address}");
    }
}

#[test]
fn a_shared_address_of_a_global_pointer_declines() {
    declines(
        &asm("__cvta_generic_to_shared(g)", CA, "16"),
        "not a pointer into a shared allocation",
    );
}

#[test]
fn the_cg_form_carries_its_cache_hint_and_l2_line_size() {
    let k = lift(&asm(
        ADDRESS,
        "cp.async.cg.shared.global.L2::128B [%0], [%1], %2;",
        "16",
    ))
    .expect("lifts");
    assert_eq!(hints(&k), [(CacheHint::Global, Some(128), 4)]);
}

#[test]
fn an_asm_size_other_than_4_8_or_16_declines() {
    for size in ["4", "8", "16"] {
        lift(&asm(ADDRESS, CA, size)).unwrap_or_else(|e| panic!("{size}: {e}"));
    }
    for size in ["0", "12", "32", "-4"] {
        declines(&asm(ADDRESS, CA, size), "4, 8 or 16");
    }
}

/// The predicate of a `cp.async` is the operand named by `setp`, not the one beside it.
#[test]
fn the_predicate_operand_is_the_one_setp_compares() {
    let body = asm(
        ADDRESS,
        "{ .reg .pred p; setp.ne.b32 p, %3, 0; @p cp.async.ca.shared.global [%0], [%1], %2; }",
        "16",
    );
    let k = lift(&body).expect("lifts");
    let cond = k.body.0.iter().find_map(|s| match s {
        Stmt::If { cond, .. } => Some(format!("{cond:?}")),
        _ => None,
    });
    // `pred` is scalar local 0; reading the next operand would compare a literal
    assert!(cond.is_some_and(|c| c.contains("Local(0)")));
}

#[test]
fn a_wait_for_prior_groups_keeps_its_count() {
    let k = lift("__pipeline_wait_prior(3);").expect("lifts");
    assert!(
        k.body
            .0
            .iter()
            .any(|s| matches!(s, Stmt::AsyncWait { pending: 3 }))
    );
}

#[test]
fn a_pipeline_copy_of_one_byte_or_32_bytes_declines() {
    declines(
        "__shared__ uint8_t c[32]; __pipeline_memcpy_async(c, g, 1);",
        "4, 8 or 16",
    );
    declines("__pipeline_memcpy_async(s, g, 32);", "4, 8 or 16");
}
