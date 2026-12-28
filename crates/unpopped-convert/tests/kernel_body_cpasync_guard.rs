// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `cp.async` template is one copy, plain or predicated by `setp.ne.b32 p, %k, 0; @p`; anything else in it declines.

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
fn only_the_setp_ne_predicate_is_a_predicated_copy() {
    let guarded = |setp: &str, guard: &str| {
        asm(
            ADDRESS,
            &format!(
                "{{ .reg .pred p; {setp} p, %3, 0; {guard} cp.async.ca.shared.global [%0], [%1], %2; }}"
            ),
            "16",
        )
    };
    let k = lift(&guarded("setp.ne.b32", "@p")).expect("control: the predicated form");
    assert!(k.body.0.iter().any(|s| matches!(s, Stmt::If { .. })));
    assert_eq!(hints(&k), []);
    declines(&guarded("setp.eq.b32", "@p"), "only one copy");
    declines(&guarded("setp.ne.b32", "@!p"), "asm template");
    declines(
        &asm(
            ADDRESS,
            "{ setp.ne.b32 p, %3, 0; cp.async.ca.shared.global [%0], [%1], %2; }",
            "16",
        ),
        "asm template",
    );
}

#[test]
fn a_template_holding_a_second_instruction_declines() {
    for extra in [
        "cp.async.commit_group;",
        "cp.async.ca.shared.global [%0], [%1], %2;",
    ] {
        declines(
            &asm(ADDRESS, &format!("{CA} {extra}"), "16"),
            "only one copy",
        );
    }
}
