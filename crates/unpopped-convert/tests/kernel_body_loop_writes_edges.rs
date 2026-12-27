// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/loop_writes.rs`** (`unpopped_convert`): a counted loop's bound or step is refused when the lowered
//! body writes a local the condition or the update names, however the write is hidden from the source scan.

use unpopped::exec::LaunchShape;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const PRE: &str = "void bump(int& r) { r = 2; }\nvoid void ld(int& r, const float* p) { r = static_cast<int>(p[0]); }\nstruct W { int n; void set() { n = 2; } };\n";

fn lift(body: &str) -> Result<unpopped::kernel::KernelFn, String> {
    let src = format!("{PRE}void k(float* out, const float* in) {{ {body} }}");
    lift_kernel_in(
        &C,
        &src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .map_err(|e| e.to_string())
}

const WHY: &str = "names a variable the function assigns";

fn refused(body: &str) {
    match lift(body) {
        Err(e) => assert!(e.contains(WHY), "{body}: {e}"),
        Ok(_) => panic!("{body} lifted"),
    }
}

fn lifts(body: &str) {
    lift(body).unwrap_or_else(|e| panic!("{body}: {e}"));
}

/// A write the source scan cannot see (a called function, a lambda, a method) is found in the lowered body, at any depth.
#[test]
fn a_hidden_write_to_the_bound_is_found_at_any_depth() {
    for body in [
        "int n = 3; for (int i = 0; i < n; ++i) { bump(n); out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { out[i] = in[i]; bump(n); }",
        "int n = 3; auto f = [&]() { n = 2; }; for (int i = 0; i < n; ++i) { f(); out[i] = in[i]; }",
        "W w; w.n = 3; for (int i = 0; i < w.n; ++i) { w.set(); out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { if (i > 0) { bump(n); } out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { if (i < 0) { out[i] = 0.0f; } else { bump(n); } out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { for (int j = 0; j < 1; ++j) { bump(n); } out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { int m = 0; while (m < 1) { bump(n); m++; } out[i] = in[i]; }",
        "int n = 3; int m = 3; for (int i = 0; i < n + m; ++i) { bump(m); out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < 4; i += n) { bump(n); out[i] = in[i]; }",
        "int n = 3; for (int i = 0; i < n; ++i) { ld(n, in); out[i] = in[i]; }",
    ] {
        refused(body);
    }
}

/// The same loops lift when the call writes something the bound does not name.
#[test]
fn a_call_that_leaves_the_bound_alone_lifts() {
    for body in [
        "int n = 3; int m = 0; for (int i = 0; i < n; ++i) { bump(m); out[i] = in[i]; }",
        "int n = 3; int m = 0; for (int i = 0; i < n; ++i) { if (i > 0) { bump(m); } out[i] = in[i]; }",
        "int n = 3; int m = 0; for (int i = 0; i < 4; i += n) { bump(m); out[i] = in[i]; }",
        "int n = 3; int m = 0; for (int i = 0; i < n + 1; ++i) { for (int j = 0; j < 1; ++j) { bump(m); } out[i] = in[i]; }",
    ] {
        lifts(body);
    }
}
