// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of the buffer-role scan** (ROADMAP U19): a buffer written only inside an `if`, an `else`, a counted loop or a `while`
//! stays `ReadWrite`; and a write through a
//! non-layout route inside a `while` is refused for a buffer read through a struct layout. Seeded mutants of `roles.rs`
//! survived the decode and layout suites. Each refusal has a control that lifts.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{BufferRole, KernelFn, ParamKind};
use unpopped_convert::{
    FieldLayout, Frontend, KernelLiftError, LiftContext, StructLayout, lift_kernel_in,
};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift_with(src: &str, ctx: &LiftContext) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_in(&C, src, "k", ctx)
}

fn plain() -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

fn role(k: &KernelFn, i: usize) -> BufferRole {
    match &k.params[i].kind {
        ParamKind::Buffer { role, .. } => *role,
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_write_inside_an_if_an_else_or_a_loop_keeps_the_buffer_read_write() {
    let control = lift_with(
        "void k(float* out, float* w, float* r, int n) { out[0] = r[0] + w[0]; }",
        &plain(),
    )
    .expect("lifts");
    assert_eq!(
        role(&control, 1),
        BufferRole::Read,
        "the control: w is only read"
    );
    for (what, body) in [
        ("an if arm", "if (n > 0) { w[0] = 1.0f; }"),
        (
            "an else arm",
            "if (n > 0) { out[1] = 1.0f; } else { w[0] = 1.0f; }",
        ),
        (
            "a counted loop",
            "for (int i = 0; i < n; ++i) { w[i] = 1.0f; }",
        ),
        (
            "a while loop",
            "int i = 0; while (i < n) { w[i] = 1.0f; i += 1; }",
        ),
    ] {
        let k = lift_with(
            &format!("void k(float* out, float* w, float* r, int n) {{ out[0] = r[0]; {body} }}"),
            &plain(),
        )
        .expect(what);
        assert_eq!(role(&k, 1), BufferRole::ReadWrite, "{what}");
        assert_eq!(role(&k, 2), BufferRole::Read, "{what}: the pure read");
    }
}

#[test]
fn a_write_in_a_while_loop_by_another_route_is_refused_under_a_layout() {
    let l = StructLayout::new(4, vec![FieldLayout::new("x", 0, "float", 1)]);
    let ctx = plain().with_struct_layout("M", l);
    let m = "struct M { float x; };\n";
    let ok = format!("{m}void k(M* y, int n) {{ y[0].x = 1.0f; }}");
    lift_with(&ok, &ctx).expect("the control lifts");
    let src = format!(
        "{m}void k(M* y, int n) {{ y[0].x = 1.0f; int c = n; while (c > 0) {{ float* f = (float*)y; f[1] = 2.0f; c -= 1; }} }}"
    );
    match lift_with(&src, &ctx) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(
                construct.contains("read through a struct layout"),
                "{construct}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}
