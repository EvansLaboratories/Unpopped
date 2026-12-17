// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer-to-struct parameter: widths, mismatches and the write guard** (ROADMAP U38d; the companion of
//! `kernel_body_struct_pointer_param.rs`, whose fields are all one byte or a 4-byte float). Array fields of 2-byte and 4-byte
//! elements move at their own element offsets; a layout that disagrees with the member it names declines by name, on the read and
//! the store side alike; and a write to the buffer by any other route is refused wherever it sits (a branch, an else, a loop).
//! Every expected byte is worked out by hand, and each refusal has a control that lifts.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{
    FieldLayout, Frontend, KernelLiftError, LiftContext, StructLayout, lift_kernel_in,
};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn ctx(name: &str, layout: StructLayout) -> LiftContext {
    LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_struct_layout(name, layout)
}

fn buf(b: &[u8]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u8(&[b.len() as i64], b))
}

fn out_bytes(args: &[KernelArg], i: usize) -> Vec<u8> {
    let KernelArg::Buffer(b) = &args[i] else {
        panic!("a buffer")
    };
    b.bytes.clone()
}

/// Whether `src` lifts under `c`, and the decline's construct text when it does not.
fn lifts_in(src: &str, c: &LiftContext) -> Result<(), String> {
    match lift_kernel_in(&C, src, "k", c) {
        Ok(_) => Ok(()),
        Err(KernelLiftError::NotYetLifted { construct, .. }) => Err(construct),
        Err(other) => panic!("{other:?}"),
    }
}

fn lifts(src: &str, name: &str, layout: StructLayout) -> Result<(), String> {
    lifts_in(src, &ctx(name, layout))
}

fn declines(src: &str, name: &str, layout: StructLayout, needle: &str) {
    let why = lifts(src, name, layout).expect_err(src);
    assert!(why.contains(needle), "`{why}` lacks `{needle}` ({src})");
}

// --- array fields of 2-byte and 4-byte elements ---------------------------------------------------------------------------

/// `unsigned short h[3]` at 0 (bytes 0..6), padding 6..8, `unsigned int w[2]` at 8 (bytes 8..16), size 24.
fn wide_arrays() -> StructLayout {
    StructLayout::new(
        24,
        vec![
            FieldLayout::new("h", 0, "unsigned short", 3),
            FieldLayout::new("w", 8, "unsigned int", 2),
        ],
    )
}

const WIDE: &str = "struct Wide { unsigned short h[3]; unsigned int w[2]; };\n";

#[test]
fn array_fields_of_two_and_four_byte_elements_copy_at_their_own_offsets() {
    let src = format!("{WIDE}void k(Wide* dest, const Wide* source) {{ dest[1] = source[0]; }}");
    let mut s = vec![0u8; 48];
    for (i, h) in [0x0102u16, 0x0304, 0x0506].iter().enumerate() {
        s[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
    }
    s[6..8].copy_from_slice(&[0xEE, 0xEE]);
    for (i, w) in [0x1122_3344u32, 0x5566_7788].iter().enumerate() {
        s[8 + 4 * i..12 + 4 * i].copy_from_slice(&w.to_le_bytes());
    }
    s[16..24].copy_from_slice(&[0xEE; 8]);
    let mut args = [buf(&[0x55; 48]), buf(&s)];
    run_launch(
        &lift_kernel_in(&C, &src, "k", &ctx("Wide", wide_arrays())).expect("lifts"),
        &mut args,
    )
    .expect("runs");
    let got = out_bytes(&args, 0);
    assert_eq!(&got[..24], &[0x55; 24], "element 0 untouched");
    assert_eq!(
        &got[24..30],
        &s[0..6],
        "the three 2-byte elements, each whole"
    );
    assert_eq!(&got[30..32], &[0x55; 2], "padding is not moved");
    assert_eq!(
        &got[32..40],
        &s[8..16],
        "the two 4-byte elements, each whole"
    );
    assert_eq!(&got[40..48], &[0x55; 8], "the tail padding is not moved");
}

// --- a layout that disagrees with the member it names -----------------------------------------------------------------------

#[test]
fn a_layout_type_that_is_not_the_members_declines_on_the_read_and_the_store() {
    let m = "struct M { float x; };\n";
    let want = "moved with the whole struct";
    let int_layout = StructLayout::new(4, vec![FieldLayout::new("x", 0, "int", 1)]);
    let float_layout = StructLayout::new(4, vec![FieldLayout::new("x", 0, "float", 1)]);
    let read = format!("{m}void k(M* y, float s) {{ M v = y[0]; }}");
    let store = format!("{m}void k(M* y, float s) {{ M v; v.x = s; y[0] = v; }}");
    for (what, src) in [("read", &read), ("store", &store)] {
        declines(src, "M", int_layout.clone(), want);
        assert_eq!(
            lifts(src, "M", float_layout.clone()),
            Ok(()),
            "{what}: the control with the member's own type"
        );
    }
}

#[test]
fn an_array_layout_of_another_count_or_element_type_declines_on_the_read_and_the_store() {
    let a = "struct A { unsigned short a[2]; };\n";
    let ok = StructLayout::new(4, vec![FieldLayout::new("a", 0, "unsigned short", 2)]);
    let count = StructLayout::new(6, vec![FieldLayout::new("a", 0, "unsigned short", 3)]);
    let elem = StructLayout::new(4, vec![FieldLayout::new("a", 0, "unsigned char", 2)]);
    let read = format!("{a}void k(A* y) {{ A v = y[0]; }}");
    let store = format!("{a}void k(A* y) {{ A v; v.a[0] = 1; v.a[1] = 2; y[0] = v; }}");
    for (what, src) in [("read", &read), ("store", &store)] {
        assert_eq!(lifts(src, "A", ok.clone()), Ok(()), "{what}: the control");
        declines(src, "A", count.clone(), "moved with the whole struct");
        declines(src, "A", elem.clone(), "layout type is not its member type");
    }
}

#[test]
fn a_struct_read_from_a_pointer_to_another_struct_declines_by_name() {
    let two = "struct P { float x; };\nstruct Q { float x; };\n";
    let l = StructLayout::new(4, vec![FieldLayout::new("x", 0, "float", 1)]);
    let c = ctx("P", l.clone()).with_struct_layout("Q", l);
    assert_eq!(
        lifts_in(&format!("{two}void k(Q* b) {{ Q v = b[0]; }}"), &c),
        Ok(()),
        "the control: a Q from a Q pointer"
    );
    let why = lifts_in(&format!("{two}void k(Q* b) {{ P v = b[0]; }}"), &c).expect_err("declines");
    assert!(why.contains("pointer to another struct"), "{why}");
}

// --- the write guard wherever the other write sits, and whatever kind it is ---------------------------------------------------------------------------

#[test]
fn another_write_to_the_buffer_is_refused_inside_a_branch_an_else_and_a_loop() {
    let l = StructLayout::new(4, vec![FieldLayout::new("x", 0, "float", 1)]);
    let m = "struct M { float x; };\n";
    let layout_only = format!(
        "{m}void k(M* y, int n) {{ if (n > 0) {{ y[0].x = 1.0f; }} else {{ y[1].x = 2.0f; }} }}"
    );
    assert_eq!(lifts(&layout_only, "M", l.clone()), Ok(()), "the control");
    for body in [
        "y[0].x = 1.0f; if (n > 0) { float* f = (float*)y; f[1] = 2.0f; }",
        "y[0].x = 1.0f; if (n > 0) { y[0].x = 3.0f; } else { float* f = (float*)y; f[1] = 2.0f; }",
        "y[0].x = 1.0f; for (int i = 0; i < n; ++i) { float* f = (float*)y; f[i] = 2.0f; }",
        "y[0].x = 1.0f; atomicAdd((int*)y, 1);",
        "y[0].x = 1.0f; atomicExch((unsigned int*)y, 5u);",
    ] {
        let src = format!("{m}void k(M* y, int n) {{ {body} }}");
        let why = lifts(&src, "M", l.clone()).expect_err(body);
        assert!(
            why.contains("read through a struct layout"),
            "{body}: {why}"
        );
    }
}

// --- a vector field is never moved with the whole struct, and a half field makes the kernel float arithmetic ---------------------

#[test]
fn a_two_lane_vector_field_declines_on_a_whole_struct_move_and_on_a_member_store() {
    let v = "struct V { float2 v; };\n";
    let l = StructLayout::new(8, vec![FieldLayout::new("v", 0, "float2", 1)]);
    declines(
        &format!("{v}void k(V* y) {{ V t = y[0]; }}"),
        "V",
        l.clone(),
        "vector field",
    );
    declines(
        &format!("{v}void k(V* y, float2 a) {{ y[0].v = a; }}"),
        "V",
        l.clone(),
        "store to a vector field",
    );
}

#[test]
fn a_half_field_alone_makes_the_kernels_literals_float() {
    let src = "struct H { __half h; };\nvoid k(H* p) { p[0].h = __float2half(1.5f); }";
    let l = StructLayout::new(2, vec![FieldLayout::new("h", 0, "half", 1)]);
    let mut args = [buf(&[0, 0, 0, 0])];
    run_launch(
        &lift_kernel_in(&C, src, "k", &ctx("H", l)).expect("lifts"),
        &mut args,
    )
    .expect("runs");
    assert_eq!(
        out_bytes(&args, 0),
        vec![0x00, 0x3E, 0, 0],
        "1.5 as an IEEE half"
    );
}
