// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer-to-struct LOCAL initialised from a laid-out pointer parameter** (`const S* row = x + (long long)r * n;`, then
//! `S a = row[i];`): the next step after `kernel_body_struct_pointer_param.rs`, found by lifting the Baracuda `sort_block_kernel` with
//! its struct element type. The local names the same byte buffer at a byte offset of `offset * size`; the caller's layout is the only
//! one used. Values are worked out by hand from the bytes; each refusal has a control that lifts.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{FieldLayout, Frontend, LiftContext, StructLayout, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);
const C32: &str = "struct C32 { float x; float y; };\n";

fn layout() -> StructLayout {
    StructLayout::new(
        8,
        vec![
            FieldLayout::new("x", 0, "float", 1),
            FieldLayout::new("y", 4, "float", 1),
        ],
    )
}

fn f32le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn buf(b: &[u8]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u8(&[b.len() as i64], b))
}

fn out(args: &[KernelArg], i: usize) -> Vec<u8> {
    let KernelArg::Buffer(b) = &args[i] else {
        panic!("a buffer")
    };
    b.bytes.clone()
}

fn run(src: &str, with_layout: bool, args: &mut [KernelArg]) -> Result<(), String> {
    let mut c = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    if with_layout {
        c = c.with_struct_layout("C32", layout());
    }
    let k = lift_kernel_in(&C, src, "k", &c).map_err(|e| e.to_string())?;
    run_launch(&k, args).map_err(|e| format!("{e:?}"))
}

#[test]
fn a_local_pointer_at_an_offset_reads_and_stores_in_place() {
    // y = [(1,2), (3,4), (5,6)]; p = y + 1; p[0].x *= 10 and the whole p[1] is written back scaled in y
    let src = format!(
        "{C32}void k(C32* y, float s) {{ C32* p = y + 1; C32 v = p[0]; v.x *= s; p[0] = v; C32 w = p[1]; w.y *= s; p[1] = w; }}"
    );
    let mut args = [
        buf(&f32le(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        KernelArg::Float(10.0),
    ];
    run(&src, true, &mut args).expect("runs");
    assert_eq!(out(&args, 0), f32le(&[1.0, 2.0, 30.0, 4.0, 5.0, 60.0]));
}

#[test]
fn a_const_row_pointer_with_a_computed_offset_copies_a_row() {
    // two rows of two: row r starts at r * n; copy row 1 of x into out
    let src = format!(
        "{C32}void k(const C32* x, C32* o, long long n, long long r) {{ const C32* row = x + r * n; for (long long i = 0; i < n; ++i) {{ C32 a = row[i]; o[i] = a; }} }}"
    );
    let mut args = [
        buf(&f32le(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])),
        buf(&[0xEE; 16]),
        KernelArg::Int(2),
        KernelArg::Int(1),
    ];
    run(&src, true, &mut args).expect("runs");
    assert_eq!(out(&args, 1), f32le(&[5.0, 6.0, 7.0, 8.0]));
}

#[test]
fn a_local_pointer_declared_before_a_loop_or_inside_its_body_lifts() {
    // declared once before the loop and not re-pointed: lifts
    let src = format!(
        "{C32}void k(C32* y, long long n, float s) {{ C32* p = y + 1; for (long long i = 0; i < n; ++i) {{ C32 v = p[i]; v.x *= s; p[i] = v; }} }}"
    );
    let mut args = [
        buf(&f32le(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        KernelArg::Int(2),
        KernelArg::Float(2.0),
    ];
    run(&src, true, &mut args).expect("runs");
    assert_eq!(out(&args, 0), f32le(&[1.0, 2.0, 6.0, 4.0, 10.0, 6.0]));
    // declared inside the loop body: fixed at its declaration each iteration, so it lifts in each loop form
    for body in [
        "for (long long i = 0; i < n; ++i) { C32* p = y + i; C32 v = *p; v.x *= s; *p = v; }",
        "long long i = 0; while (i < n) { C32* p = y + i; C32 v = *p; v.x *= s; *p = v; ++i; }",
        "long long i = 0; do { C32* p = y + i; C32 v = *p; v.x *= s; *p = v; ++i; } while (i < n);",
    ] {
        let src = format!("{C32}void k(C32* y, long long n, float s) {{ {body} }}");
        let mut args = [
            buf(&f32le(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            KernelArg::Int(3),
            KernelArg::Float(2.0),
        ];
        run(&src, true, &mut args).expect("runs");
        assert_eq!(
            out(&args, 0),
            f32le(&[2.0, 2.0, 6.0, 4.0, 10.0, 6.0]),
            "{body}"
        );
    }
}

#[test]
fn without_a_stated_layout_the_local_is_declined_and_the_control_lifts() {
    let body = "void k(C32* y, float s) { C32* p = y + 1; C32 v = p[0]; v.x *= s; p[0] = v; }";
    let src = format!("{C32}{body}");
    let mut args = [buf(&f32le(&[1.0, 2.0, 3.0, 4.0])), KernelArg::Float(2.0)];
    let e = run(&src, false, &mut args).expect_err("no layout");
    assert!(e.contains("stated no layout"), "{e}");
    assert!(run(&src, true, &mut args).is_ok(), "the control lifts");
}

fn declined(body: &str) -> String {
    let src = format!("{C32}{body}");
    let mut args = [
        buf(&f32le(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        buf(&[0; 24]),
        KernelArg::Float(2.0),
    ];
    run(&src, true, &mut args).expect_err("declined")
}

#[test]
fn a_re_pointed_local_a_valueless_local_and_other_starts_are_declined_by_name() {
    let e =
        declined("void k(C32* y, C32* o, float s) { C32* p = y; p += 1; C32 v = p[0]; o[0] = v; }");
    assert!(e.contains("re-pointed after its declaration"), "{e}");
    let e =
        declined("void k(C32* y, C32* o, float s) { C32* p = y; p = o; C32 v = p[0]; o[1] = v; }");
    assert!(e.contains("re-pointed after its declaration"), "{e}");
    let e = declined("void k(C32* y, C32* o, float s) { C32* p; p = y; C32 v = p[0]; o[0] = v; }");
    assert!(e.contains("declared without a value"), "{e}");
    let e =
        declined("void k(C32* y, C32* o, float s) { C32 a; C32* p = &a; C32 v = p[0]; o[0] = v; }");
    assert!(e.contains("the address of something"), "{e}");
    let e = declined("void k(C32** y, C32* o, float s) { C32* p = y[0]; o[0] = p[0]; }");
    assert!(e.contains("struct") || e.contains("pointer"), "{e}");
}

#[test]
fn a_pointer_local_passed_to_a_callee_is_declined() {
    let e = declined(
        "float first(C32* q) { return q[0].x; }\nvoid k(C32* y, C32* o, float s) { C32* p = y + 1; o[0].x = first(p); }",
    );
    assert!(e.contains("parameter of struct type is not lifted"), "{e}");
}

#[test]
fn the_control_with_a_fixed_local_lifts() {
    let src = format!(
        "{C32}void k(C32* y, C32* o, float s) {{ C32* p = y + 1; C32 v = p[0]; o[0] = v; }}"
    );
    let mut args = [
        buf(&f32le(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        buf(&[0; 24]),
        KernelArg::Float(2.0),
    ];
    run(&src, true, &mut args).expect("runs");
    assert_eq!(out(&args, 1)[..8], f32le(&[3.0, 4.0])[..]);
}

#[test]
fn a_store_through_a_local_over_a_const_parameter_is_refused() {
    let src = format!(
        "{C32}void k(const C32* y, float s) {{ C32* p = y + 1; C32 v = p[0]; v.x *= s; p[0] = v; }}"
    );
    let mut args = [buf(&f32le(&[1.0, 2.0, 3.0, 4.0])), KernelArg::Float(2.0)];
    let e = run(&src, true, &mut args).expect_err("const");
    assert!(e.contains("WriteToReadOnly"), "{e}");
}

#[test]
fn another_route_into_a_buffer_read_through_a_local_is_refused_by_the_write_guard() {
    // the local's reads and stores are layout stores; a store that does not go through the layout (a byte write) is not
    let src = format!(
        "{C32}void k(C32* y, float s) {{ C32* p = y + 1; C32 v = p[0]; p[0] = v; ((unsigned char*)y)[0] = 7; }}"
    );
    let mut args = [buf(&f32le(&[1.0, 2.0, 3.0, 4.0])), KernelArg::Float(2.0)];
    let e = run(&src, true, &mut args).expect_err("guard");
    assert!(e.contains("struct stores are not lifted"), "{e}");
}
