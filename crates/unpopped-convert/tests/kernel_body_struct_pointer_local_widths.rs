// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer-to-struct local: 2-byte and 1-byte members, odd element sizes, and the shapes it declines** (the companion of
//! `kernel_body_struct_pointer_local.rs`, whose members are all 4-byte floats). The local names the parameter's byte buffer at
//! `k * size` bytes; a size that is not a power of two, a member of 2 bytes and a member of 1 byte each show a wrong stride or a
//! wrong width. Every expected byte is worked out by hand, and each refusal has a control that lifts.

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

/// Three 2-byte members, 6 bytes: not a power of two.
const T3: &str = "struct T3 { unsigned short a; unsigned short b; unsigned short c; };\n";
/// A 2-byte member then two 1-byte members, 4 bytes.
const MIX: &str = "struct Mix { unsigned short h; unsigned char b; unsigned char c; };\n";
/// One byte.
const ONE: &str = "struct One { unsigned char v; };\n";

fn t3() -> StructLayout {
    StructLayout::new(
        6,
        vec![
            FieldLayout::new("a", 0, "unsigned short", 1),
            FieldLayout::new("b", 2, "unsigned short", 1),
            FieldLayout::new("c", 4, "unsigned short", 1),
        ],
    )
}

fn mix() -> StructLayout {
    StructLayout::new(
        4,
        vec![
            FieldLayout::new("h", 0, "unsigned short", 1),
            FieldLayout::new("b", 2, "unsigned char", 1),
            FieldLayout::new("c", 3, "unsigned char", 1),
        ],
    )
}

fn one() -> StructLayout {
    StructLayout::new(1, vec![FieldLayout::new("v", 0, "unsigned char", 1)])
}

fn u16le(v: &[u16]) -> Vec<u8> {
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

fn run(src: &str, name: &str, layout: StructLayout, args: &mut [KernelArg]) -> Result<(), String> {
    let c =
        LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_struct_layout(name, layout);
    let k = lift_kernel_in(&C, src, "k", &c).map_err(|e| e.to_string())?;
    run_launch(&k, args).map_err(|e| format!("{e:?}"))
}

#[test]
fn a_local_at_an_offset_of_a_six_byte_element_starts_at_six_times_the_offset() {
    // y = 4 elements (a,b,c) = (1,2,3) (4,5,6) (7,8,9) (10,11,12); p = y + 2 starts at byte 12: copy p[0] to o[0], p[1] to o[1]
    let src = format!(
        "{T3}void k(const T3* y, T3* o) {{ const T3* p = y + 2; o[0] = p[0]; o[1] = p[1]; }}"
    );
    let y: Vec<u16> = (1..=12).collect();
    let mut args = [buf(&u16le(&y)), buf(&[0xEE; 12])];
    run(&src, "T3", t3(), &mut args).expect("runs");
    assert_eq!(out(&args, 1), u16le(&[7, 8, 9, 10, 11, 12]));
}

#[test]
fn a_member_of_two_bytes_is_read_modified_and_written_back_through_the_local() {
    // y = [(0x0102, 5, 6)], p = y + 1 is the second element: h += s, the neighbours stay
    let src = format!(
        "{MIX}void k(Mix* y, unsigned short s) {{ Mix* p = y + 1; Mix v = p[0]; v.h += s; p[0] = v; }}"
    );
    let y = [0x01, 0x00, 0x07, 0x08, 0xFF, 0x00, 0x09, 0x0A];
    let mut args = [buf(&y), KernelArg::Int(0x0101)];
    run(&src, "Mix", mix(), &mut args).expect("runs");
    // element 1 is bytes 4..8: h = 0x00FF + 0x0101 = 0x0200, b and c are kept
    assert_eq!(
        out(&args, 0),
        [0x01, 0x00, 0x07, 0x08, 0x00, 0x02, 0x09, 0x0A]
    );
}

#[test]
fn a_one_byte_member_moves_at_a_one_byte_stride_and_wraps_at_a_byte() {
    // p = y + 3 starts at byte 3: v += 200 wraps at 8 bits (100 + 200 = 300 = 0x12C -> 0x2C)
    let src = format!(
        "{ONE}void k(One* y, int s) {{ One* p = y + 3; One v = p[0]; v.v += s; p[0] = v; }}"
    );
    let mut args = [buf(&[1, 2, 3, 100, 5]), KernelArg::Int(200)];
    run(&src, "One", one(), &mut args).expect("runs");
    assert_eq!(out(&args, 0), [1, 2, 3, 0x2C, 5]);
}

#[test]
fn a_computed_row_offset_over_two_byte_members_copies_the_row() {
    // rows of n = 2 elements of 6 bytes; row r = 1 is elements 2 and 3
    let src = format!(
        "{T3}void k(const T3* x, T3* o, long long n, long long r) {{ const T3* row = x + r * n; for (long long i = 0; i < n; ++i) {{ T3 a = row[i]; o[i] = a; }} }}"
    );
    let x: Vec<u16> = (1..=12).collect();
    let mut args = [
        buf(&u16le(&x)),
        buf(&[0xEE; 12]),
        KernelArg::Int(2),
        KernelArg::Int(1),
    ];
    run(&src, "T3", t3(), &mut args).expect("runs");
    assert_eq!(out(&args, 1), u16le(&[7, 8, 9, 10, 11, 12]));
}

#[test]
fn a_dereference_copies_the_whole_element_and_an_arrow_member_read_through_the_local() {
    let src = format!(
        "{MIX}void k(const Mix* y, Mix* o) {{ const Mix* p = y + 1; Mix v = *p; o[0] = v; o[1] = *p; }}"
    );
    let y = [0, 0, 0, 0, 0x34, 0x12, 0x56, 0x78];
    let mut args = [buf(&y), buf(&[0xEE; 8])];
    run(&src, "Mix", mix(), &mut args).expect("runs");
    assert_eq!(
        out(&args, 1),
        [0x34, 0x12, 0x56, 0x78, 0x34, 0x12, 0x56, 0x78]
    );
    // an arrow read of one member lifts as well, and keeps the other members of the element it is stored into
    let src = format!(
        "{MIX}void k(const Mix* y, Mix* o) {{ const Mix* p = y + 1; Mix v = o[0]; v.h = p->h; o[0] = v; }}"
    );
    let mut args = [buf(&y), buf(&[0xEE; 4])];
    run(&src, "Mix", mix(), &mut args).expect("runs");
    assert_eq!(out(&args, 1), [0x34, 0x12, 0xEE, 0xEE]);
}

#[test]
fn two_locals_into_one_buffer_each_keep_their_own_offset() {
    let src = format!(
        "{T3}void k(T3* y, T3* o) {{ T3* p = y + 1; T3* q = y + 3; o[0] = p[0]; o[1] = q[0]; }}"
    );
    let y: Vec<u16> = (1..=12).collect();
    let mut args = [buf(&u16le(&y)), buf(&[0xEE; 12])];
    run(&src, "T3", t3(), &mut args).expect("runs");
    assert_eq!(out(&args, 1), u16le(&[4, 5, 6, 10, 11, 12]));
}

fn declined(prelude: &str, name: &str, layout: StructLayout, body: &str) -> String {
    let src = format!("{prelude}{body}");
    let mut args = [buf(&[0; 24]), buf(&[0; 24]), KernelArg::Int(1)];
    run(&src, name, layout, &mut args).expect_err("declined")
}

#[test]
fn a_moving_valueless_or_foreign_local_is_declined_by_name_over_two_byte_members() {
    let t = |b: &str| declined(T3, "T3", t3(), b);
    let e = t("void k(T3* y, T3* o, int s) { T3* p = y; p += 1; o[0] = p[0]; }");
    assert!(e.contains("re-pointed after its declaration"), "{e}");
    let e = t("void k(T3* y, T3* o, int s) { T3* p = y; p = o; o[1] = p[0]; }");
    assert!(e.contains("re-pointed after its declaration"), "{e}");
    let e = t("void k(T3* y, T3* o, int s) { T3* p; p = y; o[0] = p[0]; }");
    assert!(e.contains("declared without a value"), "{e}");
    let e = t("void k(T3* y, T3* o, int s) { T3 a; T3* p = &a; o[0] = p[0]; }");
    assert!(e.contains("the address of something"), "{e}");
    let e = t(
        "void k(T3* y, T3* o, int s) { for (int i = 0; i < s; ++i) { T3* p = y + i; o[0] = p[0]; } }",
    );
    assert!(e.contains("declared inside a loop body"), "{e}");
    // the control lifts
    let src = format!("{T3}void k(T3* y, T3* o, int s) {{ T3* p = y + 1; o[0] = p[0]; }}");
    let mut args = [buf(&[0; 24]), buf(&[0; 24]), KernelArg::Int(1)];
    run(&src, "T3", t3(), &mut args).expect("the control lifts");
}

fn run_two(body: &str, args: &mut [KernelArg]) -> Result<(), String> {
    let src = format!("{T3}struct Other {{ unsigned char q; }};\n{body}");
    let c = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_struct_layout("T3", t3())
        .with_struct_layout("Other", one());
    let k = lift_kernel_in(&C, &src, "k", &c).map_err(|e| e.to_string())?;
    run_launch(&k, args).map_err(|e| format!("{e:?}"))
}

#[test]
fn a_subtracted_offset_moves_the_local_back_by_whole_elements() {
    // (y + 3) - 1 is element 2 = (7, 8, 9)
    let body = "void k(T3* y, T3* o) { T3* p = (y + 3) - 1; o[0] = p[0]; }";
    let y: Vec<u16> = (1..=12).collect();
    let mut args = [buf(&u16le(&y)), buf(&[0xEE; 6])];
    run_two(body, &mut args).expect("runs");
    assert_eq!(out(&args, 1), u16le(&[7, 8, 9]));
}

#[test]
fn a_pointer_to_a_pointer_and_a_pointer_of_another_laid_out_struct_are_declined_by_name() {
    let mut args = [buf(&[0; 12]), buf(&[0; 12]), buf(&[0; 4])];
    let e = run_two(
        "void k(T3* y, T3* o, Other* z) { T3** p = &y; o[0] = p[0][0]; }",
        &mut args,
    )
    .expect_err("pointer to pointer");
    assert!(
        e.contains("a pointer to a pointer to the struct `T3`"),
        "{e}"
    );
    let e = run_two(
        "void k(T3* y, T3* o, Other* z) { T3* p = z; o[0] = y[0]; }",
        &mut args,
    )
    .expect_err("another struct");
    assert!(
        e.contains("not a laid-out parameter plus an element offset"),
        "{e}"
    );
}

#[test]
fn a_cast_pointer_over_another_layouts_bytes_reads_them_as_the_local_s_struct() {
    // z is 12 bytes seen as `Other` (1 byte each); `(T3*)z` names the same bytes as T3 elements
    let body = "void k(T3* y, T3* o, Other* z) { T3* p = (T3*)z; o[0] = p[1]; }";
    let z: Vec<u8> = (1..=12).collect();
    let mut args = [buf(&[0; 12]), buf(&[0xEE; 6]), buf(&z)];
    run_two(body, &mut args).expect("runs");
    assert_eq!(out(&args, 1), [7, 8, 9, 10, 11, 12]);
}

#[test]
fn a_local_declared_in_a_lambda_called_from_a_loop_is_fixed_in_the_lambda() {
    let body = "void k(T3* y, T3* o, int n) { for (int i = 0; i < n; ++i) { auto f = [&]() { T3* p = y + 1; o[0] = p[0]; }; f(); } }";
    let y: Vec<u16> = (1..=12).collect();
    let mut args = [buf(&u16le(&y)), buf(&[0xEE; 6]), KernelArg::Int(2)];
    run_two(body, &mut args).expect("runs");
    assert_eq!(out(&args, 1), u16le(&[4, 5, 6]));
}
