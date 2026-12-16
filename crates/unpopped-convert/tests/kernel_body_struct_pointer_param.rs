// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A pointer-to-struct kernel parameter, with the layout the caller stated** (ROADMAP U38d; `unpopped_convert::LiftContext::
//! with_struct_layout`). `S* p` is a byte buffer; `p[i]` is the bytes `[i*size, (i+1)*size)`. Whole structs are read and stored field
//! by field at the layout's offsets; a field or an array element is a typed byte place. The walker derives no layout.
//!
//! Every value is worked out by hand from the bytes, and each refusal has a control that lifts.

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

fn f32le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes(b: &TypedBuffer) -> Vec<u8> {
    b.bytes.clone()
}

fn run(src: &str, c: &LiftContext, args: &mut [KernelArg]) -> Result<(), String> {
    let k = lift_kernel_in(&C, src, "k", c).map_err(|e| e.to_string())?;
    run_launch(&k, args).map_err(|e| format!("{e:?}"))
}

fn buf(b: &[u8]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_u8(&[b.len() as i64], b))
}

fn out_bytes(args: &[KernelArg], i: usize) -> Vec<u8> {
    let KernelArg::Buffer(b) = &args[i] else {
        panic!("a buffer")
    };
    bytes(b)
}

// --- complex scale in place: whole read, field read-modify-write, whole store -------------------------------------------

const C32: &str = "struct C32 { float x; float y; };\n";

fn c32() -> StructLayout {
    StructLayout::new(
        8,
        vec![
            FieldLayout::new("x", 0, "float", 1),
            FieldLayout::new("y", 4, "float", 1),
        ],
    )
}

#[test]
fn a_whole_struct_is_read_scaled_and_stored_back() {
    let src = format!(
        "{C32}void k(C32* y, long long numel, float scale) {{ for (long long i = 0; i < numel; ++i) {{ \
         C32 v = y[i]; v.x *= scale; v.y *= scale; y[i] = v; }} }}"
    );
    let mut args = [
        buf(&f32le(&[1.0, 2.0, -3.0, 0.5, 8.0, 4.0])),
        KernelArg::Int(3),
        KernelArg::Float(0.5),
    ];
    run(&src, &ctx("C32", c32()), &mut args).expect("runs");
    assert_eq!(
        out_bytes(&args, 0),
        f32le(&[0.5, 1.0, -1.5, 0.25, 4.0, 2.0]),
        "each field scaled, nothing else moved"
    );
}

#[test]
fn a_field_is_stored_and_read_modified_in_place() {
    let src = format!("{C32}void k(C32* y) {{ y[1].x = 7.0f; y[0].y += 1.5f; y[2].x *= 2.0f; }}");
    let mut args = [buf(&f32le(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))];
    run(&src, &ctx("C32", c32()), &mut args).expect("runs");
    assert_eq!(out_bytes(&args, 0), f32le(&[1.0, 3.5, 7.0, 4.0, 10.0, 6.0]));
}

// --- blob copies: 2-byte, array and 8-byte fields ---------------------------------------------------------------------

#[test]
fn a_two_byte_struct_is_copied_element_to_element() {
    let src = "struct Blob2 { unsigned short bytes; };\n\
         void k(Blob2* dest, const Blob2* source, long long n) { for (long long i = 0; i < n; ++i) dest[n - 1 - i] = source[i]; }";
    let layout = StructLayout::new(2, vec![FieldLayout::new("bytes", 0, "unsigned short", 1)]);
    let mut args = [
        buf(&[0xAA; 6]),
        buf(&[1, 0x80, 2, 0x81, 3, 0x82]),
        KernelArg::Int(3),
    ];
    run(src, &ctx("Blob2", layout), &mut args).expect("runs");
    assert_eq!(
        out_bytes(&args, 0),
        vec![3, 0x82, 2, 0x81, 1, 0x80],
        "reversed, each 2-byte element whole"
    );
}

#[test]
fn a_struct_with_an_array_field_and_a_wide_field_copies_every_byte_of_its_fields() {
    let src = "struct Blob { unsigned char tag[3]; unsigned long long lo; };\n\
         void k(Blob* dest, const Blob* source) { dest[1] = source[0]; }";
    // size 16: tag at 0 (3 bytes), 5 bytes of padding, lo at 8
    let layout = StructLayout::new(
        16,
        vec![
            FieldLayout::new("tag", 0, "unsigned char", 3),
            FieldLayout::new("lo", 8, "unsigned long long", 1),
        ],
    );
    let mut src_bytes = vec![0u8; 32];
    src_bytes[..3].copy_from_slice(&[9, 8, 7]);
    src_bytes[3..8].copy_from_slice(&[0xEE; 5]);
    src_bytes[8..16].copy_from_slice(&0x0102_0304_0506_0708u64.to_le_bytes());
    let mut args = [buf(&[0x55; 32]), buf(&src_bytes)];
    run(src, &ctx("Blob", layout), &mut args).expect("runs");
    let got = out_bytes(&args, 0);
    assert_eq!(&got[..16], &[0x55; 16], "element 0 untouched");
    assert_eq!(&got[16..19], &[9, 8, 7], "the array field");
    assert_eq!(&got[19..24], &[0x55; 5], "padding is not moved");
    assert_eq!(
        &got[24..32],
        &0x0102_0304_0506_0708u64.to_le_bytes(),
        "the wide field"
    );
}

// --- a sub-byte value in a byte field ---------------------------------------------------------------------------------

#[test]
fn a_nibble_written_into_a_byte_field_keeps_its_neighbour() {
    let src = "struct Packed { unsigned char b; };\n\
         void k(Packed* p) { p[1].b = (p[1].b & 0xF0) | 0x3; p[0].b = (p[0].b & 0x0F) | 0x50; }";
    let layout = StructLayout::new(1, vec![FieldLayout::new("b", 0, "unsigned char", 1)]);
    let mut args = [buf(&[0x2A, 0xC9])];
    run(src, &ctx("Packed", layout), &mut args).expect("runs");
    assert_eq!(out_bytes(&args, 0), vec![0x5A, 0xC3]);
}

// --- the write guard ---------------------------------------------------------------------------------------------------

fn lifts(src: &str, name: &str, layout: StructLayout) -> Result<(), String> {
    match lift_kernel_in(&C, src, "k", &ctx(name, layout)) {
        Ok(_) => Ok(()),
        Err(KernelLiftError::NotYetLifted { construct, .. }) => Err(construct),
        Err(other) => panic!("{other:?}"),
    }
}

#[test]
fn a_buffer_written_through_its_layout_is_not_also_written_another_way() {
    // control: the layout route alone lifts
    lifts(
        &format!("{C32}void k(C32* y) {{ y[0].x = 1.0f; float v = 2.0f; y[0].y = v; }}"),
        "C32",
        c32(),
    )
    .expect("the layout route alone");
    // every other route into the same bytes is refused by the write guard, even beside layout stores
    for body in [
        "y[0].x = 1.0f; unsigned char* raw = (unsigned char*)y; raw[3] = 1;",
        "y[0].x = 1.0f; float* f = (float*)y; f[1] = 2.0f;",
    ] {
        let src = format!("{C32}void k(C32* y) {{ {body} }}");
        let why = lifts(&src, "C32", c32()).expect_err(body);
        assert!(
            why.contains("read through a struct layout"),
            "{body}: {why}"
        );
    }
    // a pointer decayed from an array field, written, is the same refusal
    let tag = StructLayout::new(4, vec![FieldLayout::new("tag", 0, "unsigned char", 4)]);
    let decayed = "struct T { unsigned char tag[4]; };\n\
         void k(T* p) { p[0].tag[0] = 1; unsigned char* q = p[1].tag; q[2] = 3; }";
    let why = lifts(decayed, "T", tag.clone()).expect_err("decayed");
    assert!(why.contains("read through a struct layout"), "{why}");
    // control: the same two stores spelled as layout stores lift
    lifts(
        "struct T { unsigned char tag[4]; };\nvoid k(T* p) { p[0].tag[0] = 1; p[1].tag[2] = 3; }",
        "T",
        tag,
    )
    .expect("layout stores only");
}

#[test]
fn a_pointer_to_a_struct_with_no_layout_declines_by_name() {
    let src = format!("{C32}void k(C32* y) {{ y[0].x = 1.0f; }}");
    let err = lift_kernel_in(
        &C,
        &src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
    .expect_err("declines");
    assert!(err.to_string().contains("no layout"), "{err}");
    // control: the same kernel with a layout lifts
    lifts(&src, "C32", c32()).expect("with a layout");
}

#[test]
fn a_store_through_a_const_struct_pointer_is_refused() {
    let src = format!("{C32}void k(const C32* y) {{ y[0].x = 1.0f; }}");
    let err = lift_kernel_in(&C, &src, "k", &ctx("C32", c32())).expect_err("refused");
    assert!(err.to_string().contains("WriteToReadOnly"), "{err}");
    // control: a read through it lifts
    lifts(
        &format!("{C32}void k(float* out, const C32* y) {{ out[0] = y[0].x; }}"),
        "C32",
        c32(),
    )
    .expect("a read");
}

#[test]
fn a_layout_missing_a_field_or_a_compound_struct_assignment_declines_by_name() {
    let short = StructLayout::new(8, vec![FieldLayout::new("x", 0, "float", 1)]);
    let src = format!("{C32}void k(C32* y) {{ C32 v = y[0]; y[1] = v; }}");
    let why = lifts(&src, "C32", short).expect_err("declines");
    assert!(why.contains("layout"), "{why}");
    let compound = format!("{C32}void k(C32* y, const C32* z) {{ y[0] += z[0]; }}");
    assert!(lifts(&compound, "C32", c32()).is_err());
}
