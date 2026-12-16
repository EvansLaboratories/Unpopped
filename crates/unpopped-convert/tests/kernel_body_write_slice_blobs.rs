// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A template kernel over a byte-width struct, through the pointer-to-struct path** (`write_slice_byte_kernel<Blob>` of the
//! Baracuda write-slice header, kept here as the kernel text it is; instantiated with `with_type("Blob", ...)` and the caller's own
//! layout of the blob). One launch thread walks the slab; each source blob is copied whole into its destination cell. Values are
//! worked out by hand for a `[2,3]` source written at `[1,1]` of a `[3,5]` destination.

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

const KERNEL: &str = "constexpr int MAX_RANK = 8;\n\
struct DimsI32 { int v[MAX_RANK]; };\n\
struct Blob1 { unsigned char bytes[1]; };\n\
struct Blob2 { unsigned short bytes; };\n\
struct Blob4 { unsigned int bytes; };\n\
struct Blob16 { unsigned long long lo, hi; };\n\
template <typename Blob>\n\
void k(Blob* dest, const Blob* source, long long source_numel, int rank, DimsI32 dest_shape, DimsI32 source_shape, DimsI32 range_start)\n\
{\n\
    long long tid = 0;\n\
    long long step = 1;\n\
    for (long long i = tid; i < source_numel; i += step) {\n\
        long long linear = i;\n\
        long long coord[MAX_RANK] = {0};\n\
        for (int d = rank - 1; d >= 0; --d) {\n\
            int s = source_shape.v[d];\n\
            long long c = (s == 0) ? 0 : (linear % (long long)s);\n\
            if (s != 0) linear /= (long long)s;\n\
            coord[d] = c;\n\
        }\n\
        long long dest_off = 0;\n\
        long long mul = 1;\n\
        for (int d = rank - 1; d >= 0; --d) {\n\
            dest_off += (coord[d] + (long long)range_start.v[d]) * mul;\n\
            mul *= (long long)dest_shape.v[d];\n\
        }\n\
        dest[dest_off] = source[i];\n\
    }\n\
}";

fn dims(v: [i128; 2]) -> KernelArg {
    let mut a: Vec<KernelArg> = v.iter().map(|&x| KernelArg::Int(x)).collect();
    a.extend((2..8).map(|_| KernelArg::Int(0)));
    KernelArg::Struct(a)
}

/// Write a `[2,3]` source of `size`-byte blobs at `[1,1]` of a `[3,5]` destination; the destination before is 0xEE bytes.
fn slice(blob: &str, layout: StructLayout) -> Vec<u8> {
    let size = layout.size as usize;
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_type("Blob", blob)
        .with_struct_layout(blob, layout);
    let k = lift_kernel_in(&C, KERNEL, "k", &ctx).expect("lifts");
    let source: Vec<u8> = (0..6 * size).map(|i| (i % 251) as u8).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u8(
            &[(15 * size) as i64],
            &vec![0xEE; 15 * size],
        )),
        KernelArg::Buffer(TypedBuffer::from_u8(&[(6 * size) as i64], &source)),
        KernelArg::Int(6),
        KernelArg::Int(2),
        dims([3, 5]),
        dims([2, 3]),
        dims([1, 1]),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.bytes.clone()
}

/// What the kernel must write: source row `r`, column `c` lands in destination cell `(1 + r) * 5 + 1 + c`.
fn expected(size: usize) -> Vec<u8> {
    let mut want = vec![0xEE; 15 * size];
    for r in 0..2 {
        for c in 0..3 {
            let (s, d) = ((r * 3 + c) * size, ((1 + r) * 5 + 1 + c) * size);
            for b in 0..size {
                want[d + b] = ((s + b) % 251) as u8;
            }
        }
    }
    want
}

#[test]
fn a_four_byte_blob_is_written_into_its_slice() {
    let l = StructLayout::new(4, vec![FieldLayout::new("bytes", 0, "unsigned int", 1)]);
    assert_eq!(slice("Blob4", l), expected(4));
}

#[test]
fn a_two_byte_blob_is_written_into_its_slice() {
    let l = StructLayout::new(2, vec![FieldLayout::new("bytes", 0, "unsigned short", 1)]);
    assert_eq!(slice("Blob2", l), expected(2));
}

#[test]
fn a_one_byte_array_blob_is_written_into_its_slice() {
    let l = StructLayout::new(1, vec![FieldLayout::new("bytes", 0, "unsigned char", 1)]);
    assert_eq!(slice("Blob1", l), expected(1));
}

#[test]
fn a_sixteen_byte_blob_is_written_into_its_slice() {
    let l = StructLayout::new(
        16,
        vec![
            FieldLayout::new("lo", 0, "unsigned long long", 1),
            FieldLayout::new("hi", 8, "unsigned long long", 1),
        ],
    );
    assert_eq!(slice("Blob16", l), expected(16));
}
