// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A multi-output elementwise op may carry a layout view or a runtime base offset** (`plan/views.rs`; baracuda SA-10). Both
//! used to be refused at the plan gate because the combination was "unproven"; the reference evaluator walks every output over one
//! set of shared input reads, so these tests are the proof, with values worked out by hand. Gather and scatter stay gated.
//! A 2-byte (`F16`) case and a sub-byte case are here; the serial C emitter keeps declining a multi-output plan by name.

use unpopped::ir::{BaseOffset, OpDef, View, input, konst};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::plan::try_build_plan;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, try_structure_key};

fn f32s(b: &TypedBuffer) -> Vec<f32> {
    b.bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn f32_buf(shape: &[i64], strides: &[i64], v: &[f32]) -> TypedBuffer {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    TypedBuffer::new(ElementKind::F32, shape.to_vec(), strides.to_vec(), bytes)
}

fn two(dtype: ElementKind) -> OpDef {
    OpDef::elementwise_multi(
        "two",
        1,
        &[dtype],
        vec![input(0) * konst(2.0), input(0) + konst(1.0)],
    )
}

/// Iteration shape [2,3] reading a [3,2] producer through a transpose: out[i][j] = producer[j][i].
fn viewed(dtype: ElementKind) -> (OpDef, [OperandDesc; 3]) {
    let mut op = two(dtype);
    op.views = vec![View::Permute { perm: vec![1, 0] }];
    let p = OperandDesc::new(2, &[3, 2], &[2, 1], dtype, 256);
    let o = OperandDesc::new(2, &[2, 3], &[3, 1], dtype, 256);
    (op, [p, o, o])
}

#[test]
fn a_transposed_input_feeds_every_output() {
    let (op, ops) = viewed(ElementKind::F32);
    let key = try_structure_key(OpCategory::BinaryElementwise, &ops, ArchSku::Sm89).expect("a key");
    let plan = try_build_plan(&op, &key).expect("a viewed multi-output op plans");
    let ins = [f32_buf(&[3, 2], &[2, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])];
    let out = evaluate(&plan, &ops, &ins, &[]);
    assert_eq!(out.len(), 2);
    // the transposed read is [[1,3,5],[2,4,6]]
    assert_eq!(f32s(&out[0]), vec![2.0, 6.0, 10.0, 4.0, 8.0, 12.0]);
    assert_eq!(f32s(&out[1]), vec![2.0, 4.0, 6.0, 3.0, 5.0, 7.0]);
}

#[test]
fn the_same_in_a_two_byte_element() {
    let (op, ops) = viewed(ElementKind::F16);
    let key = try_structure_key(OpCategory::BinaryElementwise, &ops, ArchSku::Sm89).expect("a key");
    let plan = try_build_plan(&op, &key).expect("plans");
    // 1.0 2.0 3.0 4.0 5.0 6.0 as f16 bits
    let bits: [u16; 6] = [0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600];
    let ins = [TypedBuffer::from_f16_bits(&[3, 2], &bits)];
    let out = evaluate(&plan, &ops, &ins, &[]);
    assert_eq!(out[0].to_f64_vec(), vec![2.0, 6.0, 10.0, 4.0, 8.0, 12.0]);
    assert_eq!(out[1].to_f64_vec(), vec![2.0, 4.0, 6.0, 3.0, 5.0, 7.0]);
}

#[test]
fn a_runtime_offset_shifts_every_operand_and_output_alike() {
    use BaseOffset::Runtime;
    let shape = [2, 3];
    let d = OperandDesc::new(2, &shape, &[3, 1], ElementKind::F32, 256);
    let ops = [d, d, d];
    let key = try_structure_key(OpCategory::BinaryElementwise, &ops, ArchSku::Sm89).expect("a key");
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    // control: the same op with no offsets, on the values alone
    let plain_op = two(ElementKind::F32);
    let plain = try_build_plan(&plain_op, &key).expect("plans");
    let want = evaluate(&plain, &ops, &[f32_buf(&shape, &[3, 1], &values)], &[]);
    // the offset op reads the same values 4 elements into junk padding
    let op = two(ElementKind::F32).with_base_offsets(vec![Runtime], Runtime);
    let plan = try_build_plan(&op, &key).expect("an offset multi-output op plans");
    let mut padded = vec![f32::from_bits(0x5a5a_5a5a); 4];
    padded.extend(values);
    padded.extend([f32::from_bits(0x5a5a_5a5a); 3]);
    let mut input = f32_buf(&shape, &[3, 1], &padded);
    input.base_offset = 4;
    let got = evaluate(&plan, &ops, std::slice::from_ref(&input), &[]);
    assert_eq!(got.len(), 2);
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(f32s(g)[..6], f32s(w)[..6]);
    }
    // the offset matters: dropped, the op reads the junk in front
    let mut dropped = input.clone();
    dropped.base_offset = 0;
    let bad = evaluate(&plan, &ops, &[dropped], &[]);
    assert_ne!(
        f32s(&bad[0])[..6],
        f32s(&want[0])[..6],
        "the offset is honored"
    );
}

// --- gather and scatter with a second output stated on the op ---------------------------------
//
// The extra output is written into the op (`extra_out_bodies`), never derived from sibling ops.
// One index is resolved per iteration; every output reads (gather) or stores (scatter) at that
// one address; the out-of-range policy is the single-output op's.

use unpopped::ir::OobPolicy;

fn le(dtype: ElementKind, v: i64) -> Vec<u8> {
    match dtype {
        ElementKind::I16 => (v as i16).to_le_bytes().to_vec(),
        _ => (v as i32).to_le_bytes().to_vec(),
    }
}

fn ints(dtype: ElementKind, shape: &[i64], v: &[i64]) -> TypedBuffer {
    let bytes = v.iter().flat_map(|&x| le(dtype, x)).collect();
    let n = shape.len();
    let mut strides = vec![1; n];
    for d in (0..n - 1).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    TypedBuffer::new(dtype, shape.to_vec(), strides, bytes)
}

fn values(dtype: ElementKind, b: &TypedBuffer) -> Vec<i64> {
    let w = if dtype == ElementKind::I16 { 2 } else { 4 };
    b.bytes
        .chunks_exact(w)
        .map(|c| {
            if w == 2 {
                i64::from(i16::from_le_bytes(c.try_into().unwrap()))
            } else {
                i64::from(i32::from_le_bytes(c.try_into().unwrap()))
            }
        })
        .collect()
}

fn with_double(mut op: OpDef) -> OpDef {
    op.extra_out_bodies = vec![(input(0) + input(0)).0];
    op
}

fn desc(shape: [i64; 2], dtype: ElementKind) -> OperandDesc {
    OperandDesc::new(2, &shape, &[shape[1], 1], dtype, 256)
}

fn run(op: &OpDef, ops: &[OperandDesc], ins: &[TypedBuffer]) -> Vec<TypedBuffer> {
    let key = try_structure_key(OpCategory::BinaryElementwise, ops, ArchSku::Sm89).expect("a key");
    let plan = try_build_plan(op, &key).expect("the multi-output op plans");
    evaluate(&plan, ops, ins, &[])
}

#[test]
fn a_gather_with_a_stated_second_output_reads_once_and_stores_twice() {
    for dtype in [ElementKind::I32, ElementKind::I16] {
        let (data, out) = ([4, 3], [6, 3]);
        let single = OpDef::gather("g", &[dtype], 0, OobPolicy::Skip, ElementKind::I32);
        let multi = with_double(single.clone());
        let d: Vec<i64> = (0..12).map(|i| i * 3 - 7).collect();
        // rows 0..3 in range; -1 and 4 are out of range and Skip leaves the cell at zero
        let idx: Vec<i64> = vec![2, 0, 3, -1, 1, 4, 3, 3, 0, 1, 2, 0, 1, 1, 1, 0, 2, 3];
        let ins = [ints(dtype, &data, &d), ints(ElementKind::I32, &out, &idx)];
        let want = run(
            &single,
            &[
                desc(data, dtype),
                desc(out, ElementKind::I32),
                desc(out, dtype),
            ],
            &ins,
        );
        let got = run(
            &multi,
            &[
                desc(data, dtype),
                desc(out, ElementKind::I32),
                desc(out, dtype),
                desc(out, dtype),
            ],
            &ins,
        );
        assert_eq!(got.len(), 2);
        let w = values(dtype, &want[0]);
        assert_eq!(
            values(dtype, &got[0]),
            w,
            "{dtype:?} output 0 is the single-output gather"
        );
        let doubled: Vec<i64> = w.iter().map(|x| x * 2).collect();
        assert_eq!(
            values(dtype, &got[1]),
            doubled,
            "{dtype:?} output 1 uses the same index"
        );
        // control: some cells were skipped (zero) and some were read
        assert!(w.contains(&0) && w.iter().any(|&x| x != 0));
        // cells 3 and 5 hold indexes -1 and 4, out of range: Skip leaves them at zero
        assert_eq!((w[3], w[5]), (0, 0), "{dtype:?} skipped cells stay zero");
    }
}

#[test]
fn a_scatter_add_with_a_stated_second_output_stores_both_at_one_address() {
    {
        let dtype = ElementKind::I32;
        let (src, dst) = ([6, 2], [4, 2]);
        let single = OpDef::scatter_add("s", &[dtype], 0, ElementKind::I32);
        let multi = with_double(single.clone());
        let s: Vec<i64> = (1..=12).collect();
        // duplicates (0 twice, 3 three times), and 9 / -2 out of range: skipped
        let idx: Vec<i64> = vec![0, 0, 3, 3, 9, 9, 3, 3, 0, 0, -2, -2];
        let ins = [ints(dtype, &src, &s), ints(ElementKind::I32, &src, &idx)];
        let want = run(
            &single,
            &[
                desc(src, dtype),
                desc(src, ElementKind::I32),
                desc(dst, dtype),
            ],
            &ins,
        );
        let got = run(
            &multi,
            &[
                desc(src, dtype),
                desc(src, ElementKind::I32),
                desc(dst, dtype),
                desc(dst, dtype),
            ],
            &ins,
        );
        assert_eq!(got.len(), 2);
        let w = values(dtype, &want[0]);
        assert_eq!(values(dtype, &got[0]), w);
        let doubled: Vec<i64> = w.iter().map(|x| x * 2).collect();
        assert_eq!(values(dtype, &got[1]), doubled);
        // rows hit: 0 gets (1,2)+(9,10)... worked by hand: row0 = [1+2... ] checked against the baseline sum
        assert_eq!(
            w.iter().sum::<i64>(),
            1 + 2 + 3 + 4 + 7 + 8 + 9 + 10,
            "skipped rows add nothing"
        );
    }
}

#[test]
fn an_assigning_scatter_in_a_two_byte_element_stores_both_outputs_at_one_address() {
    let dtype = ElementKind::I16;
    let (src, dst) = ([4, 2], [4, 2]);
    let single = OpDef::scatter("s", &[dtype], 0, ElementKind::I32);
    let multi = with_double(single.clone());
    let s: Vec<i64> = vec![10, 11, 20, 21, 30, 31, 40, 41];
    // unique targets (Assign with duplicates has no defined order): 3, 0, out of range, 1
    let idx: Vec<i64> = vec![3, 3, 0, 0, 7, 7, 1, 1];
    let ins = [ints(dtype, &src, &s), ints(ElementKind::I32, &src, &idx)];
    let one = [
        desc(src, dtype),
        desc(src, ElementKind::I32),
        desc(dst, dtype),
    ];
    let want = run(&single, &one, &ins);
    let two = [one[0], one[1], one[2], one[2]];
    let got = run(&multi, &two, &ins);
    assert_eq!(values(dtype, &want[0]), vec![20, 21, 40, 41, 0, 0, 10, 11]);
    assert_eq!(values(dtype, &got[0]), values(dtype, &want[0]));
    assert_eq!(values(dtype, &got[1]), vec![40, 42, 80, 82, 0, 0, 20, 22]);
}

#[test]
fn the_kernel_lift_declines_a_multi_output_op_by_name() {
    use unpopped::kernel_lift::{lift_elementwise_opdef, lift_gather_opdef, lift_scatter_opdef};
    let g = with_double(OpDef::gather(
        "g",
        &[ElementKind::I32],
        0,
        OobPolicy::Skip,
        ElementKind::I32,
    ));
    let s = with_double(OpDef::scatter(
        "s",
        &[ElementKind::I32],
        0,
        ElementKind::I32,
    ));
    let v = {
        let (op, _) = viewed(ElementKind::F32);
        op
    };
    for (what, r) in [
        ("gather", lift_gather_opdef(&g, ElementKind::I32, 2).err()),
        ("scatter", lift_scatter_opdef(&s, ElementKind::I32, 2).err()),
        (
            "viewed",
            lift_elementwise_opdef(&v, ElementKind::F32, 2).err(),
        ),
    ] {
        eprintln!("{what}: {r:?}");
        assert!(
            r.is_some(),
            "{what}: the lift must decline, not drop an output"
        );
    }
}

#[test]
fn a_sub_byte_element_flows_to_both_outputs() {
    let d = |s: [i64; 2]| OperandDesc::new(2, &s, &[s[1], 1], ElementKind::I4, 256);
    let op = OpDef::elementwise_multi("e", 1, &[ElementKind::I4], vec![input(0), input(0)]);
    let ops = [d([2, 2]), d([2, 2]), d([2, 2])];
    // four nibbles 1,2,3,4 packed low nibble first
    let x = TypedBuffer::new(ElementKind::I4, vec![2, 2], vec![2, 1], vec![0x21, 0x43]);
    let out = run(&op, &ops, std::slice::from_ref(&x));
    eprintln!(
        "sub-byte out bytes: {:x?} {:x?}",
        out[0].bytes, out[1].bytes
    );
    assert_eq!(
        out[0].bytes, x.bytes,
        "output 0 is the input, nibble for nibble"
    );
    assert_eq!(
        out[1].bytes, x.bytes,
        "output 1 is the input, nibble for nibble"
    );
}
