// SPDX-License-Identifier: MIT OR Apache-2.0
//! `std140`, `std430` and scalar block offsets (union row Slang 12). Expected numbers are
//! worked by hand from the OpenGL 4.6 rules, section 7.6.2.2.

use unpopped::artifact::LayoutRule::{self, Scalar, Std140, Std430};
use unpopped::block_layout::{BlockLayoutError, BlockType, derive_params, member_offsets};
use unpopped_vocab::ElementKind as K;

fn f() -> BlockType {
    BlockType::Scalar(K::F32)
}

fn v(lanes: u32) -> BlockType {
    BlockType::Vector(K::F32, lanes)
}

fn arr(t: BlockType, len: u32) -> BlockType {
    BlockType::Array(Box::new(t), len)
}

fn check(members: &[BlockType], want: [(LayoutRule, &[u32]); 3]) {
    for (rule, offsets) in want {
        assert_eq!(member_offsets(rule, members).unwrap(), offsets, "{rule:?}");
    }
}

#[test]
fn a_vec3_aligns_to_four_scalars_except_in_scalar_layout() {
    check(
        &[f(), v(3), f(), v(2)],
        [
            (Std140, &[0, 16, 28, 32]),
            (Std430, &[0, 16, 28, 32]),
            (Scalar, &[0, 4, 16, 20]),
        ],
    );
}

#[test]
fn only_std140_pads_array_elements_to_16() {
    check(
        &[f(), arr(f(), 3), f()],
        [
            (Std140, &[0, 16, 64]),
            (Std430, &[0, 4, 16]),
            (Scalar, &[0, 4, 16]),
        ],
    );
}

#[test]
fn an_array_of_vec3_has_the_vector_alignment_as_stride() {
    check(
        &[arr(v(3), 2), f()],
        [(Std140, &[0, 32]), (Std430, &[0, 32]), (Scalar, &[0, 24])],
    );
}

#[test]
fn a_nested_struct_is_padded_to_its_own_alignment() {
    let inner = BlockType::Struct(vec![v(2), f()]);
    check(
        &[f(), inner, f()],
        [
            (Std140, &[0, 16, 32]),
            (Std430, &[0, 8, 24]),
            (Scalar, &[0, 4, 16]),
        ],
    );
}

#[test]
fn derived_param_offsets_follow_the_natural_alignment_of_each_scalar() {
    let fields = [("a", K::U8), ("b", K::F64), ("c", K::F16), ("d", K::I32)];
    for rule in [Std140, Std430, Scalar] {
        let p = derive_params(rule, &fields).unwrap();
        let at: Vec<u32> = p.fields.iter().map(|f| f.offset).collect();
        assert_eq!((p.rule, at), (rule, vec![0, 8, 16, 20]));
        assert_eq!(p.fields[1].name, "b");
    }
}

#[test]
fn what_has_no_layout_is_refused_by_name() {
    let refused = |t: BlockType| member_offsets(Std430, &[t]).unwrap_err();
    assert_eq!(
        refused(BlockType::Scalar(K::Bool)),
        BlockLayoutError::Element(K::Bool)
    );
    assert_eq!(
        refused(BlockType::Scalar(K::I4)),
        BlockLayoutError::Element(K::I4)
    );
    assert_eq!(refused(v(5)), BlockLayoutError::Lanes(5));
    assert_eq!(refused(arr(f(), 0)), BlockLayoutError::Empty);
    assert_eq!(refused(BlockType::Struct(vec![])), BlockLayoutError::Empty);
    assert_eq!(refused(arr(f(), u32::MAX)), BlockLayoutError::Overflow);
}
