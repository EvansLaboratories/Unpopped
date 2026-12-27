// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Round 33: edges of the idiom recognizers** (`read_hints`, `hints.rs`). Each test names what a seeded mutant of the reader got
//! past the inline tests: the smallest counted unroll, the `pragma unroll` words themselves, a directive line that spells a vector
//! type, a leading underscore on a word, and every base type the vector rule names.

use unpopped::lift::HintKind;
use unpopped_convert::read_hints;
use unpopped_vocab::TargetId;

fn kinds(src: &str) -> Vec<HintKind> {
    let target = TargetId::parse("cuda:sm80").expect("a valid cuda token");
    read_hints(src, &target)
        .into_iter()
        .map(|h| h.kind)
        .collect()
}

#[test]
fn the_smallest_counted_unroll_is_two() {
    assert_eq!(kinds("#pragma unroll 2\n"), [HintKind::Unroll(2)]);
    // control: one still states no count
    assert!(kinds("#pragma unroll 1\n").is_empty());
}

#[test]
fn a_count_after_another_pragma_is_not_an_unroll() {
    assert!(kinds("#pragma omp 4\n").is_empty());
    assert!(kinds("#pragma once 4\n").is_empty());
    assert!(kinds("#line 4\n").is_empty());
    // control: the same count after `pragma unroll` is one
    assert_eq!(kinds("#pragma unroll 4\n"), [HintKind::Unroll(4)]);
}

#[test]
fn a_directive_line_states_no_vector_width() {
    assert!(kinds("#define V float4\n").is_empty());
    // control: the same spelling on an ordinary line is one
    assert_eq!(kinds("float4 a;\n"), [HintKind::VecWidth(4)]);
}

#[test]
fn a_word_with_a_leading_underscore_is_not_a_vector_type() {
    assert!(kinds("_float4 a;\n").is_empty());
    assert!(kinds("a_float4 b;\n").is_empty());
    assert_eq!(kinds("float4 a;\n"), [HintKind::VecWidth(4)]);
}

#[test]
fn every_base_type_the_rule_names_gives_its_width() {
    for base in [
        "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "float", "double",
        "half",
    ] {
        assert_eq!(
            kinds(&format!("{base}2 a;\n")),
            [HintKind::VecWidth(2)],
            "{base}2"
        );
    }
    // controls: a lookalike base and a width outside 2 to 4 give nothing
    assert!(kinds("bool2 a; float5 b; float1 c;\n").is_empty());
}
