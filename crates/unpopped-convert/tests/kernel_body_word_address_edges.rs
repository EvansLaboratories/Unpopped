// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Edges of `kernel_body/word_address.rs`** (`unpopped_convert`; U115): every spelling of the address conversion, of the
//! word mask and of the half bit that the lift accepts, and the alignment claims and operators it must refuse.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// The kernel, with `cast` the conversion of `q` (`out + 3`, the high half of word 1), `mask` the word mask and `half` the
/// half bit: it stores 1 in the word when the address is in the high half, else 7.
fn source(cast: &str, mask: &str, half: &str) -> String {
    format!(
        "void k(unsigned short* out) {{ unsigned short* q = out + 3; uintptr_t a = {cast}; \
         unsigned int* w = (unsigned int*)({mask}); *w = ({half}) != 0 ? 1u : 7u; }}"
    )
}

fn run(src: &str, bytes: u32) -> Result<Vec<f64>, KernelLiftError> {
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .with_buffer_alignment("out", bytes);
    let k = lift_kernel_in(&C, src, "k", &ctx)?;
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_u16(&[4], &[0; 4]))];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("a buffer")
    };
    Ok(o.to_f64_vec())
}

const WANT: [f64; 4] = [0.0, 0.0, 1.0, 0.0];

#[test]
fn every_accepted_spelling_rounds_to_the_same_word() {
    let cast = "reinterpret_cast<uintptr_t>(q)";
    let mask = "a & ~uintptr_t(3)";
    for (c, m, h) in [
        ("(uintptr_t)q", mask, "a & 2"),
        ("reinterpret_cast< uintptr_t >(q)", mask, "a & 2"),
        ("reinterpret_cast<long long>(q)", mask, "a & 2"),
        ("reinterpret_cast<unsigned long long>(q)", mask, "a & 2"),
        (cast, "a & ~(uintptr_t)3", "a & 2"),
        (cast, "a & ~3", "a & 2"),
        (cast, "(a & ~uintptr_t(3))", "a & 2"),
        (cast, "((a & ~uintptr_t(3)))", "a & 2"),
        (cast, " a  &  ~ uintptr_t( 3 ) ", "a & 2"),
        (cast, "a & ~std::uintptr_t(3)", "a & 2"),
        (cast, mask, "a & uintptr_t(2)"),
        (cast, mask, "a & (uintptr_t)2"),
        (cast, mask, "a & std::uintptr_t(2)"),
    ] {
        let src = source(c, m, h);
        assert_eq!(
            run(&src, 4).unwrap_or_else(|e| panic!("{src}: {e:?}")),
            WANT,
            "{src}"
        );
    }
}

#[test]
fn the_half_bit_is_a_value_of_the_address() {
    let src = "void k(unsigned short* out) { unsigned short* q = out + 3; uintptr_t a = (uintptr_t)q; \
               out[0] = (unsigned short)(a & 2); }";
    assert_eq!(run(src, 4).expect("lifts"), [2.0, 0.0, 0.0, 0.0]);
}

#[test]
fn a_zero_alignment_or_another_operator_declines() {
    let ok = source("(uintptr_t)q", "a & ~uintptr_t(3)", "a & 2");
    assert!(run(&ok, 4).is_ok());
    assert!(run(&ok, 0).is_err(), "a zero alignment is no claim");
    let or = source("(uintptr_t)q", "a | ~uintptr_t(3)", "a & 2");
    assert!(run(&or, 4).is_err(), "`a | mask` is not a rounding down");
}
