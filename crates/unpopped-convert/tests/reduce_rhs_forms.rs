// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Every spelling of a reduce update lifts to its own op** (ROADMAP U39 mutant pass: seeded mutants of the product and the
//! `min` branches of the update classifier survived every other test). `acc = acc * e`, `acc = e * acc`, `acc = fminf(acc, e)`
//! and `acc = fmax(e, acc)` each give the reduction the operator names, with the accumulator on either side.

use unpopped::LiftError;
use unpopped::artifact::{BindingRole, Packing};
use unpopped::ir::{OpDef, ReduceOp, input};
use unpopped::resource_map::{DeclaredBuffer, ResourceMap};
use unpopped_convert::{Frontend, lift_reduction_with};
use unpopped_vocab::ElementKind as K;

const F32: &[K] = &[K::F32];

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_cpp::LANGUAGE.into())
        .ok()?;
    parser.parse(src, None)
}

const OPENCL: Frontend = Frontend::new("opencl-c", "__kernel", &[], "out", "in", parse);

fn map() -> ResourceMap {
    let b = |n: &str, i: u32, role| DeclaredBuffer::new(n, 0, i, role, K::F32, Packing::Unpacked);
    ResourceMap::new(
        vec![
            b("out", 0, BindingRole::Write),
            b("in", 1, BindingRole::Read),
        ],
        None,
    )
}

fn lift_reduce(update: &str) -> Result<OpDef, LiftError> {
    let src = format!(
        "__kernel void f(__global const float* in, __global float* out, long n) {{ float acc = 0.0f; \
         for (long i = 0; i < n; ++i) {{ {update} }} out[0] = acc; }}"
    );
    lift_reduction_with(&OPENCL, &src, "f", F32, Some(&map())).map(|l| l.op)
}

fn reduction(op: ReduceOp) -> OpDef {
    OpDef::reduction("f", 1, F32, input(0), op)
}

#[test]
fn a_product_update_lifts_as_prod_with_the_accumulator_on_either_side() {
    for update in ["acc = acc * in[i];", "acc = in[i] * acc;", "acc *= in[i];"] {
        assert_eq!(
            lift_reduce(update).unwrap(),
            reduction(ReduceOp::Prod),
            "{update}"
        );
    }
}

#[test]
fn a_sum_update_lifts_as_sum_with_the_accumulator_on_either_side() {
    for update in ["acc = acc + in[i];", "acc = in[i] + acc;"] {
        assert_eq!(
            lift_reduce(update).unwrap(),
            reduction(ReduceOp::Sum),
            "{update}"
        );
    }
}

#[test]
fn min_and_max_calls_lift_as_min_and_max_with_the_accumulator_in_either_argument() {
    for (update, op) in [
        ("acc = fminf(acc, in[i]);", ReduceOp::Min),
        ("acc = fmin(in[i], acc);", ReduceOp::Min),
        ("acc = fmaxf(acc, in[i]);", ReduceOp::Max),
        ("acc = fmax(in[i], acc);", ReduceOp::Max),
    ] {
        assert_eq!(lift_reduce(update).unwrap(), reduction(op), "{update}");
    }
}

#[test]
fn an_update_that_does_not_involve_the_accumulator_does_not_lift() {
    assert!(lift_reduce("acc = in[i] * in[i];").is_err());
    assert!(lift_reduce("acc = fminf(in[i], in[i]);").is_err());
}
