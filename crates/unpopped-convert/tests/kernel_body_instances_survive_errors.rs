// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19**: a class template instance the walker adds must be read wherever the rest of the file leaves the parser.
//! The instance used to be added at the END of the text, where an earlier region the parser could not read (a trailing macro call,
//! a host `k<<<g, b>>>(..)` launch) could swallow it: it was then no struct, `typename Dt::Compute` found no trait and the kernel
//! declined. It is now added just before the kernel.

use unpopped::exec::LaunchShape;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const SRC: &str = "template <typename T> struct Dt;\n\
template <> struct Dt<float> { using Compute = float; static float load(float v) { return v; } };\n\
template <typename T> void k(float* out, const float* in) {\n\
    using D = Dt<T>;\n\
    using Cm = typename D::Compute;\n\
    Cm a = D::load(in[0]);\n\
    out[0] = a;\n\
}\n";

fn lifts(tail: &str) -> Result<(), unpopped_convert::KernelLiftError> {
    let src = format!("{SRC}{tail}");
    let ctx = LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])).with_type("T", "float");
    lift_kernel_in(&C, &src, "k", &ctx).map(|_| ())
}

/// The `.cu` files of a kernel library end in macro calls with no `;`, one per type. Which tail makes the parser swallow the text
/// appended after it is not something to reason about (this one fails and the same call on one line does not), so the test
/// keeps the shape that failed in Baracuda's `scan_log_cumsum_exp_backward_fp.cu`.
#[test]
fn a_trailing_macro_call_does_not_hide_the_instance() {
    lifts("").expect("control: a clean file");
    lifts(
        "
BARACUDA_KERNELS_LOG_CUMSUM_EXP_BACKWARD_INSTANTIATE(
    scan_log_cumsum_exp_backward_f32, float)
",
    )
    .expect("lifts with the macro call after the kernel");
}
