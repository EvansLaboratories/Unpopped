// SPDX-License-Identifier: MIT OR Apache-2.0
//! A pointer declaration marked `__shared__` declines.

use unpopped::exec::LaunchShape;
use unpopped_convert::{Frontend, lift_kernel_launched};

// the parser blanks `__shared__` to `static` of the same length, so the walker reads the original text
fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let blanked = src.replace("__shared__", "static    ");
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(blanked, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

#[test]
fn a_shared_pointer_declaration_declines() {
    for decl in ["__shared__ int* p = s;", "__shared__ int *p = s, *q = s;"] {
        let src = format!("void k(int* out) {{ __shared__ int s[4]; {decl} out[0] = p[0]; }}");
        let launch = LaunchShape::new([4, 1, 1], [1, 1, 1]);
        let got = lift_kernel_launched(&C, &src, "k", launch);
        let why = format!("{:?}", got.err());
        assert!(why.contains("pointer declaration"), "{decl}: {why}");
    }
}
