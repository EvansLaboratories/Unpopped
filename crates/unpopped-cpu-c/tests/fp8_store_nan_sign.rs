// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The sign of a NaN through the C FP8 store helpers** (`unpopped::cfamily::fp8_helpers`): both `f8e4m3fn` and `f8e5m2`
//! have a NaN of each sign, and the helper keeps the one it is given, as the reference interpreter does.

use std::path::PathBuf;

use unpopped::cfamily::fp8_helpers;
use unpopped_cpu_c as _;
use unpopped_vocab::ElementKind;

#[path = "support/cc.rs"]
mod cc;
use cc::find_compiler;

#[test]
fn a_nan_keeps_its_sign_through_both_fp8_store_helpers() {
    let Some(cc) = find_compiler() else {
        eprintln!("SKIP a_nan_keeps_its_sign_through_both_fp8_store_helpers: no host C compiler.");
        return;
    };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("unpopped-fp8-nan");
    std::fs::create_dir_all(&dir).expect("scratch dir");

    let helpers: String = [ElementKind::Fp8E4M3FN, ElementKind::Fp8E5M2]
        .map(|t| fp8_helpers(t).expect("an FP8 element has helpers"))
        .concat();
    let src = format!(
        "#include <math.h>
#include <stdio.h>
{helpers}
int main(void) {{
    const float nan[2] = {{ copysignf(NAN, 1.0f), copysignf(NAN, -1.0f) }};
    for (int i = 0; i < 2; ++i) {{
        printf(\"%u\\n\", (unsigned)unpopped_f8e4m3fn_store(nan[i]));
        printf(\"%u\\n\", (unsigned)unpopped_f8e5m2_store(nan[i]));
    }}
    return 0;
}}
"
    );
    let c_file = dir.join("fp8_nan_sign.c");
    let exe = dir.join("fp8_nan_sign.exe");
    std::fs::write(&c_file, src).expect("write");
    cc.compile(&c_file, &exe, false)
        .unwrap_or_else(|e| panic!("compile the FP8 store helpers: {e}"));
    let out = std::process::Command::new(&exe).output().expect("run");
    assert!(out.status.success(), "exited {:?}", out.status);
    let got: Vec<u8> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim().parse().expect("a byte"))
        .collect();
    assert_eq!(got, [0x7F, 0x7F, 0xFF, 0xFF]);
}
