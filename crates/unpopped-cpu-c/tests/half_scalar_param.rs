// SPDX-License-Identifier: MIT OR Apache-2.0
//! A runtime scalar param on an `F16` or `Bf16` plan (ROADMAP D3): the param is declared `float` and the caller passes a float
//! value; the plan computes in `float` and encodes once at the store (the U26 contract). Declared as the 16-bit carrier it was read
//! as a number made of the pattern's bits, so every output was wrong. Checked through a real C compiler against the oracle, over
//! every 16-bit input pattern.

use std::path::PathBuf;

use unpopped::backend::GeneratedKernel;
use unpopped::ir::{OpDef, input, param};
use unpopped::oracle::{TypedBuffer, evaluate};
use unpopped::{build_plan, generate};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::{ArchSku, ElementKind, OpCategory, OperandDesc, structure_key};

#[path = "support/cc.rs"]
mod cc;
use cc::find_compiler;

fn half_buffer(dt: ElementKind, bits: &[u16]) -> TypedBuffer {
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    TypedBuffer::from_packed_bytes(dt, &[bits.len() as i64], &bytes)
}

/// The C program: every 16-bit pattern in, the kernel called with `scale` as its param, every output printed.
fn program(kernel: &GeneratedKernel, n: i64, scale: f64) -> String {
    format!(
        "{}\n#include <stdio.h>\nstatic unsigned short in0[{n}], out[{n}];\nint main(void) {{\n    long long i;\n    for (i = 0; i < {n}; ++i) {{ in0[i] = (unsigned short)i; out[i] = 0xAAAAu; }}\n    {}(in0, out, {n}, {scale:?}f);\n    for (i = 0; i < {n}; ++i) printf(\"%u\\n\", (unsigned)out[i]);\n    return 0;\n}}\n",
        kernel.source, kernel.name
    )
}

/// Compile and run `program`, returning the printed 16-bit outputs.
fn run_c(cc: &cc::CCompiler, tag: &str, src: &str) -> Vec<u16> {
    let dir: PathBuf = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("unpopped-e2e");
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let c_file = dir.join(format!("half_param_{tag}.c"));
    let exe = dir.join(format!("half_param_{tag}.exe"));
    std::fs::write(&c_file, src).expect("write");
    cc.compile(&c_file, &exe, false)
        .unwrap_or_else(|e| panic!("{tag}: compile: {e}"));
    let out = std::process::Command::new(&exe).output().expect("run");
    assert!(out.status.success(), "{tag}: exited {:?}", out.status);
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.trim().parse().expect("integer"))
        .collect()
}

/// Indices where the kernel's output differs from the oracle's, as `(input, got)`.
fn disagreements(have: &[f64], want: &[f64], a: &[u16], got: &[u16]) -> Vec<(u16, u16)> {
    (0..got.len())
        .filter(|&i| {
            if want[i].is_nan() {
                !have[i].is_nan()
            } else {
                have[i].to_bits() != want[i].to_bits()
            }
        })
        .map(|i| (a[i], got[i]))
        .collect()
}

#[test]
fn a_half_plan_param_is_a_float_the_caller_passes() {
    let Some(cc) = find_compiler() else {
        eprintln!("SKIP a_half_plan_param_is_a_float_the_caller_passes: no host C compiler.");
        return;
    };
    // 1.5 and 0.1 (not exact in either half: the product needs one rounding at the store)
    for (tag, dt, scale) in [
        ("f16", ElementKind::F16, 1.5f64),
        ("bf16", ElementKind::Bf16, 0.1),
    ] {
        let op = OpDef::elementwise("scaleh", 1, &[dt], input(0) * param(0));
        let n = 65536i64;
        let operands = vec![OperandDesc::new(1, &[n], &[1], dt, 2); 2];
        let key = structure_key(OpCategory::UnaryElementwise, &operands, ArchSku::Sm89);
        let kernel = generate(&op, &key, &CpuC);
        assert!(
            kernel.source.contains("float p0") && !kernel.source.contains("unsigned short p0"),
            "{tag}: the param must be a float:\n{}",
            kernel.source
        );
        let got = run_c(&cc, tag, &program(&kernel, n, scale));
        assert_eq!(got.len(), n as usize);
        let a: Vec<u16> = (0..n).map(|i| i as u16).collect();
        let plan = build_plan(&op, &key);
        let want = evaluate(&plan, &operands, &[half_buffer(dt, &a)], &[scale])
            .into_iter()
            .next()
            .unwrap()
            .to_f64_vec();
        let have = half_buffer(dt, &got).to_f64_vec();
        let bad = disagreements(&have, &want, &a, &got);
        assert!(
            bad.is_empty(),
            "{tag}: {} of {n} outputs disagree with the oracle; first (in, got): {:04X?}",
            bad.len(),
            &bad[..bad.len().min(6)]
        );
        // control: the param changed the answer (a product with 1.0 would match even if the param were ignored)
        let same = half_buffer(dt, &a).to_f64_vec();
        let moved =
            (0..a.len()).any(|i| same[i].is_finite() && same[i] != 0.0 && same[i] != have[i]);
        assert!(moved, "{tag}: the param had no effect");
    }
}
