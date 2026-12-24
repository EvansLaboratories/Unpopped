// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A struct parameter passed as a C struct, by value or by address, computes what the flattened form computes** (ROADMAP U23,
//! `CpuC::lower_kernel_with`). The fields have different types and values and a scalar follows the struct, so a swapped, dropped or
//! shifted field changes the number. The C is compiled and run; with no host C compiler the run prints SKIP, the text checks stay.

use std::path::PathBuf;
use std::process::Command;

use unpopped::backend::Backend;
use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, StructField};
use unpopped_cpu_c::{CpuC, StructAbi};
use unpopped_vocab::ElementKind::{F32, I32};

#[path = "support/cc.rs"]
mod cc;

const NAME: &str = "unpopped_cpu_kernel_sabi";

/// `out[0] = cfg.s * (float)cfg.n + bias`, with `cfg` between the buffer and the scalar.
fn kernel() -> KernelFn {
    let local = |i| Box::new(ScalarExpr::Local(i));
    let n = ScalarExpr::Cast(
        local(1),
        CastSpec {
            to: F32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    );
    let value = ScalarExpr::Add(Box::new(ScalarExpr::Mul(local(0), Box::new(n))), local(2));
    KernelFn::new(
        "sabi",
        F32,
        vec![
            Param::buffer("out", F32, BufferRole::Write, Some(1)),
            Param::structure(
                "cfg",
                vec![StructField::new("s", F32, 0), StructField::new("n", I32, 1)],
            ),
            Param::scalar("bias", F32, 2),
        ],
        vec![
            LocalDecl::scalar(F32),
            LocalDecl::scalar(I32),
            LocalDecl::scalar(F32),
        ],
        Block(vec![Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![ScalarExpr::Exec(ExecId::ThreadIdx(0))],
            },
            value,
        }]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

/// Compile `source` with a `main` that calls the entry with `cfg = { 1.5f, 4 }` and `bias = 0.25f`; the printed result.
fn run(tag: &str, source: &str, by_address: bool) -> Option<String> {
    let Some(compiler) = cc::find_compiler() else {
        eprintln!("SKIP {tag}: no host C compiler");
        return None;
    };
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("struct_abi");
    std::fs::create_dir_all(&dir).unwrap();
    let (c, exe) = (dir.join(format!("{tag}.c")), dir.join(format!("{tag}.exe")));
    let cfg_arg = if by_address { "&cfg" } else { "cfg" };
    let main = format!(
        "#include <stdio.h>\nint main(void) {{\n  float out[1] = {{0}}; long long sh[1] = {{1}}, st[1] = {{1}};\n  {NAME}_p1 cfg; cfg.f0 = 1.5f; cfg.f1 = 4;\n  int rc = {NAME}(out, sh, st, 0, {cfg_arg}, 0.25f);\n  printf(\"%d %.9g\\n\", rc, out[0]);\n  return 0;\n}}\n"
    );
    std::fs::write(&c, format!("{source}\n{main}")).unwrap();
    compiler
        .compile(&c, &exe, true)
        .unwrap_or_else(|e| panic!("{tag}: {e}\n{source}"));
    let out = Command::new(&exe).output().unwrap();
    assert!(out.status.success(), "{tag}: the program crashed");
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[test]
fn a_struct_passed_by_value_computes_the_same_number() {
    let g = CpuC
        .lower_kernel_with(&kernel(), StructAbi::ByValue)
        .unwrap();
    assert!(g.source.contains(&format!("int {NAME}(")), "{}", g.source);
    assert!(g.source.contains(&format!("{NAME}_p1 p1")), "{}", g.source);
    assert!(!g.source.contains("const unpopped_cpu_kernel_sabi_p1*"));
    if let Some(got) = run("by_value", &g.source, false) {
        assert_eq!(got, "0 6.25");
    }
}

#[test]
fn a_struct_passed_by_address_computes_the_same_number() {
    let g = CpuC
        .lower_kernel_with(&kernel(), StructAbi::ByAddress)
        .unwrap();
    assert!(
        g.source.contains(&format!("const {NAME}_p1* p1")),
        "{}",
        g.source
    );
    if let Some(got) = run("by_address", &g.source, true) {
        assert_eq!(got, "0 6.25");
    }
    let block = g
        .interface()
        .and_then(|i| i.params_block.clone())
        .expect("a block");
    assert!(block.by_address);
}

#[test]
fn the_field_forwarding_is_observable() {
    // control: a seeded mutant of the forwarded field changes the number, so the check above can fail
    let g = CpuC
        .lower_kernel_with(&kernel(), StructAbi::ByValue)
        .unwrap();
    let mutant = g.source.replace("p1.f0", "p1.f1");
    assert_ne!(mutant, g.source, "the mutation applied");
    if let Some(got) = run("mutant", &mutant, false) {
        assert_ne!(got, "0 6.25");
    }
}

#[test]
fn flattened_is_lower_kernel_and_a_kernel_without_a_struct_is_unchanged() {
    let k = kernel();
    let flat = CpuC.lower_kernel_with(&k, StructAbi::Flattened).unwrap();
    assert_eq!(flat.source, CpuC.lower_kernel(&k).unwrap().source);
    let plain = KernelFn::new(
        "plain",
        F32,
        vec![Param::buffer("out", F32, BufferRole::Write, Some(1))],
        vec![],
        Block(vec![]),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(
        CpuC.lower_kernel_with(&plain, StructAbi::ByValue)
            .unwrap()
            .source,
        CpuC.lower_kernel(&plain).unwrap().source
    );
}
