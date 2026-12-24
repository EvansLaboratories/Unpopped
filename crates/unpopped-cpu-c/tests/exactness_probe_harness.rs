// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The portable-C emitter's harness for the shared subnormal probes** (ROADMAP U59): each probe set is lifted to a
//! kernel, lowered by `CpuC`, compiled by the host's C compiler and run, and the verdict goes into an
//! `ExactnessLedger` as a kernel-layer record. The interpreter runs the same kernels first, so a kernel that does not
//! express its probes fails there and is never recorded as a device flush.
//!
//! The flushing control is the same C with the x86 flush-to-zero and denormals-are-zero bits set, so it needs x86_64.
//! `Flushes` is the ledger's word for any mismatch: a compiler that fused `a * b + c` across the two statements (GCC's
//! GNU default on a target with FMA, such as aarch64) would be recorded the same way, and the recording test fails.
//! Set `UNPOPPED_EXACTNESS_OUT` to a path to append the records as JSONL.

use std::io::Write as _;
use std::process::Command;

use unpopped::backend::{Backend, GeneratedKernel};
use unpopped::exactness::probe::{Expected, ProbeOp, SubnormalProbe, subnormal_probes};
use unpopped::exactness::{
    Coverage, DeviceStamp, ExactnessLedger, ExactnessRecord, ExactnessVerdict, Requirement,
    Withheld,
};
use unpopped::ir::{Expr, OpDef, ScalarExpr, input};
use unpopped::kernel::{KernelFn, LocalDecl, Stmt};
use unpopped::kernel_lift::lift_elementwise_opdef;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::{ElementKind, HwStamp, TargetId};

#[path = "support/cc.rs"]
mod cc;
#[path = "support/kernel_run.rs"]
#[allow(dead_code, reason = "shared helpers: each test file uses a subset")]
mod kernel_run;
use kernel_run::{run_generated, width};

const DTYPES: [ElementKind; 3] = [ElementKind::F32, ElementKind::F16, ElementKind::Bf16];
const OPS: [ProbeOp; 4] = [ProbeOp::Mul, ProbeOp::Add, ProbeOp::MulAdd, ProbeOp::Fma];

/// One dtype and operation: the probes, and the kernel that runs them all.
struct Case {
    dtype: ElementKind,
    probes: Vec<SubnormalProbe>,
    kernel: KernelFn,
    tag: String,
}

fn body(op: ProbeOp) -> ScalarExpr {
    let x = |i| Box::new(input(i).0);
    match op {
        ProbeOp::Mul => ScalarExpr::Mul(x(0), x(1)),
        ProbeOp::Add => ScalarExpr::Add(x(0), x(1)),
        ProbeOp::MulAdd => ScalarExpr::Add(Box::new(ScalarExpr::Mul(x(0), x(1))), x(2)),
        ProbeOp::Fma => ScalarExpr::Fma(x(0), x(1), x(2)),
        other => panic!("no kernel for {other:?}"),
    }
}

fn arity(op: ProbeOp) -> u8 {
    match op {
        ProbeOp::Mul | ProbeOp::Add => 2,
        _ => 3,
    }
}

fn case(dtype: ElementKind, op: ProbeOp) -> Case {
    let probes: Vec<_> = subnormal_probes(dtype)
        .expect("a probed dtype")
        .into_iter()
        .filter(|p| p.op == op)
        .collect();
    assert!(!probes.is_empty(), "{dtype:?} {op:?} has no probe");
    let tag = format!("probe_{dtype:?}_{op:?}").to_lowercase();
    let def = OpDef::elementwise(&tag, arity(op), &[dtype], Expr(body(op)));
    let mut kernel = lift_elementwise_opdef(&def, dtype, 1).expect("the probe kernel lifts");
    if op == ProbeOp::MulAdd {
        split_product(&mut kernel, dtype);
    }
    Case {
        dtype,
        probes,
        kernel,
        tag,
    }
}

/// Give the product of `a * b + c` its own local, so it rounds before the add: an expression left whole rounds once in
/// the interpreter (spec section 7.1), and the probe means two rounded operations.
fn split_product(kernel: &mut KernelFn, dtype: ElementKind) {
    let product = u32::try_from(kernel.locals.len()).unwrap();
    kernel.locals.push(LocalDecl::scalar(dtype));
    let Some(Stmt::For { body, .. }) = kernel.body.0.first_mut() else {
        panic!("a rank-1 lift is one loop");
    };
    let Some(Stmt::Store { place, value }) = body.0.pop() else {
        panic!("the loop ends in the store");
    };
    let ScalarExpr::Add(mul, c) = value else {
        panic!("the stored value is the sum");
    };
    body.0.push(Stmt::Let {
        local: product,
        init: *mul,
    });
    body.0.push(Stmt::Store {
        place,
        value: ScalarExpr::Add(Box::new(ScalarExpr::Local(product)), c),
    });
}

/// One input buffer per operand, a zeroed output, and the extent.
fn args(c: &Case) -> Vec<KernelArg> {
    let n = c.probes.len() as i64;
    let w = width(c.dtype);
    let buffer =
        |bytes: Vec<u8>| KernelArg::Buffer(TypedBuffer::new(c.dtype, vec![n], vec![1], bytes));
    let mut a: Vec<KernelArg> = (0..c.probes[0].operands.len())
        .map(|i| {
            let le = c
                .probes
                .iter()
                .flat_map(|p| p.operands[i].to_le_bytes().into_iter().take(w));
            buffer(le.collect())
        })
        .collect();
    a.push(buffer(vec![0; n as usize * w]));
    a.push(KernelArg::Int(i128::from(n)));
    a
}

fn is_nan(dtype: ElementKind, bits: u64) -> bool {
    let (inf, mantissa) = match dtype {
        ElementKind::F32 => (0x7f80_0000, 0x007f_ffff),
        ElementKind::F16 => (0x7c00, 0x03ff),
        _ => (0x7f80, 0x007f),
    };
    bits & inf == inf && bits & mantissa != 0
}

/// The probes whose output in `out` is not what a subnormal-preserving device gives.
fn mismatches<'a>(c: &'a Case, out: &[u8]) -> Vec<&'a SubnormalProbe> {
    let w = width(c.dtype);
    assert_eq!(out.len(), c.probes.len() * w, "{}: output length", c.tag);
    c.probes
        .iter()
        .zip(out.chunks(w))
        .filter(|(p, chunk)| {
            let mut le = [0; 8];
            le[..w].copy_from_slice(chunk);
            let got = u64::from_le_bytes(le);
            match p.expected {
                Expected::Bits(b) => got != b,
                Expected::Nan => !is_nan(c.dtype, got),
                other => panic!("no agreement rule for {other:?}"),
            }
        })
        .map(|(p, _)| p)
        .collect()
}

/// The interpreter keeps subnormals, so it must match every probe.
fn check_oracle(c: &Case) {
    let mut a = args(c);
    run_kernel(&c.kernel, &mut a).unwrap_or_else(|e| panic!("{}: {e:?}", c.tag));
    let KernelArg::Buffer(out) = &a[c.probes[0].operands.len()] else {
        panic!("the output is a buffer");
    };
    let bad = mismatches(c, &out.bytes);
    assert!(
        bad.is_empty(),
        "{}: the interpreter differs: {bad:?}",
        c.tag
    );
}

/// The emitted C with flush-to-zero and denormals-are-zero set on entry.
fn flushing(source: String, entry: &str) -> String {
    let at = source
        .find(&format!("{entry}("))
        .expect("the entry function");
    let open = at + source[at..].find('{').expect("the entry body") + 1;
    format!(
        "#include <xmmintrin.h>\n{}\n  _mm_setcsr(_mm_getcsr() | 0x8040u);\n{}",
        &source[..open],
        &source[open..]
    )
}

/// Run the case's C and say what it concluded. A control that moves is a harness fault, not a flush.
fn measure(c: &Case, g: &GeneratedKernel, flush: bool) -> Option<ExactnessVerdict> {
    let tag = format!("{}{}", c.tag, if flush { "_ftz" } else { "" });
    let ran = run_generated(&tag, &c.kernel, g, &args(c), |src| {
        if flush { flushing(src, &g.name) } else { src }
    })?;
    assert_eq!(ran.status, 0, "{tag}: status");
    let bad = mismatches(c, &ran.outs[0]);
    let control = bad.iter().find(|p| p.name.starts_with("control"));
    assert!(control.is_none(), "{tag}: a control differs: {control:?}");
    Some(if bad.is_empty() {
        ExactnessVerdict::Exact
    } else {
        ExactnessVerdict::Flushes
    })
}

/// The host compiler's own version string, from a program it compiles.
///
/// Computed once per process: the tests run in parallel, and two of them rewriting and running the
/// same `version.exe` raced into "Text file busy" (ETXTBSY) on Linux.
fn compiler_version() -> Option<String> {
    static VERSION: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    VERSION.get_or_init(compiler_version_uncached).clone()
}

fn compiler_version_uncached() -> Option<String> {
    let compiler = cc::find_compiler()?;
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("probe_harness");
    std::fs::create_dir_all(&dir).unwrap();
    let (src, exe) = (dir.join("version.c"), dir.join("version.exe"));
    std::fs::write(
        &src,
        "#include <stdio.h>\nint main(void) {\n#ifdef __VERSION__\n  puts(__VERSION__);\n\
         #else\n  printf(\"msvc %d\\n\", _MSC_FULL_VER);\n#endif\n  return 0;\n}\n",
    )
    .unwrap();
    compiler.compile(&src, &exe, true).unwrap();
    let out = Command::new(&exe).output().unwrap();
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn stamp(compiler: &str, args: &[&str]) -> DeviceStamp {
    DeviceStamp::new(
        HwStamp {
            target: TargetId::parse("cpu:c99").expect("a valid token"),
            device_name: std::env::consts::ARCH.into(),
            runtime_version: std::env::consts::OS.into(),
            captured_unix_s: 0,
        },
        "none",
        compiler,
        args.iter().map(|s| (*s).to_string()).collect(),
    )
}

/// Measure one case, record it, and check what the ledger then admits.
fn record(c: &Case, st: &DeviceStamp, flush: bool) -> Option<ExactnessRecord> {
    let g = CpuC
        .lower_kernel(&c.kernel)
        .expect("cpu-c lowers the probe kernel");
    let verdict = measure(c, &g, flush)?;
    let hash = format!("revision:{:016x}", g.revision_hash());
    let rec = ExactnessRecord::for_kernel(
        st.clone(),
        &c.kernel,
        c.dtype,
        verdict,
        hash.clone(),
        concat!("unpopped-cpu-c ", env!("CARGO_PKG_VERSION")),
        Coverage::sampled(c.probes.len() as u64, None),
    );
    let mut ledger = ExactnessLedger::new();
    ledger.push(rec.clone());
    let got = ledger.admit_kernel(st, &hash, &c.kernel, c.dtype, Requirement::Exact);
    let why = match verdict {
        ExactnessVerdict::Exact => Withheld::SampledOnly,
        _ => Withheld::Flushes,
    };
    assert_eq!(got.withheld(), Some(why), "{}: {got:?}", c.tag);
    Some(rec)
}

/// Append `records` to the file `UNPOPPED_EXACTNESS_OUT` names, if it is set.
fn export(records: Vec<ExactnessRecord>) {
    let Some(path) = std::env::var_os("UNPOPPED_EXACTNESS_OUT") else {
        return;
    };
    let mut ledger = ExactnessLedger::new();
    records.into_iter().for_each(|r| ledger.push(r));
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .expect("the export file opens");
    file.write_all(ledger.to_jsonl().as_bytes()).unwrap();
}

#[test]
fn the_probe_kernels_keep_subnormals_in_the_interpreter() {
    for dtype in DTYPES {
        for op in OPS {
            check_oracle(&case(dtype, op));
        }
    }
}

#[test]
fn the_host_compiled_c_keeps_subnormals_and_is_recorded() {
    let Some(compiler) = compiler_version() else {
        eprintln!("SKIP: no host C compiler");
        return;
    };
    let st = stamp(&compiler, &["optimize"]);
    let mut records = Vec::new();
    for dtype in DTYPES {
        for op in OPS {
            let c = case(dtype, op);
            let rec = record(&c, &st, false).expect("a compiler was found");
            assert_eq!(rec.verdict, ExactnessVerdict::Exact, "{}", c.tag);
            records.push(rec);
        }
    }
    export(records);
}

/// The control: the harness must be able to conclude `Flushes`. `F32` and `Bf16` compute on `float` subnormals and
/// flush; `F16` subnormals are normal `float` values, so they survive the same setting.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_flushing_build_is_recorded_as_flushes() {
    let Some(compiler) = compiler_version() else {
        return;
    };
    let st = stamp(&compiler, &["optimize", "ftz+daz"]);
    for dtype in DTYPES {
        let flushed = OPS
            .iter()
            .filter(|&&op| {
                let rec = record(&case(dtype, op), &st, true).expect("a compiler was found");
                rec.verdict == ExactnessVerdict::Flushes
            })
            .count();
        if dtype == ElementKind::F16 {
            assert_eq!(flushed, 0, "{dtype:?}");
        } else {
            assert!(flushed >= 3, "{dtype:?}: {flushed} of 4 flushed");
        }
    }
}
