// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The serial C of a struct parameter agrees with the interpreter** (ROADMAP U23). A `ParamKind::Struct` is passed
//! flattened, one C argument per field in declaration order, in the struct's position. The fields have different types and
//! different values, and a scalar parameter follows the struct, so a swapped, dropped or shifted argument changes the output.

use unpopped::backend::Backend;
use unpopped::exec::{AllocDecl, ExecId, Extent, GridDim, LaunchShape, MemorySpace};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, Param, Place, Stmt, StructField,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::run_module;
use unpopped_cpu_c::{CpuC, lower_module};
use unpopped_vocab::ElementKind;

#[path = "support/cc.rs"]
mod cc;
#[expect(
    dead_code,
    reason = "the shared driver; this file uses the part that runs a launched kernel"
)]
#[path = "support/kernel_run.rs"]
mod kernel_run;
#[path = "support/launch_run.rs"]
mod launch_run;
use launch_run::agree_launch;

const F32: ElementKind = ElementKind::F32;
const I32: ElementKind = ElementKind::I32;
const U32: ElementKind = ElementKind::U32;
const SCALE: u32 = 0;
const COUNT: u32 = 1;
const BIAS: u32 = 2;
const LOADED: u32 = 3;
const OUT: usize = 8;

fn buf(v: &[f32]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::from_f32(&[v.len() as i64], v))
}

/// The output, the struct, then the scalar that must not be shifted by the struct.
fn params() -> Vec<Param> {
    vec![
        Param::buffer("out", F32, BufferRole::Write, Some(1)),
        Param::structure(
            "cfg",
            vec![
                StructField::new("s", F32, SCALE),
                StructField::new("n", I32, COUNT),
            ],
        ),
        Param::scalar("bias", F32, BIAS),
    ]
}

/// `tmp[i] = cfg.s * i + bias`, loaded back and stored out.
fn body() -> Block {
    let block = ScalarExpr::Exec(ExecId::BlockIdx(0));
    let value = ScalarExpr::Add(
        Box::new(ScalarExpr::Mul(
            Box::new(ScalarExpr::Local(SCALE)),
            Box::new(ScalarExpr::Cast(
                Box::new(block.clone()),
                CastSpec {
                    to: F32,
                    round: RoundMode::NearestEven,
                    sat: Saturation::Wrap,
                },
            )),
        )),
        Box::new(ScalarExpr::Local(BIAS)),
    );
    Block(vec![
        Stmt::Store {
            place: Place::Alloc {
                alloc: 0,
                index: block.clone(),
            },
            value,
        },
        Stmt::Load {
            local: LOADED,
            place: Place::Alloc {
                alloc: 0,
                index: block.clone(),
            },
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![block],
            },
            value: ScalarExpr::Local(LOADED),
        },
    ])
}

/// One block per `cfg.n`; `tmp[i] = cfg.s * i + bias` goes through a `Shared` array of `cfg.n` elements, then out.
fn kernel() -> KernelFn {
    KernelFn::new(
        "cfgd",
        F32,
        params(),
        vec![
            LocalDecl::scalar(F32),
            LocalDecl::scalar(I32),
            LocalDecl::scalar(F32),
            LocalDecl::scalar(F32),
        ],
        body(),
    )
    .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_grid_dims([
        GridDim::Param(COUNT),
        GridDim::Static(1),
        GridDim::Static(1),
    ]))
    .with_allocs(vec![AllocDecl::new(
        "tmp",
        MemorySpace::Shared,
        F32,
        Extent::Static(OUT as u32),
    )])
}

fn args(s: f32, n: i128, bias: f32) -> Vec<KernelArg> {
    vec![
        buf(&[-1.0; OUT]),
        KernelArg::Struct(vec![KernelArg::Float(s.into()), KernelArg::Int(n)]),
        KernelArg::Float(bias.into()),
    ]
}

#[test]
fn the_c_struct_parameter_agrees_with_the_interpreter() {
    let k = kernel();
    CpuC.lower_kernel(&k).expect("a struct parameter lowers");
    for (s, n, bias) in [(2.0, 5, 100.0), (0.5, 8, -3.0), (7.0, 1, 0.25)] {
        agree_launch(&format!("struct s={s} n={n}"), &k, args(s, n, bias));
    }
}

#[test]
fn the_fields_are_flattened_in_declaration_order() {
    let src = CpuC.lower_kernel(&kernel()).expect("lowers").source;
    let at = |needle: &str| {
        src.find(needle)
            .unwrap_or_else(|| panic!("no `{needle}` in {src}"))
    };
    assert!(at("float p1_0") < at("int p1_1"));
    assert!(at("int p1_1") < at("float p2"));
}

/// The same program with `tmp` sized by `cfg.n` (a dynamic extent, no grid from arguments): two blocks of one thread.
fn dynamic_kernel() -> KernelFn {
    let mut k = kernel();
    k.launch = Some(LaunchShape::new([1, 1, 1], [2, 1, 1]));
    k.allocs[0] = AllocDecl::new("tmp", MemorySpace::Shared, F32, Extent::Param(COUNT));
    k
}

#[test]
fn a_struct_field_sizes_a_dynamic_allocation_in_c() {
    let k = dynamic_kernel();
    agree_launch("struct dyn extent", &k, args(3.0, 4, 10.0));
}

/// `put(out, cfg { a, b })` stores `a * 10 + b`; `main` passes the constants 2 and 3.
fn module() -> Module {
    let out = || Param::buffer("x", F32, BufferRole::ReadWrite, Some(1));
    let at0 = Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    };
    let call = Stmt::Call {
        callee: 1,
        args: vec![
            CallArg::Buffer(0),
            CallArg::Struct(vec![ScalarExpr::Const(2.0), ScalarExpr::Const(3.0)]),
        ],
        result: None,
    };
    let put = KernelFn::new(
        "put",
        F32,
        vec![
            out(),
            Param::structure(
                "cfg",
                vec![StructField::new("a", F32, 0), StructField::new("b", F32, 1)],
            ),
        ],
        vec![LocalDecl::scalar(F32), LocalDecl::scalar(F32)],
        Block(vec![Stmt::Store {
            place: at0,
            value: ScalarExpr::Add(
                Box::new(ScalarExpr::Mul(
                    Box::new(ScalarExpr::Local(0)),
                    Box::new(ScalarExpr::Const(10.0)),
                )),
                Box::new(ScalarExpr::Local(1)),
            ),
        }]),
    );
    let main = KernelFn::new("main", F32, vec![out()], vec![], Block(vec![call]));
    Module::new(vec![main, put])
}

#[test]
fn a_struct_call_argument_lowers_and_runs_in_c() {
    let m = module();
    let g = lower_module(&m, 0).expect("a struct call argument lowers");
    let args = vec![buf(&[0.0])];
    let mut want = args.clone();
    run_module(&m, 0, &mut want).expect("runs");
    let Some(c) = kernel_run::run_generated("struct_call", &m.fns[0], &g, &args, |s| s) else {
        return;
    };
    assert_eq!(c.status, 0);
    assert_eq!(
        c.outs[0],
        23.0_f32.to_le_bytes(),
        "the field order reaches the callee"
    );
    let KernelArg::Buffer(b) = &want[0] else {
        unreachable!("a buffer")
    };
    assert_eq!(c.outs[0], b.bytes);
}

#[test]
fn swapping_the_flattened_arguments_changes_the_output() {
    let k = kernel();
    let a = args(2.0, 5, 100.0);
    let Some(good) = kernel_run::run_c("struct_good", &k, &a) else {
        return;
    };
    let bad = kernel_run::run_c_mutated("struct_mutant", &k, &a, |src| {
        let m = src.replace("(float)p1_0;", "(float)p2;");
        assert_ne!(m, src, "the mutation applied");
        m
    })
    .expect("a compiler was found for the control");
    assert_eq!(bad.status, 0);
    assert_ne!(good.outs, bad.outs);
}
