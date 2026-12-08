// SPDX-License-Identifier: MIT OR Apache-2.0
//! **An interpreter megakernel** (union row ThunderKittens 43): one kernel reads a program from a buffer and
//! dispatches each instruction at run time, every thread keeping one register of its own. Two programs through the
//! same kernel give the results a plain Rust interpreter gives.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::I32;

const THREADS: i32 = 4;
const STEPS: i32 = 5;
/// Opcodes: `reg = a[arg + t]`, `reg += a[arg + t]`, `reg *= a[arg + t]`, `out[arg + t] = reg`.
const LOAD: i32 = 0;
const ADD: i32 = 1;
const MUL: i32 = 2;
const STORE: i32 = 3;

fn c(v: i32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn l(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn when(opcode: i32, then: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpEq, Box::new(l(2)), Box::new(c(opcode))),
        then: Block(then),
        els: Block(vec![]),
    }
}

fn assign(local: u32, value: ScalarExpr) -> Stmt {
    Stmt::Assign { local, value }
}

/// Fetch one instruction and run it.
fn dispatch(mul_op: i32) -> Vec<Stmt> {
    let fetch = |local, field| Stmt::Load {
        local,
        place: at(
            0,
            add(ScalarExpr::Mul(Box::new(l(1)), Box::new(c(2))), c(field)),
        ),
    };
    let operand = Stmt::Load {
        local: 4,
        place: at(1, l(3)),
    };
    vec![
        fetch(2, 0),
        fetch(3, 1),
        assign(3, add(l(3), l(5))),
        operand,
        when(LOAD, vec![assign(0, l(4))]),
        when(ADD, vec![assign(0, add(l(0), l(4)))]),
        when(
            mul_op,
            vec![assign(0, ScalarExpr::Mul(Box::new(l(0)), Box::new(l(4))))],
        ),
        when(
            STORE,
            vec![Stmt::Store {
                place: at(2, l(3)),
                value: l(0),
            }],
        ),
    ]
}

fn wrap(body: Block) -> KernelFn {
    let buffer = |name, role| Param::buffer(name, I32, role, Some(1));
    KernelFn::new(
        "interpreter",
        I32,
        vec![
            buffer("program", BufferRole::Read),
            buffer("a", BufferRole::Read),
            buffer("out", BufferRole::ReadWrite),
        ],
        (0..6).map(|_| LocalDecl::scalar(I32)).collect(),
        body,
    )
    .with_launch(LaunchShape::new([THREADS as u32, 1, 1], [1, 1, 1]))
}

/// Locals: 0 the register, 1 the program counter, 2 the opcode, 3 the address, 4 the operand, 5 the thread.
/// `mul_op` is the opcode that multiplies (the mutant moves it).
fn kernel(mul_op: i32) -> KernelFn {
    let thread = ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        unpopped::ir::CastSpec {
            to: I32,
            round: unpopped::ir::RoundMode::NearestEven,
            sat: unpopped::ir::Saturation::Wrap,
        },
    );
    let body = vec![
        Stmt::Let {
            local: 0,
            init: c(0),
        },
        Stmt::Let {
            local: 5,
            init: thread,
        },
        Stmt::For {
            unroll: Unroll::None,
            local: 1,
            start: c(0),
            end: c(STEPS),
            step: c(1),
            body: Block(dispatch(mul_op)),
        },
    ];
    wrap(Block(body))
}

fn data() -> Vec<i32> {
    (0..12).map(|i| i * 3 % 11 + 2).collect()
}

fn reference(program: &[[i32; 2]]) -> Vec<f64> {
    let a = data();
    let mut out = vec![0; 12];
    for t in 0..THREADS {
        let mut reg = 0;
        for &[op, arg] in program {
            let at = (arg + t) as usize;
            match op {
                LOAD => reg = a[at],
                ADD => reg += a[at],
                MUL => reg *= a[at],
                _ => out[at] = reg,
            }
        }
    }
    out.into_iter().map(f64::from).collect()
}

fn run(mul_op: i32, program: &[[i32; 2]]) -> Vec<f64> {
    let k = kernel(mul_op);
    assert_eq!(check_kernel(&k), Ok(()));
    let buffer = |v: &[i32]| KernelArg::Buffer(TypedBuffer::from_i32(&[v.len() as i64], v));
    let mut args = [
        buffer(program.as_flattened()),
        buffer(&data()),
        buffer(&[0; 12]),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!("a buffer")
    };
    out.to_f64_vec()
}

const PROGRAMS: [[[i32; 2]; STEPS as usize]; 2] = [
    [[LOAD, 0], [MUL, 4], [ADD, 8], [STORE, 0], [STORE, 8]],
    [[LOAD, 8], [ADD, 4], [STORE, 4], [MUL, 0], [STORE, 0]],
];

#[test]
fn one_kernel_runs_both_programs() {
    for p in &PROGRAMS {
        assert_eq!(run(MUL, p), reference(p), "{p:?}");
    }
}

#[test]
fn a_dispatch_that_misses_an_opcode_gives_wrong_values() {
    for p in &PROGRAMS {
        assert_ne!(run(STEPS, p), reference(p), "{p:?}");
    }
}
