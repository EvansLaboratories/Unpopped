// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`U64` literals above `i64::MAX`** (ROADMAP U1): checked, run by the interpreter, spelled by `unpopped-cpu-c`; a value outside the type's range is still refused.

#[path = "support/cc.rs"]
mod cc;
#[path = "support/kernel_run.rs"]
#[allow(dead_code, reason = "shared helpers: each test file uses a subset")]
mod kernel_run;

use unpopped::backend::Backend;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped_cpu_c::CpuC;
use unpopped_vocab::ElementKind::{I32, U64};

const VALUES: [u64; 4] = [u64::MAX, i64::MAX as u64 + 1, i64::MAX as u64, 0];

fn store(i: i128, value: i128) -> Stmt {
    Stmt::Store {
        place: Place::Logical {
            buffer: 0,
            coords: vec![ScalarExpr::ConstInt(i, I32)],
        },
        value: ScalarExpr::ConstInt(value, U64),
    }
}

fn kernel(values: &[i128]) -> KernelFn {
    let body = (0..).zip(values).map(|(i, &v)| store(i, v)).collect();
    KernelFn::new(
        "lit",
        U64,
        vec![Param::buffer("out", U64, BufferRole::ReadWrite, Some(1))],
        vec![],
        Block(body),
    )
}

fn literals() -> KernelFn {
    kernel(&VALUES.map(i128::from))
}

fn args() -> Vec<KernelArg> {
    vec![KernelArg::Buffer(TypedBuffer::from_u64(&[4], &[7; 4]))]
}

#[test]
fn the_interpreter_stores_the_exact_value() {
    let mut a = args();
    assert_eq!(check_kernel(&literals()), Ok(()));
    run_kernel(&literals(), &mut a).expect("runs");
    let KernelArg::Buffer(out) = &a[0] else {
        unreachable!("a buffer")
    };
    let want: Vec<u8> = VALUES.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(out.bytes, want);
}

#[test]
fn the_c_agrees_with_the_interpreter() {
    let c = CpuC.lower_kernel(&literals()).expect("lowers").source;
    assert!(c.contains("18446744073709551615ULL"), "{c}");
    kernel_run::agree("u64_literals", &literals(), args());
}

#[test]
fn a_value_outside_u64_is_refused() {
    for v in [i128::from(u64::MAX) + 1, -1] {
        assert!(check_kernel(&kernel(&[v])).is_err(), "{v}");
    }
}
