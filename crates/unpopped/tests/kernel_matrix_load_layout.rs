// SPDX-License-Identifier: MIT OR Apache-2.0
//! An `ldmatrix`-aware tile copy: `Stmt::CopyAsync` stages tiles into a `Shared` array that carries a layout (and a swizzle), and
//! `Stmt::MatrixLoad` reads them back by logical index. Every lane must receive what it receives from a plain array, and a stage
//! that ignores the layout (it writes the physical bytes in row-major order) must hand the lanes different values.

use unpopped::exec::AllocLayout;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, CacheHint, KernelFn, Place, Stmt, Unroll, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::U32;

#[path = "support/matrix_load.rs"]
#[allow(dead_code)]
mod matrix_load;
use matrix_load::{H16, matrix_expected, matrix_input, matrix_load_kernel};

/// Column-major 8 x 8 tiles, then the same under a byte swizzle (period 128 bytes, one 64-element tile).
const LAYOUTS: [&str; 3] = [
    "(8,8,2):(8,1,64)",
    "swz(2,2,3)(128:1)",
    "swz(2,2,3)((8,8,2):(8,1,64))",
];

fn lane_row() -> ScalarExpr {
    ScalarExpr::Mul(
        Box::new(ScalarExpr::Exec(unpopped::exec::ExecId::ThreadIdx(0))),
        Box::new(ScalarExpr::ConstInt(8, U32)),
    )
}

/// The U8b kernel with its element-by-element stage replaced by one 8-element copy per supplying lane, into `layout`.
fn kernel(layout: &str, trans: bool) -> KernelFn {
    let mut k = matrix_load_kernel(2, trans, true);
    let Stmt::If { then, .. } = &mut k.body.0[0] else {
        panic!("the stage is the first statement")
    };
    then.0 = vec![
        Stmt::CopyAsync {
            dst: Place::Alloc {
                alloc: 0,
                index: lane_row(),
            },
            src: Place::Logical {
                buffer: 0,
                coords: vec![lane_row()],
            },
            elems: 8,
            valid: None,
            cache: CacheHint::Auto,
            l2_prefetch: None,
        },
        Stmt::AsyncCommit,
        Stmt::AsyncWait { pending: 0 },
    ];
    let layout: AllocLayout = layout.parse().expect("a layout");
    k.allocs[0] = k.allocs[0]
        .clone()
        .with_layout(layout)
        .with_align_bytes(128);
    k
}

fn run(k: &KernelFn) -> Vec<u16> {
    assert_eq!(check_kernel(k), Ok(()));
    let buf = |v: &[u16]| {
        KernelArg::Buffer(TypedBuffer::new(
            H16,
            vec![v.len() as i64],
            vec![1],
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ))
    };
    let mut args = [buf(&matrix_input(2)), buf(&[0; 32 * 8])];
    run_launch(k, &mut args).unwrap_or_else(|e| panic!("{e:?}"));
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Each supplying lane stores its row to the physical bytes of a row-major array, element by element.
fn raw_stage() -> Vec<Stmt> {
    let u = |v| ScalarExpr::ConstInt(v, U32);
    let add = |a, b| ScalarExpr::Add(Box::new(a), Box::new(b));
    let mul = |a, b| ScalarExpr::Mul(Box::new(a), Box::new(b));
    let element = || add(lane_row(), ScalarExpr::Local(1));
    vec![Stmt::For {
        unroll: Unroll::None,
        local: 1,
        start: u(0),
        end: u(8),
        step: u(1),
        body: Block(vec![
            Stmt::Load {
                local: 0,
                place: Place::Logical {
                    buffer: 0,
                    coords: vec![element()],
                },
            },
            Stmt::Store {
                place: Place::AllocRaw {
                    alloc: 0,
                    byte_offset: mul(element(), u(2)),
                    elem: H16,
                },
                value: ScalarExpr::Local(0),
            },
        ]),
    }]
}

#[test]
fn a_matrix_load_reads_copied_tiles_through_the_layout() {
    for layout in LAYOUTS {
        for trans in [false, true] {
            assert_eq!(
                run(&kernel(layout, trans)),
                matrix_expected(2, trans),
                "layout {layout}, trans {trans}"
            );
        }
    }
}

#[test]
fn a_stage_that_ignores_the_layout_loads_other_values() {
    for layout in LAYOUTS {
        let mut k = kernel(layout, false);
        let Stmt::If { then, .. } = &mut k.body.0[0] else {
            panic!("the stage is the first statement")
        };
        then.0 = raw_stage();
        assert_ne!(run(&k), matrix_expected(2, false), "layout {layout}");
    }
}
