// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Swizzled (Z-order) block rasterization** (union row CUTLASS 56): block `b` of a 16-block grid computes the GEMM
//! tile whose coordinates are the de-interleaved bits of `b`, and records which tile it took. The product and the visit
//! order are checked against plain Rust; wrong mappings fail by value.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{I32, U32};

/// Tiles per side, elements per tile side, the contraction.
const TILES: u32 = 4;
const T: u32 = 2;
const N: u32 = TILES * T;
const K: u32 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// The even and odd bits trade places.
    SwappedBits,
    /// The high bit of each coordinate is dropped.
    LowBitOnly,
}

fn c(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

fn div(a: ScalarExpr, b: u32) -> ScalarExpr {
    ScalarExpr::Div(Box::new(a), Box::new(c(b)))
}

/// Bit `i` of `x`.
fn bit(x: ScalarExpr, i: u32) -> ScalarExpr {
    let shifted = div(x, 1 << i);
    ScalarExpr::Sub(
        Box::new(shifted.clone()),
        Box::new(mul(div(shifted, 2), c(2))),
    )
}

/// The coordinate made of bits `first` and `first + 2` of the block index.
fn coordinate(first: u32, fault: Fault) -> ScalarExpr {
    let b = || ScalarExpr::Exec(ExecId::BlockIdx(0));
    let low = bit(b(), first);
    if fault == Fault::LowBitOnly {
        return low;
    }
    add(low, mul(bit(b(), first + 2), c(2)))
}

fn at(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

/// Add the product of contracted index `k` to local 2.
fn contract(k: u32) -> Vec<Stmt> {
    let mut body = Vec::new();
    let l = 3 + 2 * k;
    body.push(Stmt::Load {
        local: l,
        place: at(0, add(mul(ScalarExpr::Local(0), c(K)), c(k))),
    });
    body.push(Stmt::Load {
        local: l + 1,
        place: at(1, add(c(k * N), ScalarExpr::Local(1))),
    });
    body.push(Stmt::Assign {
        local: 2,
        value: add(
            ScalarExpr::Local(2),
            mul(ScalarExpr::Local(l), ScalarExpr::Local(l + 1)),
        ),
    });
    body
}

fn record_tile() -> Stmt {
    let t = || ScalarExpr::Exec(ExecId::ThreadIdx(0));
    // each thread records the tile of its block in its own slot
    let tile = add(
        mul(div(ScalarExpr::Local(0), T), c(TILES)),
        div(ScalarExpr::Local(1), T),
    );
    let slot = add(mul(ScalarExpr::Exec(ExecId::BlockIdx(0)), c(T * T)), t());
    Stmt::Store {
        place: at(3, slot),
        value: tile,
    }
}

fn wrap(body: Block) -> KernelFn {
    let mut locals: Vec<LocalDecl> = vec![LocalDecl::scalar(U32), LocalDecl::scalar(U32)];
    locals.extend((0..1 + 2 * K).map(|_| LocalDecl::scalar(I32)));
    let buffer = |name, elem, role| Param::buffer(name, elem, role, Some(1));
    KernelFn::new(
        "swizzled_raster",
        I32,
        vec![
            buffer("a", I32, BufferRole::Read),
            buffer("b", I32, BufferRole::Read),
            buffer("out", I32, BufferRole::ReadWrite),
            buffer("order", U32, BufferRole::ReadWrite),
        ],
        locals,
        body,
    )
    .with_launch(LaunchShape::new([T * T, 1, 1], [TILES * TILES, 1, 1]))
}

/// Locals: 0 the row, 1 the column, 2 the sum, then two per contracted index.
fn kernel(fault: Fault) -> KernelFn {
    let (m_bit, n_bit) = if fault == Fault::SwappedBits {
        (1, 0)
    } else {
        (0, 1)
    };
    let t = || ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let in_row = div(t(), T);
    let in_col = ScalarExpr::Sub(Box::new(t()), Box::new(mul(in_row.clone(), c(T))));
    let row = add(mul(coordinate(m_bit, fault), c(T)), in_row);
    let col = add(mul(coordinate(n_bit, fault), c(T)), in_col);
    let mut body = vec![
        Stmt::Let {
            local: 0,
            init: row,
        },
        Stmt::Let {
            local: 1,
            init: col,
        },
        Stmt::Let {
            local: 2,
            init: ScalarExpr::ConstInt(0, I32),
        },
    ];
    body.extend((0..K).flat_map(contract));
    body.push(Stmt::Store {
        place: at(
            2,
            add(mul(ScalarExpr::Local(0), c(N)), ScalarExpr::Local(1)),
        ),
        value: ScalarExpr::Local(2),
    });
    body.push(record_tile());
    wrap(Block(body))
}

/// The product and the tile each block took.
fn run(fault: Fault) -> Option<(Vec<f64>, Vec<f64>)> {
    let k = kernel(fault);
    assert_eq!(check_kernel(&k), Ok(()), "{fault:?}");
    let (a, b) = operands();
    let buffer = |v: &[i32]| KernelArg::Buffer(TypedBuffer::from_i32(&[v.len() as i64], v));
    let mut args = [
        buffer(&a),
        buffer(&b),
        buffer(&[0; 64]),
        KernelArg::Buffer(TypedBuffer::new(U32, vec![64], vec![1], vec![0; 256])),
    ];
    run_launch(&k, &mut args).ok()?;
    let [_, _, KernelArg::Buffer(out), KernelArg::Buffer(order)] = &args else {
        unreachable!("buffers")
    };
    let per_block = order.to_f64_vec().chunks(4).map(|c| c[0]).collect();
    Some((out.to_f64_vec(), per_block))
}

fn operands() -> (Vec<i32>, Vec<i32>) {
    let a = (0..N * K).map(|i| (i * 7 % 13) as i32 - 6).collect();
    let b = (0..K * N).map(|i| (i * 5 % 11) as i32 - 4).collect();
    (a, b)
}

fn product() -> Vec<f64> {
    let (a, b) = operands();
    (0..N * N)
        .map(|e| {
            let sum: i32 = (0..K)
                .map(|k| a[(e / N * K + k) as usize] * b[(k * N + e % N) as usize])
                .sum();
            f64::from(sum)
        })
        .collect()
}

/// The Z-order curve over the 4 x 4 tile grid, as `row * 4 + column`.
const Z: [u8; 16] = [0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15];

#[test]
fn blocks_visit_the_tiles_in_swizzled_order_and_give_the_product() {
    // bit 0 of the block index is the low row bit, bit 1 the low column bit
    let (out, order) = run(Fault::None).expect("runs");
    assert_eq!(out, product());
    assert_eq!(order, Z.map(f64::from).to_vec());
}

#[test]
fn a_wrong_mapping_is_visible() {
    let want = Z.map(f64::from).to_vec();
    let (_, swapped) = run(Fault::SwappedBits).expect("runs");
    assert_ne!(
        swapped, want,
        "every tile is still covered, in another order"
    );
    // the low-bit mapping sends four blocks to each of four tiles: a race, or a product with holes
    if let Some((out, _)) = run(Fault::LowBitOnly) {
        assert_ne!(out, product());
    }
}
