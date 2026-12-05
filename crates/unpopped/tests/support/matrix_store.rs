// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `Stmt::MatrixStore` conformance kernel of ROADMAP U8b slice 2 (`docs/options-u8-copy-atoms.md` S2), shared by the
//! oracle test (`kernel_matrix_store.rs`) and the C test (`unpopped-cpu-c/tests/kernel_matrix_store_emit_agrees.rs`, which
//! keeps a copy: change both). Every lane loads its fragment (`2 * count` elements) from `frag_in[lane * 8 ..]`, the warp
//! stores the tiles into `Shared` with `stmatrix` semantics, and the tiles are copied out, so the output shows exactly
//! which lane's element landed in each tile cell.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

/// The element type: 16 bits moved as bits; `F16` because the serial C spells no 16-bit integer compute type.
pub(crate) const H16: ElementKind = ElementKind::F16;
const U32: ElementKind = ElementKind::U32;

fn u(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}
fn local(i: u32) -> ScalarExpr {
    ScalarExpr::Local(i)
}
fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}
fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}
fn lane() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}
fn buf(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}
fn alloc(alloc: u32, index: ScalarExpr) -> Place {
    Place::Alloc { alloc, index }
}
fn counted(var: u32, end: i64, body: Vec<Stmt>) -> Stmt {
    Stmt::For {
        unroll: unpopped::kernel::Unroll::None,
        local: var,
        start: u(0),
        end: u(end),
        step: u(1),
        body: Block(body),
    }
}

/// Params: 0 `frag_in` `[32 * 8]` read, 1 `out` `[count * 64]` read-write. Allocs: 0 `tiles` Shared `[count * 64]`, 1 `frag`
/// Private `[2 * count]`. Locals: 0 `x`, 1 `j`, 2 `i`. Without `barrier` each lane copies out the mirrored cell
/// (`64 * count - 1 - i`) with no barrier after the store, so it reads what another lane just wrote: a data race.
pub(crate) fn matrix_store_kernel(count: u32, trans: bool, barrier: bool) -> KernelFn {
    let mut body = vec![load_fragment(count)];
    body.push(Stmt::MatrixStore {
        count,
        trans,
        dst: alloc(0, mul(lane(), u(8))),
        src: 1,
    });
    if barrier {
        body.push(Stmt::barrier(unpopped::exec::Scope::Block));
    }
    body.push(copy_out(count, barrier));
    let mut k = KernelFn::new(
        "matrix_store",
        ElementKind::F32,
        vec![
            Param::buffer("frag_in", H16, BufferRole::Read, Some(1)),
            Param::buffer("out", H16, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::scalar(H16),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(body),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        AllocDecl::new(
            "tiles",
            MemorySpace::Shared,
            H16,
            Extent::Static(64 * count),
        ),
        AllocDecl::new("frag", MemorySpace::Private, H16, Extent::Static(2 * count)),
    ];
    k
}

/// Every lane reads its `2 * count` fragment elements from `frag_in[lane * 8 ..]`.
fn load_fragment(count: u32) -> Stmt {
    counted(
        2,
        i64::from(2 * count),
        vec![
            Stmt::Load {
                local: 0,
                place: buf(0, add(mul(lane(), u(8)), local(2))),
            },
            Stmt::Store {
                place: alloc(1, local(2)),
                value: local(0),
            },
        ],
    )
}

/// Lane `l` copies cells `l`, `l + 32`, ... of `tiles` to `out` (the mirrored cell when `barrier` is false).
fn copy_out(count: u32, barrier: bool) -> Stmt {
    let cell = add(lane(), mul(local(1), u(32)));
    let from = if barrier {
        cell.clone()
    } else {
        ScalarExpr::Sub(
            Box::new(u(i64::from(64 * count) - 1)),
            Box::new(cell.clone()),
        )
    };
    counted(
        1,
        i64::from(2 * count),
        vec![
            Stmt::Load {
                local: 0,
                place: alloc(0, from),
            },
            Stmt::Store {
                place: buf(1, cell),
                value: local(0),
            },
        ],
    )
}

/// Lane `l`'s fragment input: element `i` of lane `l` is `1 + l * 8 + i`, so every element is distinct and non-zero.
pub(crate) fn fragment_input() -> Vec<u16> {
    (0..32 * 8).map(|i| i as u16 + 1).collect()
}

/// What the tiles must hold, written from the PTX ISA's description: tile `t` row `r` column `c` is, without `trans`,
/// element `2 t + c % 2` of lane `4 r + c / 2`; transposed, element `2 t + r % 2` of lane `r / 2 + 4 c`. As `out[t * 64 + r * 8 + c]`.
pub(crate) fn tiles_expected(count: u32, trans: bool) -> Vec<u16> {
    let input = fragment_input();
    let mut out = vec![0u16; 64 * count as usize];
    for t in 0..count as usize {
        for r in 0..8usize {
            for c in 0..8usize {
                let (l, e) = if trans {
                    (r / 2 + 4 * c, r % 2)
                } else {
                    (4 * r + c / 2, c % 2)
                };
                out[t * 64 + r * 8 + c] = input[l * 8 + 2 * t + e];
            }
        }
    }
    out
}

/// The 8-bit element type, moved as bits.
pub(crate) const H8: ElementKind = ElementKind::U8;

/// The 8-bit store (`stmatrix.m16n8.trans.b8`): every lane loads `4 * count` elements from `frag_in[lane * 16 ..]`, the
/// lanes below `8 * count` name 16-element lines of `Shared`, and the tiles are copied out. Params: 0 `frag_in`
/// `[32 * 16]`, 1 `out` `[count * 128]`.
pub(crate) fn matrix_store_b8_kernel(count: u32) -> KernelFn {
    let load = counted(
        2,
        i64::from(4 * count),
        vec![
            Stmt::Load {
                local: 0,
                place: buf(0, add(mul(lane(), u(16)), local(2))),
            },
            Stmt::Store {
                place: alloc(1, local(2)),
                value: local(0),
            },
        ],
    );
    let cell = add(lane(), mul(local(1), u(32)));
    let copy = counted(
        1,
        i64::from(4 * count),
        vec![
            Stmt::Load {
                local: 0,
                place: alloc(0, cell.clone()),
            },
            Stmt::Store {
                place: buf(1, cell),
                value: local(0),
            },
        ],
    );
    let mut k = KernelFn::new(
        "matrix_store_b8",
        ElementKind::F32,
        vec![
            Param::buffer("frag_in", H8, BufferRole::Read, Some(1)),
            Param::buffer("out", H8, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::scalar(H8),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(vec![
            load,
            Stmt::MatrixStore {
                count,
                trans: true,
                dst: alloc(0, mul(lane(), u(16))),
                src: 1,
            },
            Stmt::barrier(unpopped::exec::Scope::Block),
            copy,
        ]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        AllocDecl::new(
            "tiles",
            MemorySpace::Shared,
            H8,
            Extent::Static(128 * count),
        ),
        AllocDecl::new("frag", MemorySpace::Private, H8, Extent::Static(4 * count)),
    ];
    k
}

/// Element `i` of lane `l`'s input: distinct for the 4 x 4 x 32 values used (`l * 8 + i`, `i < 16`, folded with `i / 8`).
pub(crate) fn fragment_b8_input() -> Vec<u8> {
    (0..32 * 16)
        .map(|i| ((i / 16) * 8 + i % 8 + (i % 16 / 8) * 3) as u8)
        .collect()
}

/// PTX ISA 9.5 Figure 111, transcribed: the cell at (row, column) of tile `t` comes from thread `4 * (row % 8) +
/// column / 2`, byte `2 * (row / 8) + column % 2` of its register `t`; column `c` of the tile is line `c` of `Shared`.
pub(crate) fn tiles_b8_expected(count: u32) -> Vec<u8> {
    let input = fragment_b8_input();
    let mut out = vec![0u8; 128 * count as usize];
    for t in 0..count as usize {
        for row in 0..16 {
            for col in 0..8 {
                let thread = 4 * (row % 8) + col / 2;
                let element = 4 * t + 2 * (row / 8) + col % 2;
                out[t * 128 + col * 16 + row] = input[thread * 16 + element];
            }
        }
    }
    out
}
