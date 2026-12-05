// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `Stmt::MatrixLoad` conformance kernel of ROADMAP U8b (`docs/options-u8-copy-atoms.md` S2), shared by the oracle
//! test (`kernel_matrix_load.rs`) and the C test (`unpopped-cpu-c/tests/kernel_matrix_load_emit_agrees.rs`, which keeps a
//! copy: change both). One warp stages `count` 8 x 8 tiles of 16-bit elements into `Shared`, loads them with `ldmatrix` semantics
//! and writes every lane's fragment out, so the output shows exactly which element each lane received.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace};
use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt};
use unpopped_vocab::ElementKind;

/// The element type: 16 bits, moved as bits (the data are bit patterns, never read as numbers). `F16` because the serial C
/// spells no 16-bit integer compute type.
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

/// Params: 0 `src` `[count * 64]` read, 1 `out` `[32 * 8]` read-write. Allocs: 0 `tiles` Shared `[count * 64]`, 1 `frag`
/// Private `[2 * count]`. Locals: 0 `x`, 1 `j`, 2 `v`. Lane `l` stages row `l` (8 elements) of the `count * 8` rows, loads, and
/// stores its `2 * count` fragment elements at `out[l * 8 ..]`. Without `barrier` the kernel also stages the row of its
/// mirrored lane (`8 * count - 1 - l`), so each lane reads a row another lane wrote with nothing between: a data race.
pub(crate) fn matrix_load_kernel(count: u32, trans: bool, barrier: bool) -> KernelFn {
    let mut body = vec![stage_rows(count, barrier)];
    if barrier {
        body.push(Stmt::barrier(unpopped::exec::Scope::Block));
    }
    body.push(Stmt::MatrixLoad {
        count,
        trans,
        src: alloc(0, mul(lane(), u(8))),
        dst: 1,
    });
    body.push(write_fragment(count));
    let mut k = KernelFn::new(
        "matrix_load",
        ElementKind::F32,
        vec![
            Param::buffer("src", H16, BufferRole::Read, Some(1)),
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

/// Lanes below `8 * count` copy one row of `src` into `tiles` (the mirrored lane's row when `barrier` is false).
fn stage_rows(count: u32, barrier: bool) -> Stmt {
    let staged = if barrier {
        lane()
    } else {
        ScalarExpr::Sub(Box::new(u(i64::from(8 * count) - 1)), Box::new(lane()))
    };
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpLt,
            Box::new(lane()),
            Box::new(u(i64::from(8 * count))),
        ),
        then: Block(vec![counted(
            1,
            8,
            vec![
                Stmt::Load {
                    local: 0,
                    place: buf(0, add(mul(staged.clone(), u(8)), local(1))),
                },
                Stmt::Store {
                    place: alloc(0, add(mul(staged, u(8)), local(1))),
                    value: local(0),
                },
            ],
        )]),
        els: Block(vec![]),
    }
}

/// Every lane writes its `2 * count` fragment elements to `out[lane * 8 ..]`.
fn write_fragment(count: u32) -> Stmt {
    counted(
        2,
        i64::from(2 * count),
        vec![
            Stmt::Load {
                local: 0,
                place: alloc(1, local(2)),
            },
            Stmt::Store {
                place: buf(1, add(mul(lane(), u(8)), local(2))),
                value: local(0),
            },
        ],
    )
}

/// The staged data: element `i` is `i + 1`, so every tile cell is distinct and non-zero.
pub(crate) fn matrix_input(count: u32) -> Vec<u16> {
    (0..64 * count).map(|i| i as u16 + 1).collect()
}

/// What each lane must receive, written from the PTX ISA's description (tile `t`, row `r` is `src[t * 64 + r * 8 ..]`;
/// lane `l` gets two consecutive elements of its row, or of its column when transposed), as `out[l * 8 + v]`.
pub(crate) fn matrix_expected(count: u32, trans: bool) -> Vec<u16> {
    let src = matrix_input(count);
    let mut out = vec![0u16; 32 * 8];
    for l in 0..32usize {
        for t in 0..count as usize {
            for e in 0..2usize {
                let (row, col) = if trans {
                    (2 * (l % 4) + e, l / 4)
                } else {
                    (l / 4, 2 * (l % 4) + e)
                };
                out[l * 8 + 2 * t + e] = src[t * 64 + row * 8 + col];
            }
        }
    }
    out
}

/// The 8-bit element type, moved as bits.
pub(crate) const H8: ElementKind = ElementKind::U8;

/// The 8-bit load (`ldmatrix.m16n16.trans.b8`): lanes below `16 * count` stage one 16-element line of `src` and name it;
/// every lane writes its `8 * count` elements to `out[lane * 16 ..]`. Params: 0 `src` `[count * 256]`, 1 `out` `[32 * 16]`.
pub(crate) fn matrix_load_b8_kernel(count: u32) -> KernelFn {
    let supplied = i64::from(16 * count);
    let stage = Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(lane()), Box::new(u(supplied))),
        then: Block(vec![counted(
            1,
            16,
            vec![
                Stmt::Load {
                    local: 0,
                    place: buf(0, add(mul(lane(), u(16)), local(1))),
                },
                Stmt::Store {
                    place: alloc(0, add(mul(lane(), u(16)), local(1))),
                    value: local(0),
                },
            ],
        )]),
        els: Block(vec![]),
    };
    let write = counted(
        2,
        i64::from(8 * count),
        vec![
            Stmt::Load {
                local: 0,
                place: alloc(1, local(2)),
            },
            Stmt::Store {
                place: buf(1, add(mul(lane(), u(16)), local(2))),
                value: local(0),
            },
        ],
    );
    let mut k = KernelFn::new(
        "matrix_load_b8",
        ElementKind::F32,
        vec![
            Param::buffer("src", H8, BufferRole::Read, Some(1)),
            Param::buffer("out", H8, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::scalar(H8),
            LocalDecl::scalar(U32),
            LocalDecl::scalar(U32),
        ],
        Block(vec![
            stage,
            Stmt::barrier(unpopped::exec::Scope::Block),
            Stmt::MatrixLoad {
                count,
                trans: true,
                src: alloc(0, mul(lane(), u(16))),
                dst: 1,
            },
            write,
        ]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        AllocDecl::new(
            "tiles",
            MemorySpace::Shared,
            H8,
            Extent::Static(256 * count),
        ),
        AllocDecl::new("frag", MemorySpace::Private, H8, Extent::Static(8 * count)),
    ];
    k
}

/// Element `i` of line `c` of tile `t`: distinct across lines, positions and tiles modulo 256 patterns.
pub(crate) fn matrix_b8_input(count: u32) -> Vec<u8> {
    (0..256 * count)
        .map(|i| ((i % 256) ^ (i / 256 * 0x5b)) as u8)
        .collect()
}

/// PTX ISA 9.5 Figure 108, transcribed: the cell at (row, column) of tile `t` is held by thread `4 * (row % 8) +
/// column / 4`, register `row / 8`, byte `column % 4`; and column `c` of the tile is line `c` of `Shared`.
pub(crate) fn matrix_b8_expected(count: u32) -> Vec<u8> {
    let src = matrix_b8_input(count);
    let mut out = vec![0u8; 32 * 16];
    for t in 0..count as usize {
        for row in 0..16 {
            for col in 0..16 {
                let thread = 4 * (row % 8) + col / 4;
                let element = 8 * t + 4 * (row / 8) + col % 4;
                out[thread * 16 + element] = src[t * 256 + col * 16 + row];
            }
        }
    }
    out
}

/// The `.s8.s4` form (`ldmatrix.m8n16.s8.s4`). Params: 0 `src` `[count * 8 * 16]` `I4` read, 1 `out` `[32 * 16]` `I8`.
/// Lanes below `8 * count` stage their 16 packed elements with a `CopyAsync` (a kernel cannot `Store` a sub-byte element to
/// `Shared`), the warp loads, and each lane writes its `4 * count` widened elements to `out[l * 16 ..]`.
pub(crate) fn matrix_load_s4_kernel(count: u32) -> KernelFn {
    let supplied = i64::from(8 * count);
    let stage = Stmt::If {
        cond: ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(lane()), Box::new(u(supplied))),
        then: Block(vec![Stmt::CopyAsync {
            dst: alloc(0, mul(lane(), u(16))),
            src: buf(0, mul(lane(), u(16))),
            elems: 16,
            valid: None,
            cache: unpopped::kernel::CacheHint::Auto,
            l2_prefetch: None,
        }]),
        els: Block(vec![]),
    };
    let write = counted(
        0,
        i64::from(4 * count),
        vec![
            Stmt::Load {
                local: 1,
                place: alloc(1, local(0)),
            },
            Stmt::Store {
                place: buf(1, add(mul(lane(), u(16)), local(0))),
                value: local(1),
            },
        ],
    );
    let mut k = KernelFn::new(
        "matrix_load_s4",
        ElementKind::F32,
        vec![
            Param::buffer("src", ElementKind::I4, BufferRole::Read, Some(1)),
            Param::buffer("out", ElementKind::I8, BufferRole::ReadWrite, Some(1)),
        ],
        vec![LocalDecl::scalar(U32), LocalDecl::scalar(ElementKind::I8)],
        Block(vec![
            stage,
            Stmt::AsyncCommit,
            Stmt::AsyncWait { pending: 0 },
            Stmt::barrier(unpopped::exec::Scope::Block),
            Stmt::MatrixLoad {
                count,
                trans: false,
                src: alloc(0, mul(lane(), u(16))),
                dst: 1,
            },
            write,
        ]),
    )
    .with_launch(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32));
    k.allocs = vec![
        AllocDecl::new(
            "tiles",
            MemorySpace::Shared,
            ElementKind::I4,
            Extent::Static(128 * count),
        ),
        AllocDecl::new(
            "frag",
            MemorySpace::Private,
            ElementKind::I8,
            Extent::Static(4 * count),
        ),
    ];
    k
}

/// Element `(row, col)` of tile `t`: varied over all 16 signed nibbles, with both signs in every row.
fn s4_cell(t: usize, row: usize, col: usize) -> i8 {
    ((5 * t + 3 * row + 7 * col) % 16) as i8 - 8
}

pub(crate) fn matrix_s4_input(count: u32) -> Vec<i8> {
    (0..count as usize * 128)
        .map(|i| s4_cell(i / 128, (i / 16) % 8, i % 16))
        .collect()
}

/// PTX ISA 9.5 Figure 109 written out: lane `l` holds row `l / 4`, columns `4 * (l % 4) ..+ 4`, of each tile.
pub(crate) fn matrix_s4_expected(count: u32) -> Vec<u8> {
    let mut out = vec![0u8; 32 * 16];
    for l in 0..32 {
        for t in 0..count as usize {
            for e in 0..4 {
                out[l * 16 + 4 * t + e] = s4_cell(t, l / 4, 4 * (l % 4) + e) as u8;
            }
        }
    }
    out
}
