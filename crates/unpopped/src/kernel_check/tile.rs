// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for the opaque-tile statements (ROADMAP T2, `docs/design-opaque-tile-mma.md`): `TileLoad`, `TileMma`,
//! `TileFill`, `TileStore`, and the rule that a [`MemorySpace::Tile`] allocation carries its shape and that no ordinary access
//! reaches one. Uniform control is the uniformity pass's rule, not this file's.

use super::{Scope, check_expr, check_place};
use crate::exec::{AllocDecl, Extent, MemorySpace};
use crate::ir::ScalarExpr;
use crate::kernel::{BufferRole, KernelError, KernelFn, Place, Stmt, TileShapeOp};
use crate::types::Ty;
use unpopped_vocab::ElementKind::{
    self, B1, Bf16, F16, F32, F64, Fp8E4M3FN, Fp8E5M2, I4, I8, I32, U4, U8,
};

fn refuse(alloc: u32, why: &'static str) -> KernelError {
    KernelError::Tile { alloc, why }
}

/// One allocation's tile rules: a `Tile` space has a tile shape, a static extent of `rows * cols` and no layout, and no other
/// space has a tile shape.
pub(super) fn check_tile_alloc(a: &AllocDecl, alloc: u32) -> Result<(), KernelError> {
    match (a.space.is_tile(), a.tile) {
        (false, None) => Ok(()),
        (false, Some(_)) => Err(refuse(
            alloc,
            "a tile shape on an allocation that is not a Tile",
        )),
        (true, None) => Err(refuse(alloc, "a Tile allocation without a tile shape")),
        (true, Some(t)) => {
            if t.rows == 0 || t.cols == 0 {
                return Err(refuse(alloc, "a tile with no rows or no columns"));
            }
            if a.extent != Extent::Static(t.rows.saturating_mul(t.cols)) {
                return Err(refuse(alloc, "a Tile whose extent is not rows * cols"));
            }
            if a.layout.is_some() || a.align_bytes.is_some() {
                return Err(refuse(
                    alloc,
                    "a layout or alignment on a Tile (no element is addressable)",
                ));
            }
            if !matches!(
                a.elem,
                F16 | Bf16 | F32 | F64 | I32 | I8 | U8 | I4 | U4 | B1 | Fp8E4M3FN | Fp8E5M2
            ) {
                return Err(refuse(
                    alloc,
                    "a tile of an element type other than F16, BF16, F32, F64, S32, S8, U8, S4, U4, B1, E4M3 or E5M2",
                ));
            }
            if t.tf32 && a.elem != F32 {
                return Err(refuse(alloc, "a TF32 flag on a tile that is not F32"));
            }
            if t.bit_op.is_some() != (a.elem == B1) {
                return Err(refuse(
                    alloc,
                    "a B1 tile without a bit operation, or a bit operation on a tile that is not B1",
                ));
            }
            Ok(())
        }
    }
}

/// The bit operation of the tile `alloc`.
fn bit_op(k: &KernelFn, alloc: u32) -> Option<crate::mma::BitOp> {
    k.allocs
        .get(alloc as usize)
        .and_then(|a| a.tile)
        .and_then(|t| t.bit_op)
}

/// Whether the tile `alloc` is flagged TF32.
fn is_tf32(k: &KernelFn, alloc: u32) -> bool {
    k.allocs
        .get(alloc as usize)
        .and_then(|a| a.tile)
        .is_some_and(|t| t.tf32)
}

/// The TF32 rules of a `TileMma` over `[d, a, b, c]` (`docs/design-tf32-tile.md`).
fn check_tf32_mma(
    k: &KernelFn,
    [d, a, b, c]: [u32; 4],
    acc: ElementKind,
) -> Result<(), KernelError> {
    if is_tf32(k, c) || is_tf32(k, d) {
        return Err(refuse(c, "a TileMma with a TF32 tile as C or D"));
    }
    if is_tf32(k, a) != is_tf32(k, b) {
        return Err(refuse(a, "a TileMma with one TF32 operand"));
    }
    if is_tf32(k, a) && acc != F32 {
        return Err(refuse(c, "a TF32 TileMma without an F32 C and D"));
    }
    Ok(())
}

/// The tile `alloc` of a statement: it must exist and be a `Tile` (its shape and element come back).
fn tile_of(k: &KernelFn, alloc: u32) -> Result<(u32, u32, ElementKind), KernelError> {
    match k.allocs.get(alloc as usize) {
        Some(a) if a.space.is_tile() => {
            let t = a
                .tile
                .ok_or_else(|| refuse(alloc, "a Tile allocation without a tile shape"))?;
            Ok((t.rows, t.cols, a.elem))
        }
        _ => Err(refuse(
            alloc,
            "a tile statement over an allocation that is not a Tile",
        )),
    }
}

/// Check one tile statement.
pub(super) fn check_tile(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    if k.launch.is_none() {
        return Err(KernelError::ExecWithoutLaunch);
    }
    match st {
        Stmt::TileLoad {
            d,
            src,
            elements_per_row,
            origin,
            ..
        } => tile_move(
            k,
            sc,
            &Move {
                tile: *d,
                place: src,
                per_row: elements_per_row,
                origin,
            },
            true,
        ),
        Stmt::TileStore {
            a,
            dst,
            elements_per_row,
            origin,
            ..
        } => tile_move(
            k,
            sc,
            &Move {
                tile: *a,
                place: dst,
                per_row: elements_per_row,
                origin,
            },
            false,
        )
        .and_then(|()| check_stored_tile(k, *a)),
        Stmt::TileFill { d, value } => check_tile_fill(k, sc, *d, value),
        Stmt::TileMma { d, a, b, c } => check_tile_mma(k, [*d, *a, *b, *c]),
        Stmt::TileConvert { d, a } => check_tile_convert(k, *d, *a),
        Stmt::TileAxpby { d, x, alpha, beta } => check_tile_axpby(k, sc, [*d, *x], [alpha, beta]),
        Stmt::TileShape { d, op } => check_tile_shape(k, sc, *d, op),
        _ => unreachable!("check_tile is called for a tile statement"),
    }
}

/// A `TileConvert`: two tiles that differ in nothing the IR states but their index.
fn check_tile_convert(k: &KernelFn, d: u32, a: u32) -> Result<(), KernelError> {
    let (to, from) = (tile_of(k, d)?, tile_of(k, a)?);
    let (dst, src) = (&k.allocs[d as usize], &k.allocs[a as usize]);
    if to != from || dst.tile != src.tile {
        return Err(refuse(
            d,
            "a TileConvert between tiles of different shapes or element types",
        ));
    }
    if dst.space != src.space {
        return Err(refuse(
            d,
            "a TileConvert whose tiles have different holders",
        ));
    }
    Ok(())
}

/// A `TileAxpby`: two tiles of one kind and a float element type, and two factors of that type.
fn check_tile_axpby(
    k: &KernelFn,
    sc: &Scope,
    [d, x]: [u32; 2],
    factors: [&ScalarExpr; 2],
) -> Result<(), KernelError> {
    let (to, from) = (tile_of(k, d)?, tile_of(k, x)?);
    let (dst, src) = (&k.allocs[d as usize], &k.allocs[x as usize]);
    if to != from || dst.tile != src.tile || dst.space != src.space {
        return Err(refuse(
            d,
            "a TileAxpby between tiles of different shapes, element types or holders",
        ));
    }
    if !matches!(to.2, F32 | F64 | F16 | Bf16) {
        return Err(refuse(
            d,
            "a TileAxpby of a tile that is not f32, f64, f16 or bf16",
        ));
    }
    for e in factors {
        if check_expr(k, e, sc)? != Ty::Scalar(to.2) {
            return Err(refuse(
                d,
                "a TileAxpby factor whose type is not the tiles' element type",
            ));
        }
    }
    Ok(())
}

/// A `TileShape`: the sources differ from `d` in nothing but their shapes, which are the operation's.
fn check_tile_shape(k: &KernelFn, sc: &Scope, d: u32, op: &TileShapeOp) -> Result<(), KernelError> {
    let (rows, cols, elem) = tile_of(k, d)?;
    let to = [rows, cols];
    let fits = match op {
        TileShapeOp::Slice { a, origin } => {
            let from = source(k, d, *a)?;
            (0..2).all(|i| u64::from(origin[i]) + u64::from(to[i]) <= u64::from(from[i]))
        }
        TileShapeOp::Concat { a, b, axis } => {
            let parts = [source(k, d, *a)?, source(k, d, *b)?];
            concat_fits(to, parts, side(d, *axis)?)
        }
        TileShapeOp::Interleave { a, b, axis } => {
            let parts = [source(k, d, *a)?, source(k, d, *b)?];
            parts[0] == parts[1] && concat_fits(to, parts, side(d, *axis)?)
        }
        TileShapeOp::Flip { a, axis } => {
            side(d, *axis)?;
            source(k, d, *a)? == to
        }
        TileShapeOp::Reshape { a } => {
            let from = source(k, d, *a)?;
            u64::from(from[0]) * u64::from(from[1]) == u64::from(rows) * u64::from(cols)
        }
        TileShapeOp::Gather { a, index, axis } => {
            check_gather_index(k, d, *index)?;
            let other = 1 - side(d, *axis)?;
            source(k, d, *a)?[other] == to[other]
        }
        TileShapeOp::Arange { start, step } => {
            check_arange(k, sc, d, elem, [start, step])?;
            true
        }
    };
    if fits {
        Ok(())
    } else {
        Err(refuse(
            d,
            "a TileShape whose tiles do not have the shapes the operation needs",
        ))
    }
}

/// Whether two parts of the given shapes, laid one after the other along `along`, make the shape `to`.
fn concat_fits(to: [u32; 2], [x, y]: [[u32; 2]; 2], along: usize) -> bool {
    let other = 1 - along;
    x[other] == to[other]
        && y[other] == to[other]
        && u64::from(x[along]) + u64::from(y[along]) == u64::from(to[along])
}

/// The index tile of a gather into `d`: `I32`, of `d`'s shape and holder.
fn check_gather_index(k: &KernelFn, d: u32, index: u32) -> Result<(), KernelError> {
    let (rows, cols, elem) = tile_of(k, index)?;
    let (to_rows, to_cols, _) = tile_of(k, d)?;
    let same_holder = k.allocs[index as usize].space == k.allocs[d as usize].space;
    if elem == I32 && (rows, cols) == (to_rows, to_cols) && same_holder {
        Ok(())
    } else {
        Err(refuse(
            d,
            "a gather index that is not an I32 tile of the shape and holder of the tile written",
        ))
    }
}

fn check_arange(
    k: &KernelFn,
    sc: &Scope,
    d: u32,
    elem: ElementKind,
    operands: [&ScalarExpr; 2],
) -> Result<(), KernelError> {
    if elem != I32 {
        return Err(refuse(d, "an Arange into a tile that is not I32"));
    }
    for e in operands {
        if check_expr(k, e, sc)? != Ty::Scalar(I32) {
            return Err(refuse(d, "an Arange start or step that is not I32"));
        }
    }
    Ok(())
}

/// The shape of the source `a` of a `TileShape` into `d`, which must agree with `d` in all but shape.
fn source(k: &KernelFn, d: u32, a: u32) -> Result<[u32; 2], KernelError> {
    let (rows, cols, elem) = tile_of(k, a)?;
    let (dst, src) = (&k.allocs[d as usize], &k.allocs[a as usize]);
    let marks = |t: Option<crate::exec::TileShape>| t.map(|t| (t.tf32, t.bit_op));
    if elem != dst.elem || marks(src.tile) != marks(dst.tile) || src.space != dst.space {
        return Err(refuse(
            d,
            "a TileShape source with another element type, TF32 marking, bit operation or holder",
        ));
    }
    Ok([rows, cols])
}

fn side(d: u32, axis: u8) -> Result<usize, KernelError> {
    match axis {
        0 | 1 => Ok(usize::from(axis)),
        _ => Err(refuse(d, "a TileShape axis that is not 0 or 1")),
    }
}

/// A `TileFill`: the value has the tile's element type.
fn check_tile_fill(
    k: &KernelFn,
    sc: &Scope,
    d: u32,
    value: &ScalarExpr,
) -> Result<(), KernelError> {
    let (_, _, elem) = tile_of(k, d)?;
    if check_expr(k, value, sc)? != Ty::Scalar(elem) {
        return Err(refuse(
            d,
            "a TileFill value whose type is not the tile's element type",
        ));
    }
    Ok(())
}

/// A sub-byte tile is not stored: a store of a sub-byte element outside a `Private` allocation is refused (ROADMAP U9b).
fn check_stored_tile(k: &KernelFn, tile: u32) -> Result<(), KernelError> {
    if matches!(tile_of(k, tile)?.2, I4 | U4 | B1) {
        return Err(refuse(tile, "a TileStore of a sub-byte tile"));
    }
    Ok(())
}

/// A tile's place: a `Shared` allocation place or a one-index buffer place.
fn check_tile_place(k: &KernelFn, tile: u32, place: &Place) -> Result<(), KernelError> {
    let ok = match place {
        Place::Alloc { alloc, .. } => k
            .allocs
            .get(*alloc as usize)
            .is_some_and(|a| a.space == MemorySpace::Shared),
        Place::Logical { coords, .. } => coords.len() == 1,
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(refuse(
            tile,
            "a tile place that is not a Shared allocation place or a one-index buffer place",
        ))
    }
}

/// What a `TileLoad` or a `TileStore` names: the tile, the place, the row stride and the origin.
struct Move<'a> {
    tile: u32,
    place: &'a Place,
    per_row: &'a ScalarExpr,
    origin: &'a [ScalarExpr; 2],
}

/// A `TileLoad` (`load`) or a `TileStore`: the tile, the place, the strides and origins.
fn tile_move(k: &KernelFn, sc: &Scope, mv: &Move<'_>, load: bool) -> Result<(), KernelError> {
    let Move {
        tile,
        place,
        per_row,
        origin,
    } = *mv;
    let (_, _, elem) = tile_of(k, tile)?;
    check_tile_place(k, tile, place)?;
    let (pe, role) = check_place(k, place, sc)?;
    if pe != elem {
        return Err(refuse(
            tile,
            "a tile place whose element type is not the tile's",
        ));
    }
    let wrong_way = if load {
        BufferRole::Write
    } else {
        BufferRole::Read
    };
    if role == wrong_way {
        return Err(refuse(
            tile,
            "a tile place whose buffer is not readable (load) or writable (store)",
        ));
    }
    for e in [per_row, &origin[0], &origin[1]] {
        if !matches!(check_expr(k, e, sc)?, Ty::Scalar(t) if crate::types::int_range(t).is_some()) {
            return Err(refuse(
                tile,
                "a tile stride or origin that is not an integer",
            ));
        }
    }
    Ok(())
}

/// Whether an accumulator of element type `acc` fits a `TileMma` over operands of type `operand`: `F32` over a float or an FP8,
/// `F64` over `F64`, a half over a half, or `I32` over a narrow integer or a bit.
fn tile_accumulator_ok(acc: ElementKind, operand: ElementKind) -> bool {
    let half = |t| matches!(t, F16 | Bf16);
    let float = |t| half(t) || matches!(t, F32 | F64);
    let fp8 = matches!(operand, Fp8E4M3FN | Fp8E5M2);
    (acc == F32 && (float(operand) || fp8))
        || (acc == F64 && operand == F64)
        || (half(acc) && half(operand))
        || (acc == I32 && matches!(operand, I8 | U8 | I4 | U4 | B1))
}

/// A `TileMma` over `[d, a, b, c]`: `a` is `m x k`, `b` is `k x n`, `c` and `d` are `m x n`; `a` and `b` share an element type, `c`
/// and `d` share the accumulator type (`F32` over any float, the 8-bit floats included, `F64` over `F64`, `F16` or `BF16` over `F16`/`BF16`, `S32` over
/// `S8`/`U8`/`S4`/`U4`/`B1` operands; `B1` operands share one bit operation).
fn check_tile_mma(k: &KernelFn, [d, a, b, c]: [u32; 4]) -> Result<(), KernelError> {
    let (da, db, dc, dd) = (
        tile_of(k, a)?,
        tile_of(k, b)?,
        tile_of(k, c)?,
        tile_of(k, d)?,
    );
    if da.2 != db.2 {
        return Err(refuse(
            a,
            "a TileMma whose A and B have different element types",
        ));
    }
    if dc.2 != dd.2 {
        return Err(refuse(
            c,
            "a TileMma whose C and D have different element types",
        ));
    }
    let (m, kk, n) = (da.0, da.1, db.1);
    if db.0 != kk || (dc.0, dc.1) != (m, n) || (dd.0, dd.1) != (m, n) {
        return Err(refuse(
            d,
            "a TileMma whose shapes are not (m x k) (k x n) + (m x n) -> (m x n)",
        ));
    }
    let holder = |t: u32| k.allocs[t as usize].space;
    if [b, c, d].into_iter().any(|t| holder(t) != holder(a)) {
        return Err(refuse(d, "a TileMma whose tiles have different holders"));
    }
    check_tf32_mma(k, [d, a, b, c], dc.2)?;
    if bit_op(k, a) != bit_op(k, b) {
        return Err(refuse(
            a,
            "a TileMma whose A and B have different bit operations",
        ));
    }
    if !tile_accumulator_ok(dc.2, da.2) {
        return Err(refuse(
            c,
            "a TileMma accumulator other than F32 over a float, F64 over F64, F16/BF16 over F16/BF16, or S32 over S8/U8/S4/U4/B1",
        ));
    }
    Ok(())
}
