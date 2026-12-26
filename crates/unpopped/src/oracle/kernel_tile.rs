// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What the opaque-tile statements compute** (ROADMAP T2, `docs/design-opaque-tile-mma.md`). A [`MemorySpace::Tile`]
//! allocation is stored like a `Private` array: the checker (and the uniformity pass) make every lane of the subgroup reach
//! a tile statement together with the same operands, so every lane's copy of a tile holds the same elements and the tile
//! behaves as one value held by the subgroup. `TileLoad` is an ordinary logged load on every lane (a read is no race);
//! `TileStore` is performed by the subgroup's first lane only, so the race log sees one writer; `TileMma` is the contract of
//! `Stmt::Mma`: exact `f64` products, the sum of `C` and the products taken in ascending `k`, rounded once to the accumulator;
//! an integer accumulator is exact and wraps. A TF32 tile's elements are rounded with the atom path's `tf32` first.
//!
//! A [`MemorySpace::WorkgroupTile`] is the same with the block in the subgroup's place: every thread holds a copy of the
//! one value, and `TileStore` is performed by the block's first thread only.

use super::accum_policy::tf32;
use super::kernel_eval::{KernelTrap, Machine, wrap};
use super::{Val, int_val, store_val};
use crate::exec::{ExecId, MemorySpace};
use crate::ir::ScalarExpr;
use crate::kernel::{Place, Stmt, TileShapeOp};
use crate::mma::BitOp;
use crate::mma_b1::b1_word_popc_dot;
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

impl Machine<'_> {
    /// Run one tile statement.
    pub(super) fn exec_tile(&mut self, st: &Stmt) -> Result<(), KernelTrap> {
        match st {
            Stmt::TileLoad {
                d,
                src,
                elements_per_row,
                origin,
                transpose,
            } => self.tile_load(*d, src, (elements_per_row, origin), *transpose)?,
            Stmt::TileStore {
                a,
                dst,
                elements_per_row,
                origin,
                transpose,
            } => self.tile_store(*a, dst, (elements_per_row, origin), *transpose)?,
            Stmt::TileFill { d, value } => {
                let v = self.eval_expr(value)?;
                let (rows, cols) = self.tile_shape(*d)?;
                for i in 0..(rows * cols) as usize {
                    self.tile_write(*d, i, v)?;
                }
            }
            Stmt::TileMma { d, a, b, c } => self.tile_mma([*d, *a, *b, *c])?,
            Stmt::TileAxpby { d, x, alpha, beta } => {
                let (alpha, beta) = (self.eval_expr(alpha)?.f64(), self.eval_expr(beta)?.f64());
                let elem = self.alloc_k.allocs[*d as usize].elem;
                let (xs, ys) = (self.private_all(*x)?, self.private_all(*d)?);
                for (i, (x, y)) in xs.into_iter().zip(ys).enumerate() {
                    let v = alpha * x.f64() + beta * y.f64();
                    self.tile_write(*d, i, Val::Float(super::round_to_compute(v, elem)))?;
                }
            }
            Stmt::TileConvert { d, a } => {
                for (i, v) in self.private_all(*a)?.into_iter().enumerate() {
                    self.tile_write(*d, i, v)?;
                }
            }
            Stmt::TileShape { d, op } => self.tile_reshape(*d, op)?,
            _ => unreachable!("exec_tile is called for a tile statement"),
        }
        Ok(())
    }

    /// `TileShape`: the sources are read whole, then `d` is written.
    fn tile_reshape(&mut self, d: u32, op: &TileShapeOp) -> Result<(), KernelTrap> {
        let to = self.tile_shape(d)?;
        let out = match op {
            TileShapeOp::Arange { start, step } => self.tile_arange(to, start, step)?,
            TileShapeOp::Reshape { a } => self.private_all(*a)?,
            TileShapeOp::Gather { a, index, axis } => self.tile_gather(*a, *index, *axis)?,
            TileShapeOp::Slice { a, origin } => {
                let from = self.tile_view(*a)?;
                positions(to)
                    .map(|(r, c)| from.at(origin[0] + r, origin[1] + c))
                    .collect()
            }
            TileShapeOp::Flip { a, axis } => {
                let from = self.tile_view(*a)?;
                positions(to)
                    .map(|(r, c)| match axis {
                        0 => from.at(to.0 - 1 - r, c),
                        _ => from.at(r, to.1 - 1 - c),
                    })
                    .collect()
            }
            TileShapeOp::Concat { a, b, axis } => {
                let (x, y) = (self.tile_view(*a)?, self.tile_view(*b)?);
                positions(to)
                    .map(|at| concatenated(&x, &y, *axis, at))
                    .collect()
            }
            TileShapeOp::Interleave { a, b, axis } => {
                let (x, y) = (self.tile_view(*a)?, self.tile_view(*b)?);
                positions(to)
                    .map(|at| interleaved(&x, &y, *axis, at))
                    .collect()
            }
        };
        for (i, v) in out.into_iter().enumerate() {
            self.tile_write(d, i, v)?;
        }
        Ok(())
    }

    /// The elements of `a` at the positions `index` holds, one per position of `index`.
    fn tile_gather(&mut self, a: u32, index: u32, axis: u8) -> Result<Vec<Val>, KernelTrap> {
        let from = self.tile_view(a)?;
        let at = self.tile_view(index)?;
        let limit = if axis == 0 { from.rows } else { from.cols };
        positions((at.rows, at.cols))
            .map(|(r, c)| {
                let i = u32::try_from(at.at(r, c).i128())
                    .ok()
                    .filter(|i| *i < limit)
                    .ok_or(KernelTrap::AllocOutOfBounds { alloc: a })?;
                Ok(match axis {
                    0 => from.at(i, c),
                    _ => from.at(r, i),
                })
            })
            .collect()
    }

    fn tile_arange(
        &self,
        (rows, cols): (u32, u32),
        start: &ScalarExpr,
        step: &ScalarExpr,
    ) -> Result<Vec<Val>, KernelTrap> {
        let (start, step) = (self.tile_int(start)?, self.tile_int(step)?);
        let at = |i| wrap(ElementKind::I32, start + i128::from(i) * step);
        Ok((0..rows * cols)
            .map(|i| int_val(at(i), ElementKind::I32))
            .collect())
    }

    /// Every element of the tile, readable by position.
    fn tile_view(&mut self, tile: u32) -> Result<View, KernelTrap> {
        let (rows, cols) = self.tile_shape(tile)?;
        let values = self.private_all(tile)?;
        Ok(View { rows, cols, values })
    }

    /// `TileLoad`: every element an ordinary logged load, on every lane.
    fn tile_load(
        &mut self,
        d: u32,
        src: &Place,
        (per_row, origin): (&ScalarExpr, &[ScalarExpr; 2]),
        transpose: bool,
    ) -> Result<(), KernelTrap> {
        let (rows, cols) = self.tile_shape(d)?;
        let at = self.tile_origin(per_row, origin)?;
        for r in 0..rows {
            for c in 0..cols {
                let p = self.tile_place(src, at.element(r, c, transpose))?;
                let v = self.load(&p)?;
                self.tile_write(d, (r * cols + c) as usize, v)?;
            }
        }
        Ok(())
    }

    /// `TileStore`: the tile must be fully written; one writer for all its holders, the subgroup's first lane or the
    /// block's first thread.
    fn tile_store(
        &mut self,
        a: u32,
        dst: &Place,
        (per_row, origin): (&ScalarExpr, &[ScalarExpr; 2]),
        transpose: bool,
    ) -> Result<(), KernelTrap> {
        let (rows, cols) = self.tile_shape(a)?;
        let at = self.tile_origin(per_row, origin)?;
        let vals = self.private_all(a)?;
        if self.tile_writer(a)? {
            for r in 0..rows {
                for c in 0..cols {
                    let p = self.tile_place(dst, at.element(r, c, transpose))?;
                    self.store(&p, vals[(r * cols + c) as usize])?;
                }
            }
        }
        Ok(())
    }

    /// Whether this thread is the one holder of `tile` that writes it to memory.
    fn tile_writer(&self, tile: u32) -> Result<bool, KernelTrap> {
        if self.tile_space(tile)? != MemorySpace::WorkgroupTile {
            return Ok(self.exec_val(ExecId::LaneId)? == 0);
        }
        for axis in 0..3 {
            if self.exec_val(ExecId::ThreadIdx(axis))? != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn tile_space(&self, tile: u32) -> Result<MemorySpace, KernelTrap> {
        self.alloc_k
            .allocs
            .get(tile as usize)
            .map(|a| a.space)
            .ok_or(KernelTrap::Unsupported("a tile statement over a non-Tile"))
    }

    fn tile_shape(&self, tile: u32) -> Result<(u32, u32), KernelTrap> {
        self.alloc_k
            .allocs
            .get(tile as usize)
            .and_then(|a| a.tile)
            .map(|t| (t.rows, t.cols))
            .ok_or(KernelTrap::Unsupported("a tile statement over a non-Tile"))
    }

    fn tile_elem(&self, tile: u32) -> Result<ElementKind, KernelTrap> {
        self.alloc_k
            .allocs
            .get(tile as usize)
            .map(|a| a.elem)
            .ok_or(KernelTrap::Unsupported("a tile statement over a non-Tile"))
    }

    /// The row stride and the origin, evaluated.
    fn tile_origin(
        &self,
        per_row: &ScalarExpr,
        origin: &[ScalarExpr; 2],
    ) -> Result<Origin, KernelTrap> {
        Ok(Origin {
            per_row: self.tile_int(per_row)?,
            y: self.tile_int(&origin[0])?,
            x: self.tile_int(&origin[1])?,
        })
    }

    fn tile_int(&self, e: &ScalarExpr) -> Result<i128, KernelTrap> {
        let Ty::Scalar(t) = types::infer_ty_in(e, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("a tile offset type"))?
        else {
            return Err(KernelTrap::Unsupported("a packed tile offset"));
        };
        self.eval_int(e, t)
    }

    /// The place `offset` elements after the one `place` names, as a place with a constant index.
    fn tile_place(&self, place: &Place, offset: i128) -> Result<Place, KernelTrap> {
        let (base, t) = match place {
            Place::Alloc { index, .. } => (index, self.index_ty(index)?),
            Place::Logical { coords, .. } if coords.len() == 1 => {
                (&coords[0], self.index_ty(&coords[0])?)
            }
            _ => {
                return Err(KernelTrap::Unsupported(
                    "a tile place that is not an allocation or a one-index buffer place",
                ));
            }
        };
        let at = ScalarExpr::ConstInt(self.eval_int(base, t)? + offset, t);
        Ok(match place {
            Place::Alloc { alloc, .. } => Place::Alloc {
                alloc: *alloc,
                index: at,
            },
            Place::Logical { buffer, .. } => Place::Logical {
                buffer: *buffer,
                coords: vec![at],
            },
            _ => unreachable!("matched above"),
        })
    }

    fn index_ty(&self, e: &ScalarExpr) -> Result<ElementKind, KernelTrap> {
        match types::infer_ty_in(e, self.k.compute, &self.local_tys) {
            Ok(Ty::Scalar(t)) => Ok(t),
            _ => Err(KernelTrap::Unsupported("a tile place index type")),
        }
    }

    /// Set element `i` of the tile `tile`.
    fn tile_write(&mut self, tile: u32, i: usize, v: Val) -> Result<(), KernelTrap> {
        let space = self.tile_space(tile)?;
        let c = self
            .ctx
            .as_mut()
            .ok_or(KernelTrap::Unsupported("a tile outside run_launch"))?;
        let m = c
            .mem_mut(tile, space)
            .ok_or(KernelTrap::Unsupported("a tile with no storage"))?;
        store_val(v, m.dtype, &mut m.bytes, i);
        m.init[i] = true;
        Ok(())
    }

    /// How the tile product over A (and so B) accumulates into `acc`: a bit operation makes a `B1` pair, and A and B are both
    /// TF32 or neither (`check_kernel`).
    fn mma_mode(&self, a: u32, acc: ElementKind) -> MmaMode {
        let tile = self.alloc_k.allocs.get(a as usize).and_then(|x| x.tile);
        let tile_op = tile.and_then(|t| t.bit_op);
        MmaMode {
            acc,
            b1: tile_op.is_some(),
            // `and` of two bits is their product; only `xor` differs
            bit_op: tile_op.unwrap_or(BitOp::And),
            narrow: tile.is_some_and(|t| t.tf32),
        }
    }

    /// `D = A * B + C` over the tiles `[d, a, b, c]`.
    fn tile_mma(&mut self, [d, a, b, c]: [u32; 4]) -> Result<(), KernelTrap> {
        let (m, k) = self.tile_shape(a)?;
        let (_, n) = self.tile_shape(b)?;
        let (av, bv, cv) = (
            self.private_all(a)?,
            self.private_all(b)?,
            self.private_all(c)?,
        );
        let mode = self.mma_mode(a, self.tile_elem(d)?);
        let mut out = Vec::with_capacity((m * n) as usize);
        let shape = MmaShape {
            n: n as usize,
            k: k as usize,
        };
        let product = MmaProduct {
            shape: &shape,
            mode: &mode,
            av: &av,
            bv: &bv,
            cv: &cv,
        };
        for i in 0..m as usize {
            for j in 0..n as usize {
                out.push(mma_cell(&product, i, j));
            }
        }
        for (i, v) in out.into_iter().enumerate() {
            self.tile_write(d, i, v)?;
        }
        Ok(())
    }
}

/// The `(row, column)` positions of a tile of `shape`, row-major.
fn positions((rows, cols): (u32, u32)) -> impl Iterator<Item = (u32, u32)> {
    (0..rows).flat_map(move |r| (0..cols).map(move |c| (r, c)))
}

/// The values of one tile.
struct View {
    rows: u32,
    cols: u32,
    values: Vec<Val>,
}

impl View {
    fn at(&self, r: u32, c: u32) -> Val {
        self.values[(r * self.cols + c) as usize]
    }
}

/// Element `(r, c)` of `x` followed by `y` along `axis`.
fn concatenated(x: &View, y: &View, axis: u8, (r, c): (u32, u32)) -> Val {
    match axis {
        0 if r < x.rows => x.at(r, c),
        0 => y.at(r - x.rows, c),
        _ if c < x.cols => x.at(r, c),
        _ => y.at(r, c - x.cols),
    }
}

/// Element `(r, c)` of `x` and `y` taken alternately along `axis`.
fn interleaved(x: &View, y: &View, axis: u8, (r, c): (u32, u32)) -> Val {
    let along = if axis == 0 { r } else { c };
    let from = if along % 2 == 0 { x } else { y };
    match axis {
        0 => from.at(r / 2, c),
        _ => from.at(r, c / 2),
    }
}

/// A tile's evaluated row stride and origin.
struct Origin {
    per_row: i128,
    y: i128,
    x: i128,
}

impl Origin {
    /// The element offset of tile element `(r, c)`; with `transpose` the source or destination axes are swapped.
    fn element(&self, r: u32, c: u32, transpose: bool) -> i128 {
        let (r, c) = if transpose { (c, r) } else { (r, c) };
        (self.y + i128::from(r)) * self.per_row + self.x + i128::from(c)
    }
}

/// The extents of a tile product: `n` columns of B and C, `k` the contracted length.
struct MmaShape {
    n: usize,
    k: usize,
}

/// How a tile product accumulates: the accumulator type, a `B1` pair counted with `popc` (and its bit operation), and whether
/// float operands are narrowed to TF32 first.
struct MmaMode {
    acc: ElementKind,
    b1: bool,
    bit_op: BitOp,
    narrow: bool,
}

/// The operands of a tile product `D = A * B + C`: its extents, its mode and the values of the three tiles.
#[derive(Clone, Copy)]
struct MmaProduct<'a> {
    shape: &'a MmaShape,
    mode: &'a MmaMode,
    av: &'a [Val],
    bv: &'a [Val],
    cv: &'a [Val],
}

/// Element `(i, j)` of `D = A * B + C`.
fn mma_cell(product: &MmaProduct<'_>, i: usize, j: usize) -> Val {
    let MmaProduct {
        shape,
        mode,
        av,
        bv,
        cv,
    } = *product;
    let (n, k, acc) = (shape.n, shape.k, mode.acc);
    if mode.b1 {
        // a `B1` pair counts with one scalar `popc` per 32-bit word (`mma_b1::b1_word_popc_dot`)
        let ab: Vec<bool> = (0..k).map(|l| av[i * k + l].i128() != 0).collect();
        let bb: Vec<bool> = (0..k).map(|l| bv[l * n + j].i128() != 0).collect();
        let sum = cv[i * n + j].i128() + i128::from(b1_word_popc_dot(&ab, &bb, mode.bit_op));
        return int_val(wrap(acc, sum), acc);
    }
    if types::int_range(acc).is_some() {
        // `and` of two bits is their product; only `xor` differs
        let xor = mode.bit_op == BitOp::Xor;
        let sum = (0..k).fold(cv[i * n + j].i128(), |s, l| {
            let (x, y) = (av[i * k + l].i128(), bv[l * n + j].i128());
            s + if xor { x ^ y } else { x * y }
        });
        return int_val(wrap(acc, sum), acc);
    }
    let operand = |v: Val| if mode.narrow { tf32(v.f64()) } else { v.f64() };
    let sum = (0..k).fold(cv[i * n + j].f64(), |s, l| {
        s + operand(av[i * k + l]) * operand(bv[l * n + j])
    });
    // the one rounding to the accumulator type: here for a half type, the store's for `F32`, none for `F64`
    Val::Float(match acc {
        ElementKind::F16 | ElementKind::Bf16 => super::round_to_compute(sum, acc),
        _ => sum,
    })
}
