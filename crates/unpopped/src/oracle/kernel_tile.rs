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
use crate::kernel::{Place, Stmt};
use crate::mma::BitOp;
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
            Stmt::TileConvert { d, a } => {
                for (i, v) in self.private_all(*a)?.into_iter().enumerate() {
                    self.tile_write(*d, i, v)?;
                }
            }
            _ => unreachable!("exec_tile is called for a tile statement"),
        }
        Ok(())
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

    /// `D = A * B + C` over the tiles `[d, a, b, c]`.
    fn tile_mma(&mut self, [d, a, b, c]: [u32; 4]) -> Result<(), KernelTrap> {
        let (m, k) = self.tile_shape(a)?;
        let (_, n) = self.tile_shape(b)?;
        let (av, bv, cv) = (
            self.private_all(a)?,
            self.private_all(b)?,
            self.private_all(c)?,
        );
        let acc = self.tile_elem(d)?;
        // `and` of two bits is their product; only `xor` differs
        let xor = self
            .alloc_k
            .allocs
            .get(a as usize)
            .and_then(|x| x.tile)
            .is_some_and(|t| t.bit_op == Some(BitOp::Xor));
        // A and B are both TF32 or neither (`check_kernel`)
        let narrow = self
            .alloc_k
            .allocs
            .get(a as usize)
            .and_then(|x| x.tile)
            .is_some_and(|t| t.tf32);
        let operand = |v: Val| if narrow { tf32(v.f64()) } else { v.f64() };
        let mut out = Vec::with_capacity((m * n) as usize);
        for i in 0..m as usize {
            for j in 0..n as usize {
                if types::int_range(acc).is_some() {
                    let sum = (0..k as usize).fold(cv[i * n as usize + j].i128(), |s, l| {
                        let (x, y) = (av[i * k as usize + l].i128(), bv[l * n as usize + j].i128());
                        // a `B1` pair adds the one bit `x op y`, one pair at a time (no popcount: held, U75)
                        s + match xor {
                            true => x ^ y,
                            false => x * y,
                        }
                    });
                    out.push(int_val(wrap(acc, sum), acc));
                    continue;
                }
                let sum = (0..k as usize).fold(cv[i * n as usize + j].f64(), |s, l| {
                    s + operand(av[i * k as usize + l]) * operand(bv[l * n as usize + j])
                });
                // the one rounding to the accumulator type: here for a half type, the store's for `F32`, none for `F64`
                out.push(Val::Float(match acc {
                    ElementKind::F16 | ElementKind::Bf16 => super::round_to_compute(sum, acc),
                    _ => sum,
                }));
            }
        }
        for (i, v) in out.into_iter().enumerate() {
            self.tile_write(d, i, v)?;
        }
        Ok(())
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
