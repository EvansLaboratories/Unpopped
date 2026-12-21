// SPDX-License-Identifier: MIT OR Apache-2.0
//! The lowering of a [`TileProgram`](super::TileProgram) to a thread-layer kernel.

use super::{
    F32, FLAT, Kinds, Shape, TileError, TileExpr, TileKind, TileParam, TileProgram, TileReduce,
    TileStmt, U32, check_tile_program, kind_of, resolve, shape_of, var_slot,
};
use crate::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use crate::ir::{BinaryOp, ScalarExpr};
use crate::kernel::{BarrierKind, Block, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped_vocab::ElementKind;

/// How a `Dot` of two square tiles is lowered.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum DotForm {
    /// Two `Shared` arrays, a `Barrier` and a left-to-right fold over `k`, each product and sum rounded on its own: bit for bit the
    /// array interpreter's result.
    #[default]
    SharedLoop,
    /// The same two `Shared` arrays loaded into block tiles and multiplied by one [`Stmt::TileMma`], whose products are exact and
    /// summed in ascending `k` and rounded once. It states no wait of any count. The result agrees with the array interpreter
    /// within a tolerance, not bit for bit.
    TileMma,
}

struct Lower<'p> {
    p: &'p TileProgram,
    dot: DotForm,
    slots: u32,
    locals: Vec<LocalDecl>,
    allocs: Vec<AllocDecl>,
    out: Vec<Stmt>,
    /// Per tile variable, its per-slot scalar expressions.
    vars: Vec<Option<Vec<ScalarExpr>>>,
    /// Per tile variable, its kind and shape.
    kinds: Kinds,
    shapes: Vec<Shape>,
    /// The local each scalar parameter is bound to.
    scalar_local: Vec<Option<u32>>,
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn zip_slots(
    x: Vec<ScalarExpr>,
    y: Vec<ScalarExpr>,
    f: impl Fn(ScalarExpr, ScalarExpr) -> ScalarExpr,
) -> Vec<ScalarExpr> {
    x.into_iter().zip(y).map(|(a, b)| f(a, b)).collect()
}

/// One step of a whole-tile reduction, `a` the operand earlier in the tree.
fn combine(op: TileReduce, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    match op {
        TileReduce::Max => bin(BinaryOp::Max, a, b),
        TileReduce::Min => bin(BinaryOp::Min, a, b),
        TileReduce::Prod => ScalarExpr::Mul(Box::new(a), Box::new(b)),
        TileReduce::Sum => ScalarExpr::Add(Box::new(a), Box::new(b)),
    }
}

/// Where one element's row or column lies in the `Shared` copy of an axis reduction.
struct Line {
    alloc: u32,
    /// Positions along the axis.
    n: u32,
    /// Columns of the tile.
    cols: u32,
    rows_axis: bool,
    /// The element's row and column.
    row: ScalarExpr,
    col: ScalarExpr,
}

fn bin(op: BinaryOp, a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Binary(op, Box::new(a), Box::new(b))
}

impl Lower<'_> {
    fn local(&mut self, elem: ElementKind) -> u32 {
        self.locals.push(LocalDecl::scalar(elem));
        u32::try_from(self.locals.len() - 1).unwrap_or(u32::MAX)
    }

    /// A pure per-slot expression is kept as written; a load or a sum is a statement and its result a local.
    fn slots_of(&mut self, e: &TileExpr) -> Result<Vec<ScalarExpr>, TileError> {
        use TileExpr as X;
        let k = self.slots as usize;
        Ok(match e {
            X::Var(v) => {
                self.vars
                    .get(*v as usize)
                    .cloned()
                    .flatten()
                    .ok_or(TileError::Malformed(
                        "a tile variable used before it is bound",
                    ))?
            }
            X::Arange => self.arange(),
            X::ProgramId => vec![ScalarExpr::Exec(ExecId::BlockIdx(0)); k],
            X::Scalar(i) => self.scalar(*i)?,
            X::ConstF(c) => vec![ScalarExpr::Const(f64::from(*c)); k],
            X::ConstU(c) => vec![ScalarExpr::ConstInt(i128::from(*c), U32); k],
            X::Add(a, b) | X::Sub(a, b) | X::Mul(a, b) => self.arith(e, a, b)?,
            X::Lt(a, b) => {
                let (x, y) = (self.slots_of(a)?, self.slots_of(b)?);
                zip_slots(x, y, |a, b| bin(BinaryOp::CmpLt, a, b))
            }
            X::Where(c, a, b) => {
                let (c, x, y) = (self.slots_of(c)?, self.slots_of(a)?, self.slots_of(b)?);
                (0..k)
                    .map(|j| {
                        let (c, x, y) = (c[j].clone(), x[j].clone(), y[j].clone());
                        ScalarExpr::Select(Box::new(c), Box::new(x), Box::new(y))
                    })
                    .collect()
            }
            X::Load {
                buffer,
                offsets,
                mask,
                other,
            } => self.load(*buffer, offsets, mask.as_deref(), *other)?,
            X::Sum(a) | X::Max(a) | X::Min(a) | X::Prod(a) => {
                let x = self.slots_of(a)?;
                self.reduce(e.whole_reduction().unwrap_or(TileReduce::Sum), &x)
            }
            X::Row | X::Col => self.row_or_col(matches!(e, X::Row), self.p.cols),
            X::RowReduce(op, a) | X::ColReduce(op, a) => {
                self.axis_of(*op, matches!(e, X::RowReduce(..)), a)?
            }
            X::Trans(a) => self.trans_of(a)?,
            X::Dot(a, b) => self.dot_of(e, a, b)?,
        })
    }

    /// An axis reduction of `a`.
    fn axis_of(
        &mut self,
        op: TileReduce,
        rows_axis: bool,
        a: &TileExpr,
    ) -> Result<Vec<ScalarExpr>, TileError> {
        let x = self.slots_of(a)?;
        let cols = self.cols_of(a)?;
        Ok(self.axis_reduce(op, rows_axis, &x, cols))
    }

    /// A transpose of `a`.
    fn trans_of(&mut self, a: &TileExpr) -> Result<Vec<ScalarExpr>, TileError> {
        let x = self.slots_of(a)?;
        let cols = self.cols_of(a)?;
        let elem = match kind_of(self.p, &self.kinds, a)? {
            TileKind::U32 => U32,
            _ => F32,
        };
        Ok(self.transpose(&x, cols, elem))
    }

    /// A product of two square tiles: each operand is written to its own `Shared` array in element order, a `Barrier`, then each
    /// result element folds its row of `a` against its column of `b` from `k = 0`. The arrays are this product's own, so no closing
    /// `Barrier` is needed (a mutant that dropped one survived, which showed it guarded nothing).
    fn dot_of(
        &mut self,
        e: &TileExpr,
        a: &TileExpr,
        b: &TileExpr,
    ) -> Result<Vec<ScalarExpr>, TileError> {
        let n = self.cols_of(e)?;
        let (x, y) = (self.slots_of(a)?, self.slots_of(b)?);
        let (aa, ab) = (self.shared_f32("a"), self.shared_f32("b"));
        for (alloc, vals) in [(aa, &x), (ab, &y)] {
            for (index, value) in self.arange().into_iter().zip(vals.iter()) {
                let place = Place::Alloc { alloc, index };
                self.out.push(Stmt::Store {
                    place,
                    value: value.clone(),
                });
            }
        }
        self.barrier();
        if self.dot == DotForm::TileMma {
            return Ok(self.dot_tile_mma(n, aa, ab));
        }
        let width = ScalarExpr::ConstInt(i128::from(n), U32);
        let mut result = Vec::new();
        for d in self.arange() {
            let row = ScalarExpr::Div(Box::new(d.clone()), Box::new(width.clone()));
            let base = ScalarExpr::Mul(Box::new(row), Box::new(width.clone()));
            let col = ScalarExpr::Sub(Box::new(d), Box::new(base.clone()));
            let mut acc: Option<ScalarExpr> = None;
            for k in 0..n {
                let k = ScalarExpr::ConstInt(i128::from(k), U32);
                let at_a = ScalarExpr::Add(Box::new(base.clone()), Box::new(k.clone()));
                let down = ScalarExpr::Mul(Box::new(k), Box::new(width.clone()));
                let at_b = ScalarExpr::Add(Box::new(down), Box::new(col.clone()));
                acc = Some(self.dot_step(acc, [(aa, at_a), (ab, at_b)]));
            }
            result.push(acc.unwrap_or(ScalarExpr::Const(0.0)));
        }
        Ok(result)
    }

    /// The [`DotForm::TileMma`] product of the two `n x n` operands in the `Shared` arrays `aa` and `ab`: block tiles are loaded
    /// from them, one `TileMma` adds their product to a zero tile, the result tile is stored to a third `Shared` array, and each
    /// result element is read back from it after a `Barrier`.
    fn dot_tile_mma(&mut self, n: u32, aa: u32, ab: u32) -> Vec<ScalarExpr> {
        let ar = self.shared_f32("r");
        let mut tiles = Vec::new();
        for tag in ["a", "b", "c", "d"] {
            let alloc = u32::try_from(self.allocs.len()).unwrap_or(u32::MAX);
            self.allocs.push(AllocDecl::workgroup_tile(
                format!("tile_dot_{tag}_{alloc}"),
                F32,
                n,
                n,
            ));
            tiles.push(alloc);
        }
        let (ta, tb, tc, td) = (tiles[0], tiles[1], tiles[2], tiles[3]);
        let width = ScalarExpr::ConstInt(i128::from(n), U32);
        let zero = || ScalarExpr::ConstInt(0, U32);
        let at = |alloc| Place::Alloc {
            alloc,
            index: zero(),
        };
        for (d, src) in [(ta, aa), (tb, ab)] {
            self.out.push(Stmt::TileLoad {
                d,
                src: at(src),
                elements_per_row: width.clone(),
                origin: [zero(), zero()],
                transpose: false,
            });
        }
        self.out.push(Stmt::TileFill {
            d: tc,
            value: ScalarExpr::Const(0.0),
        });
        self.out.push(Stmt::TileMma {
            d: td,
            a: ta,
            b: tb,
            c: tc,
        });
        self.out.push(Stmt::TileStore {
            a: td,
            dst: at(ar),
            elements_per_row: width,
            origin: [zero(), zero()],
            transpose: false,
        });
        self.barrier();
        let mut result = Vec::new();
        for index in self.arange() {
            let local = self.local(F32);
            self.out.push(Stmt::Load {
                local,
                place: Place::Alloc { alloc: ar, index },
            });
            result.push(ScalarExpr::Local(local));
        }
        result
    }

    /// One `k` of a product: load both operands' elements, round their product into its own local, then the running sum with it
    /// (the first product starts the sum, unseeded).
    fn dot_step(&mut self, acc: Option<ScalarExpr>, at: [(u32, ScalarExpr); 2]) -> ScalarExpr {
        let [(aa, at_a), (ab, at_b)] = at;
        let (ga, gb) = (self.local(F32), self.local(F32));
        let place = Place::Alloc {
            alloc: aa,
            index: at_a,
        };
        self.out.push(Stmt::Load { local: ga, place });
        let place = Place::Alloc {
            alloc: ab,
            index: at_b,
        };
        self.out.push(Stmt::Load { local: gb, place });
        let init = combine(
            TileReduce::Prod,
            ScalarExpr::Local(ga),
            ScalarExpr::Local(gb),
        );
        let prod = self.local(F32);
        self.out.push(Stmt::Let { local: prod, init });
        let Some(sum) = acc else {
            return ScalarExpr::Local(prod);
        };
        let init = combine(TileReduce::Sum, sum, ScalarExpr::Local(prod));
        let step = self.local(F32);
        self.out.push(Stmt::Let { local: step, init });
        ScalarExpr::Local(step)
    }

    /// A new `Shared` array of one tile of `f32`.
    fn shared_f32(&mut self, tag: &str) -> u32 {
        let alloc = u32::try_from(self.allocs.len()).unwrap_or(u32::MAX);
        self.allocs.push(AllocDecl::new(
            format!("tile_dot_{tag}_{alloc}"),
            MemorySpace::Shared,
            F32,
            Extent::Static(self.p.tile),
        ));
        alloc
    }

    /// The columns of `e`'s tile.
    fn cols_of(&self, e: &TileExpr) -> Result<u32, TileError> {
        Ok(resolve(self.p, shape_of(self.p, &self.shapes, e)?))
    }

    /// A transpose: one `Shared` array holds the operand in element order (one write phase), a `Barrier`, then each element of
    /// the result reads the operand's element at the swapped index (one read phase), then a `Barrier` so the array is free again.
    /// The result has `rows` columns where the operand has `cols`.
    fn transpose(&mut self, x: &[ScalarExpr], cols: u32, elem: ElementKind) -> Vec<ScalarExpr> {
        let alloc = u32::try_from(self.allocs.len()).unwrap_or(u32::MAX);
        self.allocs.push(AllocDecl::new(
            format!("tile_trans_{alloc}"),
            MemorySpace::Shared,
            elem,
            Extent::Static(self.p.tile),
        ));
        for (e, v) in self.arange().into_iter().zip(x) {
            self.out.push(Stmt::Store {
                place: Place::Alloc { alloc, index: e },
                value: v.clone(),
            });
        }
        self.barrier();
        let rows = ScalarExpr::ConstInt(i128::from(self.p.tile / cols), U32);
        let width = ScalarExpr::ConstInt(i128::from(cols), U32);
        let mut result = Vec::new();
        for d in self.arange() {
            // result row `d / rows`, column `d - (d / rows) * rows`; the operand's element is at (column, row)
            let row = ScalarExpr::Div(Box::new(d.clone()), Box::new(rows.clone()));
            let back = ScalarExpr::Mul(Box::new(row.clone()), Box::new(rows.clone()));
            let col = ScalarExpr::Sub(Box::new(d), Box::new(back));
            let index = ScalarExpr::Add(
                Box::new(ScalarExpr::Mul(Box::new(col), Box::new(width.clone()))),
                Box::new(row),
            );
            let got = self.local(elem);
            self.out.push(Stmt::Load {
                local: got,
                place: Place::Alloc { alloc, index },
            });
            result.push(ScalarExpr::Local(got));
        }
        self.barrier();
        result
    }

    /// Element `e` of the tile lives in slot `e / block` of thread `e % block`: slot `j` of thread `t` is element `t + j * block`.
    fn arange(&self) -> Vec<ScalarExpr> {
        let block = i128::from(self.p.block);
        (0..i128::from(self.slots))
            .map(|j| {
                let base = ScalarExpr::ConstInt(j * block, U32);
                ScalarExpr::Add(Box::new(tid()), Box::new(base))
            })
            .collect()
    }

    fn scalar(&self, i: u32) -> Result<Vec<ScalarExpr>, TileError> {
        let local = self.scalar_local.get(i as usize).copied().flatten();
        let local = local.ok_or(TileError::Malformed(
            "a scalar read of a non-scalar parameter",
        ))?;
        Ok(vec![ScalarExpr::Local(local); self.slots as usize])
    }

    fn arith(
        &mut self,
        op: &TileExpr,
        a: &TileExpr,
        b: &TileExpr,
    ) -> Result<Vec<ScalarExpr>, TileError> {
        let (x, y) = (self.slots_of(a)?, self.slots_of(b)?);
        Ok(zip_slots(x, y, |a, b| {
            let (a, b) = (Box::new(a), Box::new(b));
            match op {
                TileExpr::Add(..) => ScalarExpr::Add(a, b),
                TileExpr::Sub(..) => ScalarExpr::Sub(a, b),
                _ => ScalarExpr::Mul(a, b),
            }
        }))
    }

    /// One `MaskedLoad` per slot.
    fn load(
        &mut self,
        buffer: u32,
        offsets: &TileExpr,
        mask: Option<&TileExpr>,
        other: f32,
    ) -> Result<Vec<ScalarExpr>, TileError> {
        let off = self.slots_of(offsets)?;
        let live = self.mask_slots(mask)?;
        let mut out = Vec::with_capacity(off.len());
        for (off, live) in off.into_iter().zip(live) {
            let local = self.local(F32);
            self.out.push(Stmt::MaskedLoad {
                local,
                place: Place::Logical {
                    buffer,
                    coords: vec![off],
                },
                mask: live,
                fill: ScalarExpr::Const(f64::from(other)),
            });
            out.push(ScalarExpr::Local(local));
        }
        Ok(out)
    }

    fn mask_slots(&mut self, mask: Option<&TileExpr>) -> Result<Vec<ScalarExpr>, TileError> {
        match mask {
            Some(m) => self.slots_of(m),
            None => Ok(vec![ScalarExpr::ConstInt(1, U32); self.slots as usize]),
        }
    }

    /// The row (`e / cols`) or column (`e - row * cols`) of each slot's element.
    fn row_or_col(&self, row: bool, cols: u32) -> Vec<ScalarExpr> {
        let cols = ScalarExpr::ConstInt(i128::from(cols), U32);
        self.arange()
            .into_iter()
            .map(|e| {
                let r = ScalarExpr::Div(Box::new(e.clone()), Box::new(cols.clone()));
                if row {
                    r
                } else {
                    let back = ScalarExpr::Mul(Box::new(r), Box::new(cols.clone()));
                    ScalarExpr::Sub(Box::new(e), Box::new(back))
                }
            })
            .collect()
    }

    /// An axis reduction: every slot is written to a `Shared` copy of the tile, a `Barrier` follows, and each element then folds
    /// its row (left to right) or column (top to bottom) from the copy, each step its own statement so each is rounded where it
    /// is written. An ordinary barrier, no barrier-carried reduction.
    fn axis_reduce(
        &mut self,
        op: TileReduce,
        rows_axis: bool,
        x: &[ScalarExpr],
        cols: u32,
    ) -> Vec<ScalarExpr> {
        let alloc = u32::try_from(self.allocs.len()).unwrap_or(u32::MAX);
        self.allocs.push(AllocDecl::new(
            format!("tile_axis_{alloc}"),
            MemorySpace::Shared,
            F32,
            Extent::Static(self.p.tile),
        ));
        let at = |i: ScalarExpr| Place::Alloc { alloc, index: i };
        for (e, v) in self.arange().into_iter().zip(x) {
            self.out.push(Stmt::Store {
                place: at(e),
                value: v.clone(),
            });
        }
        self.barrier();
        let rows = self.p.tile / cols;
        let (row, col) = (self.row_or_col(true, cols), self.row_or_col(false, cols));
        let n = if rows_axis { cols } else { rows };
        let mut result = Vec::new();
        for j in 0..self.slots as usize {
            let line = Line {
                alloc,
                n,
                cols,
                rows_axis,
                row: row[j].clone(),
                col: col[j].clone(),
            };
            result.push(self.fold_line(op, &line));
        }
        result
    }

    /// One element's fold over its line of the `Shared` copy: a load per position, then each step its own statement.
    fn fold_line(&mut self, op: TileReduce, line: &Line) -> ScalarExpr {
        let width = ScalarExpr::ConstInt(i128::from(line.cols), U32);
        let mut acc: Option<ScalarExpr> = None;
        for k in 0..line.n {
            let k = ScalarExpr::ConstInt(i128::from(k), U32);
            let index = if line.rows_axis {
                // row * cols + k
                let base = ScalarExpr::Mul(Box::new(line.row.clone()), Box::new(width.clone()));
                ScalarExpr::Add(Box::new(base), Box::new(k))
            } else {
                // k * cols + col
                let base = ScalarExpr::Mul(Box::new(k), Box::new(width.clone()));
                ScalarExpr::Add(Box::new(base), Box::new(line.col.clone()))
            };
            let got = self.local(F32);
            self.out.push(Stmt::Load {
                local: got,
                place: Place::Alloc {
                    alloc: line.alloc,
                    index,
                },
            });
            acc = Some(match acc {
                None => ScalarExpr::Local(got),
                Some(a) => {
                    let step = self.local(F32);
                    self.out.push(Stmt::Let {
                        local: step,
                        init: combine(op, a, ScalarExpr::Local(got)),
                    });
                    ScalarExpr::Local(step)
                }
            });
        }
        acc.unwrap_or(ScalarExpr::Const(0.0))
    }

    /// The `Shared` tree of a whole-tile reduction `op`, in the order the module documents.
    fn reduce(&mut self, op: TileReduce, x: &[ScalarExpr]) -> Vec<ScalarExpr> {
        let alloc = u32::try_from(self.allocs.len()).unwrap_or(u32::MAX);
        self.allocs.push(AllocDecl::new(
            format!("tile_sum_{alloc}"),
            MemorySpace::Shared,
            F32,
            Extent::Static(self.p.block),
        ));
        let at = |i: ScalarExpr| Place::Alloc { alloc, index: i };
        // a thread's own slots, in order; each add is its own statement, so each is rounded to `f32` where the stated order puts it
        let mut partial = x[0].clone();
        for s in &x[1..] {
            let step = self.local(F32);
            self.out.push(Stmt::Let {
                local: step,
                init: combine(op, partial, s.clone()),
            });
            partial = ScalarExpr::Local(step);
        }
        self.out.push(Stmt::Store {
            place: at(tid()),
            value: partial,
        });
        self.barrier();
        self.halving(op, alloc);
        let r = self.local(F32);
        self.out.push(Stmt::Load {
            local: r,
            place: at(ScalarExpr::ConstInt(0, U32)),
        });
        vec![ScalarExpr::Local(r); self.slots as usize]
    }

    /// `sh[t] += sh[t + s]` for `t < s`, for `s = block / 2, ..., 1`, a barrier after each.
    fn halving(&mut self, op: TileReduce, alloc: u32) {
        let at = |i: ScalarExpr| Place::Alloc { alloc, index: i };
        let (a, b) = (self.local(F32), self.local(F32));
        let mut s = self.p.block / 2;
        while s >= 1 {
            let step = ScalarExpr::ConstInt(i128::from(s), U32);
            let then = vec![
                Stmt::Load {
                    local: a,
                    place: at(tid()),
                },
                Stmt::Load {
                    local: b,
                    place: at(ScalarExpr::Add(Box::new(tid()), Box::new(step.clone()))),
                },
                Stmt::Store {
                    place: at(tid()),
                    value: combine(op, ScalarExpr::Local(a), ScalarExpr::Local(b)),
                },
            ];
            self.out.push(Stmt::If {
                cond: bin(BinaryOp::CmpLt, tid(), step),
                then: Block(then),
                els: Block(vec![]),
            });
            self.barrier();
            s /= 2;
        }
    }

    fn barrier(&mut self) {
        self.out.push(Stmt::Barrier {
            scope: Scope::Block,
            kind: BarrierKind::Full,
        });
    }

    fn stmt(&mut self, s: &TileStmt) -> Result<(), TileError> {
        match s {
            TileStmt::Let(v, e) => {
                let exprs = self.slots_of(e)?;
                let kind = kind_of(self.p, &self.kinds, e)?;
                let shape = shape_of(self.p, &self.shapes, e)?;
                *var_slot(&mut self.kinds, *v) = Some(kind);
                if self.shapes.len() <= *v as usize {
                    self.shapes.resize(*v as usize + 1, FLAT);
                }
                self.shapes[*v as usize] = shape;
                if self.vars.len() <= *v as usize {
                    self.vars.resize(*v as usize + 1, None);
                }
                self.vars[*v as usize] = Some(exprs);
            }
            TileStmt::Store {
                buffer,
                offsets,
                value,
                mask,
            } => {
                let (off, val) = (self.slots_of(offsets)?, self.slots_of(value)?);
                let live = self.mask_slots(mask.as_ref())?;
                for j in 0..self.slots as usize {
                    self.out.push(Stmt::MaskedStore {
                        place: Place::Logical {
                            buffer: *buffer,
                            coords: vec![off[j].clone()],
                        },
                        value: val[j].clone(),
                        mask: live[j].clone(),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Lower `p` to a thread-layer kernel launched over `grid` blocks of `p.block` threads. The result is an ordinary [`KernelFn`]
/// that every emitter lowers as it lowers any kernel.
///
/// # Errors
/// [`TileError::Malformed`] for an ill-formed program, [`TileError::Declined`] for `dot`.
pub fn lower_block_spmd(p: &TileProgram, grid: u32) -> Result<KernelFn, TileError> {
    lower_block_spmd_dot(p, grid, DotForm::SharedLoop)
}

/// [`lower_block_spmd`] with the form a `Dot` is lowered to.
///
/// # Errors
/// As [`lower_block_spmd`].
pub fn lower_block_spmd_dot(
    p: &TileProgram,
    grid: u32,
    dot: DotForm,
) -> Result<KernelFn, TileError> {
    check_tile_program(p)?;
    let mut l = Lower {
        p,
        dot,
        slots: p.tile / p.block,
        locals: Vec::new(),
        allocs: Vec::new(),
        out: Vec::new(),
        vars: Vec::new(),
        kinds: Vec::new(),
        shapes: Vec::new(),
        scalar_local: vec![None; p.params.len()],
    };
    let mut params = Vec::new();
    for (i, tp) in p.params.iter().enumerate() {
        match tp {
            TileParam::Buffer { name, role } => {
                params.push(Param::buffer(name.clone(), F32, *role, Some(1)));
            }
            TileParam::Scalar { name } => {
                let local = l.local(U32);
                l.scalar_local[i] = Some(local);
                params.push(Param::scalar(name.clone(), U32, local));
            }
        }
    }
    for s in &p.body {
        l.stmt(s)?;
    }
    let k = KernelFn::new(p.name.clone(), F32, params, l.locals, Block(l.out))
        .with_launch(LaunchShape::new([p.block, 1, 1], [grid, 1, 1]))
        .with_allocs(l.allocs);
    check_kernel(&k)
        .map_err(|_| TileError::Malformed("the lowered kernel failed its own check"))?;
    Ok(k)
}
