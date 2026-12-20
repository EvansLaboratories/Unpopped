// SPDX-License-Identifier: MIT OR Apache-2.0
//! The reference interpreter of a [`TileProgram`](super::TileProgram): the program run directly on arrays.

use super::{
    FLAT, Shape, TileError, TileExpr, TileProgram, TileReduce, TileStmt, check_tile_program,
    resolve, shape_of,
};

/// An argument of [`interpret`].
#[derive(Clone, Debug, PartialEq)]
pub enum TileArg {
    /// An `f32` buffer.
    Buffer(Vec<f32>),
    /// A `u32` scalar.
    Scalar(u32),
}

#[derive(Clone, Debug)]
enum Tile {
    F(Vec<f32>),
    U(Vec<u32>),
    B(Vec<bool>),
}

fn out_of_range() -> TileError {
    TileError::Malformed("an access outside its buffer where the mask holds")
}

/// What one block's evaluation reads: the program, the bound tiles, the arguments and the block's program id.
struct Cx<'a> {
    p: &'a TileProgram,
    vars: &'a [Option<Tile>],
    shapes: &'a [Shape],
    args: &'a [TileArg],
    pid: u32,
}

impl Cx<'_> {
    /// The columns of `e`'s tile.
    fn cols_of(&self, e: &TileExpr) -> Result<usize, TileError> {
        Ok(resolve(self.p, shape_of(self.p, self.shapes, e)?) as usize)
    }

    fn n(&self) -> usize {
        self.p.tile as usize
    }

    fn eval(&self, e: &TileExpr) -> Result<Tile, TileError> {
        use TileExpr as X;
        let n = self.n();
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
            X::Arange => Tile::U((0..self.p.tile).collect()),
            X::ProgramId => Tile::U(vec![self.pid; n]),
            X::Scalar(i) => match self.args.get(*i as usize) {
                Some(TileArg::Scalar(v)) => Tile::U(vec![*v; n]),
                _ => {
                    return Err(TileError::Malformed(
                        "a scalar read of a non-scalar argument",
                    ));
                }
            },
            X::ConstF(c) => Tile::F(vec![*c; n]),
            X::ConstU(c) => Tile::U(vec![*c; n]),
            X::Add(a, b) | X::Sub(a, b) | X::Mul(a, b) => self.arith(e, a, b)?,
            X::Lt(a, b) => self.lt(a, b)?,
            X::Where(c, a, b) => self.where_(c, a, b)?,
            X::Load {
                buffer,
                offsets,
                mask,
                other,
            } => self.load(*buffer, offsets, mask.as_deref(), *other)?,
            X::Row => Tile::U((0..self.p.tile).map(|i| i / self.p.cols).collect()),
            X::Col => Tile::U((0..self.p.tile).map(|i| i % self.p.cols).collect()),
            X::RowReduce(op, a) | X::ColReduce(op, a) => match self.eval(a)? {
                Tile::F(x) => Tile::F(axis_fold(
                    *op,
                    matches!(e, X::RowReduce(..)),
                    &x,
                    self.cols_of(a)?,
                )),
                _ => {
                    return Err(TileError::Malformed(
                        "an axis reduction of a tile that is not `f32`",
                    ));
                }
            },
            X::Sum(a) | X::Max(a) | X::Min(a) | X::Prod(a) => match self.eval(a)? {
                Tile::F(x) => Tile::F(vec![
                    tree_fold(
                        e.whole_reduction().unwrap_or(TileReduce::Sum),
                        &x,
                        self.p.block as usize
                    );
                    n
                ]),
                _ => {
                    return Err(TileError::Malformed(
                        "a whole-tile reduction of a tile that is not `f32`",
                    ));
                }
            },
            X::Trans(a) => {
                let cols = self.cols_of(a)?;
                match self.eval(a)? {
                    Tile::F(x) => Tile::F(transpose(&x, cols)),
                    Tile::U(x) => Tile::U(transpose(&x, cols)),
                    Tile::B(_) => {
                        return Err(TileError::Malformed("a transpose of a predicate tile"));
                    }
                }
            }
            X::Dot(a, b) => match (self.eval(a)?, self.eval(b)?) {
                (Tile::F(x), Tile::F(y)) => Tile::F(dot(&x, &y, self.cols_of(e)?)),
                _ => {
                    return Err(TileError::Malformed(
                        "a tile product of tiles that are not `f32`",
                    ));
                }
            },
        })
    }

    fn arith(&self, op: &TileExpr, a: &TileExpr, b: &TileExpr) -> Result<Tile, TileError> {
        Ok(match (self.eval(a)?, self.eval(b)?) {
            (Tile::F(x), Tile::F(y)) => Tile::F(zip(&x, &y, |a, b| arith_f(op, a, b))),
            (Tile::U(x), Tile::U(y)) => Tile::U(zip(&x, &y, |a, b| arith_u(op, a, b))),
            _ => return Err(TileError::Malformed("an arithmetic kind mismatch")),
        })
    }

    fn lt(&self, a: &TileExpr, b: &TileExpr) -> Result<Tile, TileError> {
        Ok(match (self.eval(a)?, self.eval(b)?) {
            (Tile::F(x), Tile::F(y)) => Tile::B(zip(&x, &y, |a, b| a < b)),
            (Tile::U(x), Tile::U(y)) => Tile::B(zip(&x, &y, |a, b| a < b)),
            _ => return Err(TileError::Malformed("a comparison kind mismatch")),
        })
    }

    fn where_(&self, c: &TileExpr, a: &TileExpr, b: &TileExpr) -> Result<Tile, TileError> {
        let Tile::B(c) = self.eval(c)? else {
            return Err(TileError::Malformed(
                "a `where` condition that is not a predicate",
            ));
        };
        Ok(match (self.eval(a)?, self.eval(b)?) {
            (Tile::F(x), Tile::F(y)) => Tile::F(pick(&c, &x, &y)),
            (Tile::U(x), Tile::U(y)) => Tile::U(pick(&c, &x, &y)),
            _ => return Err(TileError::Malformed("a `where` kind mismatch")),
        })
    }

    fn load(
        &self,
        buffer: u32,
        offsets: &TileExpr,
        mask: Option<&TileExpr>,
        other: f32,
    ) -> Result<Tile, TileError> {
        let Some(TileArg::Buffer(data)) = self.args.get(buffer as usize) else {
            return Err(TileError::Malformed("a load of a non-buffer argument"));
        };
        let Tile::U(off) = self.eval(offsets)? else {
            return Err(TileError::Malformed("offsets that are not `u32`"));
        };
        let live = self.mask(mask)?;
        let mut out = Vec::with_capacity(self.n());
        for i in 0..self.n() {
            out.push(if live[i] {
                *data.get(off[i] as usize).ok_or_else(out_of_range)?
            } else {
                other
            });
        }
        Ok(Tile::F(out))
    }

    /// The per-element predicate of an optional mask (every element, with none).
    fn mask(&self, mask: Option<&TileExpr>) -> Result<Vec<bool>, TileError> {
        match mask {
            None => Ok(vec![true; self.n()]),
            Some(m) => match self.eval(m)? {
                Tile::B(b) => Ok(b),
                _ => Err(TileError::Malformed("a mask that is not a predicate")),
            },
        }
    }
}

/// The transpose of a row-major tile of `cols` columns: element `d` of the result (of `rows` columns) is the operand's element
/// at row `d % rows`, column `d / rows`.
fn transpose<T: Copy>(x: &[T], cols: usize) -> Vec<T> {
    let rows = x.len() / cols;
    (0..x.len())
        .map(|d| x[(d % rows) * cols + d / rows])
        .collect()
}

/// The product of two row-major `n x n` tiles: element `[i, j]` folds `x[i, k] * y[k, j]` over `k` from 0, left to right, each
/// product rounded before the add, the first product taken as it is.
fn dot(x: &[f32], y: &[f32], n: usize) -> Vec<f32> {
    (0..n * n)
        .map(|d| {
            let (i, j) = (d / n, d % n);
            (1..n).fold(x[i * n] * y[j], |acc, k| acc + x[i * n + k] * y[k * n + j])
        })
        .collect()
}

/// `c ? x : y` per element.
fn pick<T: Copy>(c: &[bool], x: &[T], y: &[T]) -> Vec<T> {
    (0..c.len())
        .map(|i| if c[i] { x[i] } else { y[i] })
        .collect()
}

fn zip<T: Copy, R>(x: &[T], y: &[T], f: impl Fn(T, T) -> R) -> Vec<R> {
    x.iter().zip(y).map(|(a, b)| f(*a, *b)).collect()
}

fn arith_f(e: &TileExpr, a: f32, b: f32) -> f32 {
    match e {
        TileExpr::Add(..) => a + b,
        TileExpr::Sub(..) => a - b,
        _ => a * b,
    }
}

fn arith_u(e: &TileExpr, a: u32, b: u32) -> u32 {
    match e {
        TileExpr::Add(..) => a.wrapping_add(b),
        TileExpr::Sub(..) => a.wrapping_sub(b),
        _ => a.wrapping_mul(b),
    }
}

/// The stated tree order of a whole-tile sum over `block` threads: each thread adds its own slots in order (element `t`, then
/// `t + block`, ...), then the threads add pairwise by halving; the result is thread 0's.
/// One step of a whole-tile reduction, `a` the operand earlier in the tree. `Max`/`Min` follow the IR rule: a NaN wins (the first
/// one), and on a tie, `-0.0` against `+0.0` included, `a` is kept.
fn fold(op: TileReduce, a: f32, b: f32) -> f32 {
    let keep_a = |better: bool| {
        if a.is_nan() || b.is_nan() {
            a.is_nan()
        } else {
            better
        }
    };
    match op {
        TileReduce::Max => {
            if keep_a(a >= b) {
                a
            } else {
                b
            }
        }
        TileReduce::Min => {
            if keep_a(a <= b) {
                a
            } else {
                b
            }
        }
        TileReduce::Prod => a * b,
        TileReduce::Sum => a + b,
    }
}

/// An axis reduction of a row-major tile of `cols` columns, in the stated sequential order (left to right along a row, top to
/// bottom down a column), the result on every element of the row or column.
fn axis_fold(op: TileReduce, rows_axis: bool, x: &[f32], cols: usize) -> Vec<f32> {
    let rows = x.len() / cols;
    let mut out = vec![0.0; x.len()];
    if rows_axis {
        for r in 0..rows {
            let line = &x[r * cols..(r + 1) * cols];
            let acc = line[1..].iter().fold(line[0], |a, v| fold(op, a, *v));
            out[r * cols..(r + 1) * cols].fill(acc);
        }
    } else {
        for c in 0..cols {
            let acc = (1..rows).fold(x[c], |a, r| fold(op, a, x[r * cols + c]));
            for r in 0..rows {
                out[r * cols + c] = acc;
            }
        }
    }
    out
}

/// The whole-tile reduction `op` in the stated order: a thread folds its own slots in order, then the threads fold pairwise by
/// halving.
fn tree_fold(op: TileReduce, x: &[f32], block: usize) -> f32 {
    let mut sh: Vec<f32> = (0..block)
        .map(|t| {
            let mut acc = x[t];
            let mut j = t + block;
            while j < x.len() {
                acc = fold(op, acc, x[j]);
                j += block;
            }
            acc
        })
        .collect();
    let mut s = block / 2;
    while s >= 1 {
        for t in 0..s {
            sh[t] = fold(op, sh[t], sh[t + s]);
        }
        s /= 2;
    }
    sh[0]
}

/// Run `p` directly on arrays: every program id `0..grid` in order, buffers updated in place. This is the reference the lowered
/// kernel is compared with.
///
/// # Errors
/// A malformed or declined program, an argument that does not fit its parameter, or an access outside a buffer where its mask
/// holds.
pub fn interpret(p: &TileProgram, grid: u32, args: &mut [TileArg]) -> Result<(), TileError> {
    check_tile_program(p)?;
    if args.len() != p.params.len() {
        return Err(TileError::Malformed("one argument per parameter"));
    }
    for pid in 0..grid {
        run_block(p, pid, args)?;
    }
    Ok(())
}

/// Bind tile variable `v` to a tile and its shape.
fn bind(vars: &mut Vec<Option<Tile>>, shapes: &mut Vec<Shape>, v: u32, (t, shape): (Tile, Shape)) {
    if vars.len() <= v as usize {
        vars.resize(v as usize + 1, None);
        shapes.resize(v as usize + 1, FLAT);
    }
    vars[v as usize] = Some(t);
    shapes[v as usize] = shape;
}

/// One block's statements, in order.
fn run_block(p: &TileProgram, pid: u32, args: &mut [TileArg]) -> Result<(), TileError> {
    let mut vars: Vec<Option<Tile>> = Vec::new();
    let mut shapes: Vec<Shape> = Vec::new();
    for s in &p.body {
        match s {
            TileStmt::Let(v, e) => {
                let t = Cx {
                    p,
                    vars: &vars,
                    shapes: &shapes,
                    args,
                    pid,
                }
                .eval(e)?;
                let shape = shape_of(p, &shapes, e)?;
                bind(&mut vars, &mut shapes, *v, (t, shape));
            }
            TileStmt::Store {
                buffer,
                offsets,
                value,
                mask,
            } => {
                let cx = Cx {
                    p,
                    vars: &vars,
                    shapes: &shapes,
                    args,
                    pid,
                };
                let (Tile::U(off), Tile::F(val)) = (cx.eval(offsets)?, cx.eval(value)?) else {
                    return Err(TileError::Malformed(
                        "offsets that are not `u32` or a value that is not `f32`",
                    ));
                };
                let live = cx.mask(mask.as_ref())?;
                let Some(TileArg::Buffer(data)) = args.get_mut(*buffer as usize) else {
                    return Err(TileError::Malformed("a store to a non-buffer argument"));
                };
                for i in (0..p.tile as usize).filter(|i| live[*i]) {
                    *data.get_mut(off[i] as usize).ok_or_else(out_of_range)? = val[i];
                }
            }
        }
    }
    Ok(())
}
