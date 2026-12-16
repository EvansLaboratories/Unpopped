// SPDX-License-Identifier: MIT OR Apache-2.0
//! A block-level program and its lowering to the thread layer (ROADMAP U65, option B, slice 1; `docs/options-u65-block-spmd.md`).
//!
//! A [`TileProgram`] is one **block's** program: its values are **tiles** of one length (`tile` elements), not per-thread scalars.
//! [`lower_block_spmd`] turns it into an ordinary [`KernelFn`] (no new statement, no new expression node, no emitter change), and
//! [`interpret`] runs it directly on arrays: the lowered kernel on the launch oracle must equal the interpreter.
//!
//! **The first slice is deliberately small.** One rank-1 tile shape per program, one blocked layout (element `e` of a tile lives in
//! slot `e / block` of thread `e % block`, so neighbouring elements sit in neighbouring threads), element-wise operations and
//! `where`, a masked load and store, and a whole-tile `sum` as a `Shared` tree with a `Barrier`. **The order of that tree is part of
//! the answer and is stated:** a thread first adds its own slots in order (slot 0, then 1, ...), then the threads add pairwise by
//! halving (`sh[t] += sh[t + s]` for `s = block / 2, block / 4, ..., 1`), and the result is `sh[0]`, read by every thread.
//! **A tile is a value**, not a view of a tensor: there is no operator that decomposes a tensor into tiles, and no layout is
//! assigned, converted or propagated. `dot` and `trans` exist so a front end can say them, and are declined by name.
//!
//! **Why every add of the sum is its own statement.** The launch oracle evaluates an expression at `f64` and rounds once per
//! statement (`kernel_eval`'s `settle`), as serial C does for a `float` variable. A nested `(a + b) + c` is therefore not the same
//! `f32` answer as `a + b` then `+ c`; the stated order is only the stated order if each step is rounded where it is written, so
//! the lowering binds each step to a local. A test with data where the two differ guards it.

use crate::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use crate::ir::{BinaryOp, ScalarExpr};
use crate::kernel::{
    BarrierKind, Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel,
};
use unpopped_vocab::ElementKind;

const F32: ElementKind = ElementKind::F32;
const U32: ElementKind = ElementKind::U32;

/// The kind of a tile's elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileKind {
    /// `f32` data.
    F32,
    /// `u32` indices and sizes.
    U32,
    /// A predicate (a comparison's result): only a mask or a `where` condition takes one.
    Bool,
}

/// A parameter of a [`TileProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileParam {
    /// An `f32` buffer.
    Buffer {
        /// Name, for diagnostics.
        name: String,
        /// What the program does with it.
        role: BufferRole,
    },
    /// A `u32` scalar, the same for every element.
    Scalar {
        /// Name, for diagnostics.
        name: String,
    },
}

/// A tile value.
#[derive(Clone, Debug, PartialEq)]
pub enum TileExpr {
    /// A tile bound by [`TileStmt::Let`].
    Var(u32),
    /// `0, 1, ..., tile - 1` (`u32`).
    Arange,
    /// The block's index along the grid's first axis, on every element (`u32`).
    ProgramId,
    /// A scalar parameter (by parameter index), on every element (`u32`).
    Scalar(u32),
    /// An `f32` constant on every element.
    ConstF(f32),
    /// A `u32` constant on every element.
    ConstU(u32),
    /// Element-wise sum (both `f32` or both `u32`).
    Add(Box<TileExpr>, Box<TileExpr>),
    /// Element-wise difference.
    Sub(Box<TileExpr>, Box<TileExpr>),
    /// Element-wise product.
    Mul(Box<TileExpr>, Box<TileExpr>),
    /// Element-wise `a < b` (both `f32` or both `u32`), a predicate.
    Lt(Box<TileExpr>, Box<TileExpr>),
    /// Element-wise `where(cond, a, b)`.
    Where(Box<TileExpr>, Box<TileExpr>, Box<TileExpr>),
    /// `buffer[offsets]` where `mask` holds and `other` elsewhere; where the mask is false the memory is not touched.
    Load {
        /// The buffer parameter.
        buffer: u32,
        /// `u32` element offsets.
        offsets: Box<TileExpr>,
        /// The predicate, if any (every element loads without one).
        mask: Option<Box<TileExpr>>,
        /// The value where the mask is false.
        other: f32,
    },
    /// The sum of every element of an `f32` tile, in the stated tree order, on every element of the result.
    Sum(Box<TileExpr>),
    /// A matrix product of two tiles. **Declined by name** in this slice.
    Dot(Box<TileExpr>, Box<TileExpr>),
    /// A transpose. **Declined by name** in this slice (it needs a layout conversion).
    Trans(Box<TileExpr>),
}

/// A statement of a [`TileProgram`].
#[derive(Clone, Debug, PartialEq)]
pub enum TileStmt {
    /// Bind tile `var` to `value`.
    Let(u32, TileExpr),
    /// `buffer[offsets] = value` where `mask` holds; where it is false the memory is not touched.
    Store {
        /// The buffer parameter.
        buffer: u32,
        /// `u32` element offsets.
        offsets: TileExpr,
        /// The `f32` value.
        value: TileExpr,
        /// The predicate, if any.
        mask: Option<TileExpr>,
    },
}

/// One block's program over tiles of `tile` elements, run by `block` threads.
#[derive(Clone, Debug, PartialEq)]
pub struct TileProgram {
    /// Name, for the lowered kernel.
    pub name: String,
    /// Buffers and scalars, in launch order.
    pub params: Vec<TileParam>,
    /// Threads per block: a power of two.
    pub block: u32,
    /// Elements per tile: a positive multiple of `block`.
    pub tile: u32,
    /// The statements.
    pub body: Vec<TileStmt>,
}

/// Why a program is refused, or an operation declined.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TileError {
    /// The program is ill-formed (the message names the rule).
    Malformed(&'static str),
    /// Well-formed, and an operation this slice does not lower (a named decline, not a defect).
    Declined(&'static str),
}

impl TileProgram {
    /// A program with no statements.
    #[must_use]
    pub fn new(name: impl Into<String>, params: Vec<TileParam>, block: u32, tile: u32) -> Self {
        Self {
            name: name.into(),
            params,
            block,
            tile,
            body: Vec::new(),
        }
    }
}

type Kinds = Vec<Option<TileKind>>;

fn var_slot(vars: &mut Kinds, v: u32) -> &mut Option<TileKind> {
    let i = v as usize;
    if vars.len() <= i {
        vars.resize(i + 1, None);
    }
    &mut vars[i]
}

/// The kind of `e`, or why it is refused.
fn kind_of(p: &TileProgram, vars: &Kinds, e: &TileExpr) -> Result<TileKind, TileError> {
    use TileExpr as X;
    let same = |a: &X, b: &X, why: &'static str| same_kind(p, vars, a, b, why);
    match e {
        X::Var(v) => vars
            .get(*v as usize)
            .copied()
            .flatten()
            .ok_or(TileError::Malformed(
                "a tile variable used before it is bound",
            )),
        X::Arange | X::ProgramId | X::ConstU(_) => Ok(TileKind::U32),
        X::Scalar(i) => match p.params.get(*i as usize) {
            Some(TileParam::Scalar { .. }) => Ok(TileKind::U32),
            _ => Err(TileError::Malformed(
                "a scalar read of a parameter that is not a scalar",
            )),
        },
        X::ConstF(_) => Ok(TileKind::F32),
        X::Add(a, b) | X::Sub(a, b) | X::Mul(a, b) => same(
            a,
            b,
            "an arithmetic operation on tiles of different kinds, or on a predicate",
        ),
        X::Lt(a, b) => {
            same(a, b, "a comparison of tiles of different kinds").map(|_| TileKind::Bool)
        }
        X::Where(c, a, b) => where_kind(p, vars, [c, a, b]),
        X::Load {
            buffer,
            offsets,
            mask,
            ..
        } => {
            buffer_param(p, *buffer, false)?;
            offsets_ok(p, vars, offsets, mask.as_deref())?;
            Ok(TileKind::F32)
        }
        X::Sum(a) => match kind_of(p, vars, a)? {
            TileKind::F32 => Ok(TileKind::F32),
            _ => Err(TileError::Malformed("a `sum` of a tile that is not `f32`")),
        },
        X::Dot(..) | X::Trans(_) => Err(declined(e)),
    }
}

/// A `where` over a predicate and two tiles of one kind.
fn where_kind(
    p: &TileProgram,
    vars: &Kinds,
    [c, a, b]: [&TileExpr; 3],
) -> Result<TileKind, TileError> {
    if kind_of(p, vars, c)? != TileKind::Bool {
        return Err(TileError::Malformed(
            "a `where` condition that is not a predicate",
        ));
    }
    same_kind(p, vars, a, b, "a `where` over tiles of different kinds")
}

/// The kind both operands share (`f32` or `u32`), or `why`.
fn same_kind(
    p: &TileProgram,
    vars: &Kinds,
    a: &TileExpr,
    b: &TileExpr,
    why: &'static str,
) -> Result<TileKind, TileError> {
    match (kind_of(p, vars, a)?, kind_of(p, vars, b)?) {
        (TileKind::F32, TileKind::F32) => Ok(TileKind::F32),
        (TileKind::U32, TileKind::U32) => Ok(TileKind::U32),
        _ => Err(TileError::Malformed(why)),
    }
}

/// The named decline of `dot` and of `trans`.
fn declined(e: &TileExpr) -> TileError {
    TileError::Declined(match e {
        TileExpr::Dot(..) => "dot: a matrix product of tiles is not lowered in this slice",
        _ => "trans: a transpose needs a layout conversion, which this slice does not do",
    })
}

fn buffer_param(p: &TileProgram, i: u32, store: bool) -> Result<(), TileError> {
    match p.params.get(i as usize) {
        Some(TileParam::Buffer { role, .. }) => {
            let ok = if store { role.writes() } else { role.reads() };
            if ok {
                Ok(())
            } else {
                Err(TileError::Malformed(if store {
                    "a store to a buffer that is not writable"
                } else {
                    "a load from a buffer that is not readable"
                }))
            }
        }
        _ => Err(TileError::Malformed(
            "a buffer access of a parameter that is not a buffer",
        )),
    }
}

fn offsets_ok(
    p: &TileProgram,
    vars: &Kinds,
    offsets: &TileExpr,
    mask: Option<&TileExpr>,
) -> Result<(), TileError> {
    if kind_of(p, vars, offsets)? != TileKind::U32 {
        return Err(TileError::Malformed("element offsets that are not `u32`"));
    }
    match mask {
        Some(m) if kind_of(p, vars, m)? != TileKind::Bool => {
            Err(TileError::Malformed("a mask that is not a predicate"))
        }
        _ => Ok(()),
    }
}

/// Check `p`: shape rules, then every statement's kinds. A [`TileError::Declined`] is a well-formed program this slice does not
/// lower.
///
/// # Errors
/// [`TileError::Malformed`] naming the rule, or [`TileError::Declined`].
pub fn check_tile_program(p: &TileProgram) -> Result<(), TileError> {
    if p.block == 0 || !p.block.is_power_of_two() {
        return Err(TileError::Malformed("the block size is not a power of two"));
    }
    if p.tile == 0 || p.tile % p.block != 0 {
        return Err(TileError::Malformed(
            "the tile length is not a positive multiple of the block size",
        ));
    }
    let mut vars: Kinds = Vec::new();
    for s in &p.body {
        match s {
            TileStmt::Let(v, e) => {
                let kind = kind_of(p, &vars, e)?;
                *var_slot(&mut vars, *v) = Some(kind);
            }
            TileStmt::Store {
                buffer,
                offsets,
                value,
                mask,
            } => {
                buffer_param(p, *buffer, true)?;
                offsets_ok(p, &vars, offsets, mask.as_ref())?;
                if kind_of(p, &vars, value)? != TileKind::F32 {
                    return Err(TileError::Malformed("a stored value that is not `f32`"));
                }
            }
        }
    }
    Ok(())
}

// ---- the reference interpreter ------------------------------------------------------------------------------------------------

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
    args: &'a [TileArg],
    pid: u32,
}

impl Cx<'_> {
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
            X::Sum(a) => match self.eval(a)? {
                Tile::F(x) => Tile::F(vec![tree_sum(&x, self.p.block as usize); n]),
                _ => return Err(TileError::Malformed("a `sum` of a tile that is not `f32`")),
            },
            X::Dot(..) | X::Trans(_) => return Err(declined(e)),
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
fn tree_sum(x: &[f32], block: usize) -> f32 {
    let mut sh: Vec<f32> = (0..block)
        .map(|t| {
            let mut acc = x[t];
            let mut j = t + block;
            while j < x.len() {
                acc += x[j];
                j += block;
            }
            acc
        })
        .collect();
    let mut s = block / 2;
    while s >= 1 {
        for t in 0..s {
            sh[t] += sh[t + s];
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

/// One block's statements, in order.
fn run_block(p: &TileProgram, pid: u32, args: &mut [TileArg]) -> Result<(), TileError> {
    let mut vars: Vec<Option<Tile>> = Vec::new();
    for s in &p.body {
        match s {
            TileStmt::Let(v, e) => {
                let t = Cx {
                    p,
                    vars: &vars,
                    args,
                    pid,
                }
                .eval(e)?;
                if vars.len() <= *v as usize {
                    vars.resize(*v as usize + 1, None);
                }
                vars[*v as usize] = Some(t);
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

// ---- the lowering -------------------------------------------------------------------------------------------------------------

struct Lower<'p> {
    p: &'p TileProgram,
    slots: u32,
    locals: Vec<LocalDecl>,
    allocs: Vec<AllocDecl>,
    out: Vec<Stmt>,
    /// Per tile variable, its per-slot scalar expressions.
    vars: Vec<Option<Vec<ScalarExpr>>>,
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
            X::Sum(a) => {
                let x = self.slots_of(a)?;
                self.sum(&x)
            }
            X::Dot(..) | X::Trans(_) => return Err(declined(e)),
        })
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

    /// The `Shared` tree of a whole-tile sum, in the order the module documents.
    fn sum(&mut self, x: &[ScalarExpr]) -> Vec<ScalarExpr> {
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
                init: ScalarExpr::Add(Box::new(partial), Box::new(s.clone())),
            });
            partial = ScalarExpr::Local(step);
        }
        self.out.push(Stmt::Store {
            place: at(tid()),
            value: partial,
        });
        self.barrier();
        self.halving(alloc);
        let r = self.local(F32);
        self.out.push(Stmt::Load {
            local: r,
            place: at(ScalarExpr::ConstInt(0, U32)),
        });
        vec![ScalarExpr::Local(r); self.slots as usize]
    }

    /// `sh[t] += sh[t + s]` for `t < s`, for `s = block / 2, ..., 1`, a barrier after each.
    fn halving(&mut self, alloc: u32) {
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
                    value: ScalarExpr::Add(
                        Box::new(ScalarExpr::Local(a)),
                        Box::new(ScalarExpr::Local(b)),
                    ),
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
/// [`TileError::Malformed`] for an ill-formed program, [`TileError::Declined`] for `dot` or `trans`.
pub fn lower_block_spmd(p: &TileProgram, grid: u32) -> Result<KernelFn, TileError> {
    check_tile_program(p)?;
    let mut l = Lower {
        p,
        slots: p.tile / p.block,
        locals: Vec::new(),
        allocs: Vec::new(),
        out: Vec::new(),
        vars: Vec::new(),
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
