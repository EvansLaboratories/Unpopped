// SPDX-License-Identifier: MIT OR Apache-2.0
//! A block-level program and its lowering to the thread layer (ROADMAP U65, option B, slice 1; `docs/options-u65-block-spmd.md`).
//!
//! A [`TileProgram`] is one **block's** program: its values are **tiles** of one length (`tile` elements), not per-thread scalars.
//! [`lower_block_spmd`] turns it into an ordinary [`KernelFn`](crate::kernel::KernelFn) (no new statement, no new expression node, no emitter change), and
//! [`interpret`] runs it directly on arrays: the lowered kernel on the launch oracle must equal the interpreter.
//!
//! **The first slice is deliberately small.** One rank-1 tile shape per program, one blocked layout (element `e` of a tile lives in
//! slot `e / block` of thread `e % block`, so neighbouring elements sit in neighbouring threads), element-wise operations and
//! `where`, a masked load and store, and a whole-tile `sum`, `max`, `min` or `prod` as a `Shared` tree with a `Barrier`. **The order of that tree is part of
//! the answer and is stated:** a thread first adds its own slots in order (slot 0, then 1, ...), then the threads add pairwise by
//! halving (`sh[t] += sh[t + s]` for `s = block / 2, block / 4, ..., 1`), and the result is `sh[0]`, read by every thread.
//! **A tile is a value**, not a view of a tensor: there is no operator that decomposes a tensor into tiles, and no layout is
//! assigned, converted or propagated. `dot` (slice 3) is a square `f32` product through `Shared`, any other shape is declined by name; `trans` (slice 2) is the one conversion, through `Shared`.
//!
//! **Why every add of the sum is its own statement.** The launch oracle evaluates an expression at `f64` and rounds once per
//! statement (`kernel_eval`'s `settle`), as serial C does for a `float` variable. A nested `(a + b) + c` is therefore not the same
//! `f32` answer as `a + b` then `+ c`; the stated order is only the stated order if each step is rounded where it is written, so
//! the lowering binds each step to a local. A test with data where the two differ guards it.

use crate::kernel::BufferRole;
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
    /// The largest element of an `f32` tile, on every element of the result, folded in the same stated tree order as [`Self::Sum`].
    /// **A NaN wins** (the first one in tree order); between two equal values, including `-0.0` and `+0.0`, the operand earlier in
    /// the tree is kept: the IR's `Max` rule.
    Max(Box<TileExpr>),
    /// The smallest element of an `f32` tile, as [`Self::Max`] (the IR's `Min` rule).
    Min(Box<TileExpr>),
    /// The product of every element of an `f32` tile, in the stated tree order of [`Self::Sum`].
    Prod(Box<TileExpr>),
    /// The row of each element (`u32`): element `e` of a tile of `cols` columns is in row `e / cols`.
    Row,
    /// The column of each element (`u32`): `e % cols`.
    Col,
    /// Each element becomes the reduction of its **row**, folded left to right from column 0 (a stated sequential order, not a
    /// tree), on every element of that row. The result has the shape of the operand (an `f32` tile).
    RowReduce(TileReduce, Box<TileExpr>),
    /// Each element becomes the reduction of its **column**, folded top to bottom from row 0, on every element of that column.
    ColReduce(TileReduce, Box<TileExpr>),
    /// A matrix product of two square `f32` tiles of `n x n` (the tile length is `n * n`): element `[i, j]` is the sum over `k` of
    /// `a[i, k] * b[k, j]`, folded **left to right from `k = 0`**, each product rounded before it is added (no fused multiply-add),
    /// the first product taken as it is (no zero seed). Any other shape is **declined by name**. The lowering is two `Shared`
    /// arrays, a `Barrier` and a read loop.
    Dot(Box<TileExpr>, Box<TileExpr>),
    /// A transpose: a tile of `rows x cols` becomes one of `cols x rows` (`f32` or `u32`). The lowering is one `Shared` array
    /// written in element order, a `Barrier`, read at the swapped index, then a `Barrier`; there is no choice of layout.
    Trans(Box<TileExpr>),
}

/// How a reduction combines two elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileReduce {
    /// Sum.
    Sum,
    /// Largest: a NaN wins (the first), and a tie keeps the earlier operand (the IR's `Max`).
    Max,
    /// Smallest, as `Max` (the IR's `Min`).
    Min,
    /// Product.
    Prod,
}

impl TileExpr {
    /// The reduction a whole-tile `Sum`, `Max`, `Min` or `Prod` stands for.
    pub(crate) fn whole_reduction(&self) -> Option<TileReduce> {
        match self {
            Self::Sum(_) => Some(TileReduce::Sum),
            Self::Max(_) => Some(TileReduce::Max),
            Self::Min(_) => Some(TileReduce::Min),
            Self::Prod(_) => Some(TileReduce::Prod),
            _ => None,
        }
    }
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
    /// Columns of the tile, which is `tile / cols` rows of `cols` elements in row-major order (element `e` is row `e / cols`,
    /// column `e % cols`). A positive divisor of `tile`; [`TileProgram::new`] sets it to `tile` (one row).
    pub cols: u32,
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
            cols: tile,
            body: Vec::new(),
        }
    }

    /// The same program with a tile of `cols` columns.
    #[must_use]
    pub fn with_cols(mut self, cols: u32) -> Self {
        self.cols = cols;
        self
    }
}

pub(super) type Kinds = Vec<Option<TileKind>>;

pub(super) fn var_slot(vars: &mut Kinds, v: u32) -> &mut Option<TileKind> {
    let i = v as usize;
    if vars.len() <= i {
        vars.resize(i + 1, None);
    }
    &mut vars[i]
}

/// The kind of `e`, or why it is refused.
pub(super) fn kind_of(p: &TileProgram, vars: &Kinds, e: &TileExpr) -> Result<TileKind, TileError> {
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
        X::Scalar(i) => scalar_kind(p, *i),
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
        } => load_kind(p, vars, *buffer, offsets, mask.as_deref()),
        X::Sum(a) | X::Max(a) | X::Min(a) | X::Prod(a) => f32_only(
            p,
            vars,
            a,
            "a whole-tile reduction of a tile that is not `f32`",
        ),
        X::Row | X::Col => Ok(TileKind::U32),
        X::RowReduce(_, a) | X::ColReduce(_, a) => {
            f32_only(p, vars, a, "an axis reduction of a tile that is not `f32`")
        }
        X::Trans(a) => match kind_of(p, vars, a)? {
            TileKind::Bool => Err(TileError::Malformed(
                "a transpose of a predicate tile (turn it into a value with `where` first)",
            )),
            k => Ok(k),
        },
        X::Dot(a, b) => {
            let both = (kind_of(p, vars, a)?, kind_of(p, vars, b)?);
            if both != (TileKind::F32, TileKind::F32) {
                return Err(TileError::Malformed(
                    "a tile product of tiles that are not `f32`",
                ));
            }
            Ok(TileKind::F32)
        }
    }
}

fn load_kind(
    p: &TileProgram,
    vars: &Kinds,
    buffer: u32,
    offsets: &TileExpr,
    mask: Option<&TileExpr>,
) -> Result<TileKind, TileError> {
    buffer_param(p, buffer, false)?;
    offsets_ok(p, vars, offsets, mask)?;
    Ok(TileKind::F32)
}

fn scalar_kind(p: &TileProgram, i: u32) -> Result<TileKind, TileError> {
    match p.params.get(i as usize) {
        Some(TileParam::Scalar { .. }) => Ok(TileKind::U32),
        _ => Err(TileError::Malformed(
            "a scalar read of a parameter that is not a scalar",
        )),
    }
}

/// `f32` when `a` is an `f32` tile, else `why`.
fn f32_only(
    p: &TileProgram,
    vars: &Kinds,
    a: &TileExpr,
    why: &'static str,
) -> Result<TileKind, TileError> {
    match kind_of(p, vars, a)? {
        TileKind::F32 => Ok(TileKind::F32),
        _ => Err(TileError::Malformed(why)),
    }
}

/// The shape of a tile, as its column count; [`FLAT`] for a tile with no shape of its own (an index, a constant, a scalar), which
/// takes the shape of whatever it meets.
pub(super) type Shape = u32;

/// The shape of a tile with none of its own.
pub(super) const FLAT: Shape = 0;

/// `s`, or the program's own shape when `s` is [`FLAT`].
pub(super) fn resolve(p: &TileProgram, s: Shape) -> Shape {
    if s == FLAT { p.cols } else { s }
}

fn meet(a: Shape, b: Shape) -> Result<Shape, TileError> {
    match (a, b) {
        (FLAT, s) | (s, FLAT) => Ok(s),
        (x, y) if x == y => Ok(x),
        _ => Err(TileError::Malformed(
            "tiles of different shapes meet in one operation (transpose one of them back)",
        )),
    }
}

/// The shape of `e`, or why two shapes cannot meet. `shapes` holds the shape of each bound tile variable.
pub(super) fn shape_of(
    p: &TileProgram,
    shapes: &[Shape],
    e: &TileExpr,
) -> Result<Shape, TileError> {
    use TileExpr as X;
    let sh = |a: &X| shape_of(p, shapes, a);
    Ok(match e {
        X::Var(v) => shapes.get(*v as usize).copied().unwrap_or(FLAT),
        X::Arange | X::ProgramId | X::Scalar(_) | X::ConstF(_) | X::ConstU(_) => FLAT,
        X::Row | X::Col => p.cols,
        X::Add(a, b) | X::Sub(a, b) | X::Mul(a, b) | X::Lt(a, b) => meet(sh(a)?, sh(b)?)?,
        X::Where(c, a, b) => meet(meet(sh(c)?, sh(a)?)?, sh(b)?)?,
        X::Load { offsets, mask, .. } => {
            let m = mask.as_deref().map_or(Ok(FLAT), sh)?;
            // data loaded through shapeless offsets is a tile of the program's own shape
            resolve(p, meet(sh(offsets)?, m)?)
        }
        X::Sum(a) | X::Max(a) | X::Min(a) | X::Prod(a) => {
            sh(a)?;
            FLAT
        }
        X::RowReduce(_, a) | X::ColReduce(_, a) => resolve(p, sh(a)?),
        X::Trans(a) => p.tile / resolve(p, sh(a)?),
        X::Dot(a, b) => {
            let s = resolve(p, meet(sh(a)?, sh(b)?)?);
            // one tile length for every tile: `M x K` times `K x N` fits only where all three are one square
            if s.checked_mul(s) != Some(p.tile) {
                return Err(declined(e));
            }
            s
        }
    })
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

/// The named decline of `dot`.
pub(super) fn declined(_: &TileExpr) -> TileError {
    TileError::Declined(
        "dot: a matrix product of tiles that are not square (rows = columns) is not lowered",
    )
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
    if p.cols == 0 || p.tile % p.cols != 0 {
        return Err(TileError::Malformed(
            "the tile length is not a multiple of the column count",
        ));
    }
    let mut vars: Kinds = Vec::new();
    let mut shapes: Vec<Shape> = Vec::new();
    for s in &p.body {
        match s {
            TileStmt::Let(v, e) => {
                let kind = kind_of(p, &vars, e)?;
                let shape = shape_of(p, &shapes, e)?;
                if shapes.len() <= *v as usize {
                    shapes.resize(*v as usize + 1, FLAT);
                }
                shapes[*v as usize] = shape;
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
                let m = mask
                    .as_ref()
                    .map_or(Ok(FLAT), |m| shape_of(p, &shapes, m))?;
                meet(
                    meet(shape_of(p, &shapes, offsets)?, shape_of(p, &shapes, value)?)?,
                    m,
                )?;
            }
        }
    }
    Ok(())
}

mod interp;
mod lower;

pub use interp::{TileArg, interpret};
pub use lower::{DotForm, lower_block_spmd, lower_block_spmd_dot};
