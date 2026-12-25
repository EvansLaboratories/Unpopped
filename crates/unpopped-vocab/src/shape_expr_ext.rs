// SPDX-License-Identifier: MIT OR Apache-2.0
//! The experimental shape-expression constructors `Tuple` (`0x0D`) and `Select` (`0x0E`) of KISS-Ops §6.20-0013 and
//! §6.20-0014, entered through the umbrella extension registry with Unpopped as owner (board 740).
//!
//! They are **not core**. [`crate::shape_expr::ShapeExpr`], [`crate::shape_expr::encode_shape`] and
//! [`crate::shape_expr::decode_shape`] are unchanged: a core encoder never emits `0x0D` or `0x0E`, and the core decoder
//! still declines them. [`ExtShape`] wraps a core shape and adds the two constructors, and its codec reads and writes them.
//!
//! A tuple is a list of shapes, not one shape, so it evaluates to a [`ShapeValue`], not to the flat `Vec<DimValue>` of
//! [`crate::shape_expr::eval_shape`]. It must not be accepted as consistent with a flat declared output shape
//! (KISS-CONTRACT-6.4-0011): match on the value.

use crate::shape_expr::{
    CodecDecline, DimExpr, DimValue, Extent, ShapeDecline, ShapeExpr, decode_dim, decode_shape,
    encode_dim, encode_shape, eval_dim, eval_shape,
};

/// The most `Tuple` and `Select` nodes, counted together, on one path from the root (§6.20-0013).
pub const MAX_NESTING: usize = 8;

const TAG_TUPLE: u8 = 0x0D;
const TAG_SELECT: u8 = 0x0E;

/// The comparison of a [`ExtShape::Select`], on signed `i64` values (§6.20-0014).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum CompareOp {
    /// `0`: equal.
    Eq,
    /// `1`: not equal.
    Ne,
    /// `2`: less than.
    Lt,
    /// `3`: less than or equal.
    Le,
    /// `4`: greater than.
    Gt,
    /// `5`: greater than or equal.
    Ge,
}

impl CompareOp {
    fn byte(self) -> u8 {
        match self {
            Self::Eq => 0,
            Self::Ne => 1,
            Self::Lt => 2,
            Self::Le => 3,
            Self::Gt => 4,
            Self::Ge => 5,
        }
    }

    fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::Lt,
            3 => Self::Le,
            4 => Self::Gt,
            5 => Self::Ge,
            _ => return None,
        })
    }

    fn holds(self, value: i64, constant: i64) -> bool {
        match self {
            Self::Eq => value == constant,
            Self::Ne => value != constant,
            Self::Lt => value < constant,
            Self::Le => value <= constant,
            Self::Gt => value > constant,
            Self::Ge => value >= constant,
        }
    }
}

/// A shape expression with the experimental constructors.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ExtShape {
    /// A core shape expression.
    Core(ShapeExpr),
    /// An ordered list of `N >= 0` shapes, each itself an [`ExtShape`] (`tuple([shape, ...])`). The empty tuple is not
    /// the rank-0 scalar shape.
    Tuple(Vec<ExtShape>),
    /// The `then` shape when `value op constant` holds, else the `els` shape (`select(op, value, constant, then, else)`).
    /// The branches may differ in rank and kind.
    Select {
        /// The comparison.
        op: CompareOp,
        /// The compared dimension.
        value: DimExpr,
        /// The pinned constant it is compared with.
        constant: i64,
        /// The shape when the comparison holds.
        then: Box<ExtShape>,
        /// The shape when it does not.
        els: Box<ExtShape>,
    },
}

/// What an [`ExtShape`] evaluates to.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ShapeValue {
    /// One flat shape; a dimension of it may be a [`DimValue::Gap`].
    Shape(Vec<DimValue>),
    /// A tuple of values with no gap in it.
    Tuple(Vec<ShapeValue>),
    /// A surfaced gap (§6.20-0004): a gap in any element of a tuple, at any depth, or in a `Select`'s compared value.
    Gap,
}

/// Why an extension blob could not be decoded or encoded.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ExtDecline {
    /// A core decline: a truncated blob (including a `count` that promises more children than the blob carries), a
    /// reserved or unknown tag, or trailing bytes.
    Codec(CodecDecline),
    /// A `Select` `op` byte outside `0..=5`.
    BadCompareOp(u8),
    /// More than [`MAX_NESTING`] `Tuple` and `Select` nodes on one path.
    TooDeep,
    /// A `Tuple` of more than 255 elements, which its one-byte `count` cannot say (encode only).
    TooManyElements(usize),
}

impl From<CodecDecline> for ExtDecline {
    fn from(c: CodecDecline) -> Self {
        Self::Codec(c)
    }
}

fn nodes_on_path(e: &ExtShape) -> usize {
    match e {
        ExtShape::Core(_) => 0,
        ExtShape::Tuple(items) => 1 + items.iter().map(nodes_on_path).max().unwrap_or(0),
        ExtShape::Select { then, els, .. } => 1 + nodes_on_path(then).max(nodes_on_path(els)),
    }
}

/// Evaluate an [`ExtShape`]. Only the chosen branch of a `Select` is evaluated: a gap or decline in the other is never
/// reached.
///
/// # Errors
/// A [`ShapeDecline`] from a core shape, a compared `DimExpr`, or an element of a tuple. Never panics.
pub fn eval_ext_shape(
    e: &ExtShape,
    operands: &[&[Extent]],
    params: &[Extent],
) -> Result<ShapeValue, ShapeDecline> {
    match e {
        ExtShape::Core(core) => eval_shape(core, operands).map(ShapeValue::Shape),
        ExtShape::Tuple(items) => {
            let mut values = Vec::with_capacity(items.len());
            let mut gap = false;
            for item in items {
                match eval_ext_shape(item, operands, params)? {
                    ShapeValue::Gap => gap = true,
                    ShapeValue::Shape(dims) if dims.contains(&DimValue::Gap) => gap = true,
                    v => values.push(v),
                }
            }
            Ok(if gap {
                ShapeValue::Gap
            } else {
                ShapeValue::Tuple(values)
            })
        }
        ExtShape::Select {
            op,
            value,
            constant,
            then,
            els,
        } => match eval_dim(value, operands, params)? {
            DimValue::Gap => Ok(ShapeValue::Gap),
            DimValue::Known(v) => {
                let chosen = if op.holds(v, *constant) { then } else { els };
                eval_ext_shape(chosen, operands, params)
            }
        },
    }
}

/// Encode an [`ExtShape`]: the §6.20-0005 canonical form, with `0x0D` and `0x0E` for the extensions.
///
/// # Errors
/// [`ExtDecline::TooDeep`] past [`MAX_NESTING`], and [`ExtDecline::TooManyElements`] for a tuple of more than 255.
pub fn encode_ext_shape(e: &ExtShape) -> Result<Vec<u8>, ExtDecline> {
    if nodes_on_path(e) > MAX_NESTING {
        return Err(ExtDecline::TooDeep);
    }
    let mut out = Vec::new();
    push_ext(e, &mut out)?;
    Ok(out)
}

fn push_prefixed(blob: &[u8], out: &mut Vec<u8>) {
    // A child longer than u16::MAX saturates; the decoder's length check rejects it (as `push_dim` does).
    let len = u16::try_from(blob.len()).unwrap_or(u16::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(blob);
}

fn push_ext(e: &ExtShape, out: &mut Vec<u8>) -> Result<(), ExtDecline> {
    match e {
        ExtShape::Core(core) => out.extend_from_slice(&encode_shape(core)),
        ExtShape::Tuple(items) => {
            let count =
                u8::try_from(items.len()).map_err(|_| ExtDecline::TooManyElements(items.len()))?;
            out.push(TAG_TUPLE);
            out.push(count);
            for item in items {
                let mut blob = Vec::new();
                push_ext(item, &mut blob)?;
                push_prefixed(&blob, out);
            }
        }
        ExtShape::Select {
            op,
            value,
            constant,
            then,
            els,
        } => {
            out.push(TAG_SELECT);
            out.push(op.byte());
            push_prefixed(&encode_dim(value), out);
            out.extend_from_slice(&constant.to_le_bytes());
            for branch in [then, els] {
                let mut blob = Vec::new();
                push_ext(branch, &mut blob)?;
                push_prefixed(&blob, out);
            }
        }
    }
    Ok(())
}

/// Decode an [`ExtShape`] blob.
///
/// # Errors
/// An [`ExtDecline`] for a malformed, short or trailing blob, a bad `op` byte, a child that does not decode, or nesting
/// past [`MAX_NESTING`]. Never panics (§6.20-0006).
pub fn decode_ext_shape(bytes: &[u8]) -> Result<ExtShape, ExtDecline> {
    decode_at(bytes, 0)
}

/// One `u16`-LE length-prefixed child off the front of `bytes`: its body and what follows.
fn take_prefixed(bytes: &[u8]) -> Result<(&[u8], &[u8]), ExtDecline> {
    let Some((len, rest)) = bytes.split_first_chunk::<2>() else {
        return Err(CodecDecline::Truncated.into());
    };
    let len = usize::from(u16::from_le_bytes(*len));
    if rest.len() < len {
        return Err(CodecDecline::Truncated.into());
    }
    Ok(rest.split_at(len))
}

fn decode_at(bytes: &[u8], depth: usize) -> Result<ExtShape, ExtDecline> {
    let Some((&tag, rest)) = bytes.split_first() else {
        return Err(CodecDecline::Truncated.into());
    };
    match tag {
        TAG_TUPLE | TAG_SELECT if depth >= MAX_NESTING => Err(ExtDecline::TooDeep),
        TAG_TUPLE => {
            let (&count, mut rest) = rest.split_first().ok_or(CodecDecline::Truncated)?;
            let mut items = Vec::new();
            for _ in 0..count {
                let (body, after) = take_prefixed(rest)?;
                items.push(decode_at(body, depth + 1)?);
                rest = after;
            }
            if rest.is_empty() {
                Ok(ExtShape::Tuple(items))
            } else {
                Err(CodecDecline::TrailingBytes.into())
            }
        }
        TAG_SELECT => {
            let (&op, rest) = rest.split_first().ok_or(CodecDecline::Truncated)?;
            let op = CompareOp::from_byte(op).ok_or(ExtDecline::BadCompareOp(op))?;
            let (value, rest) = take_prefixed(rest)?;
            let value = decode_dim(value)?;
            let Some((constant, rest)) = rest.split_first_chunk::<8>() else {
                return Err(CodecDecline::Truncated.into());
            };
            let constant = i64::from_le_bytes(*constant);
            let (then, rest) = take_prefixed(rest)?;
            let (els, rest) = take_prefixed(rest)?;
            if !rest.is_empty() {
                return Err(CodecDecline::TrailingBytes.into());
            }
            Ok(ExtShape::Select {
                op,
                value,
                constant,
                then: Box::new(decode_at(then, depth + 1)?),
                els: Box::new(decode_at(els, depth + 1)?),
            })
        }
        _ => Ok(ExtShape::Core(decode_shape(bytes)?)),
    }
}
