// SPDX-License-Identifier: MIT OR Apache-2.0
//! Member offsets of a buffer block under a [`LayoutRule`] (union row Slang 12).
//!
//! The rules are those of the OpenGL 4.6 specification, section 7.6.2.2 (`std140` and
//! `std430`), and of `GL_EXT_scalar_block_layout`:
//!
//! - A scalar of `N` bytes aligns to `N`.
//! - A vector of 2 aligns to `2N`, of 3 or 4 to `4N` ([`LayoutRule::Scalar`]: to `N`).
//! - An array's stride is its element size rounded up to the element alignment.
//! - A struct aligns to its widest member.
//! - `std140` also rounds array and struct alignment up to 16.
//!
//! A struct's size is rounded up to its alignment under all three rules. For
//! [`LayoutRule::Scalar`] this is the C choice; that layout also permits a following member
//! in the tail padding, which this derivation does not use.
//!
//! A matrix is an array of its column (or row) vectors, so it needs no form of its own.

use unpopped_vocab::ElementKind;
use unpopped_vocab::structure_key::dtype_storage_bits;

use crate::artifact::{LayoutRule, ParamField, ParamsLayout};

/// The type of one block member.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockType {
    /// One scalar.
    Scalar(ElementKind),
    /// A vector of 2, 3 or 4 lanes.
    Vector(ElementKind, u32),
    /// `len` elements of one type; `len` is at least 1.
    Array(Box<BlockType>, u32),
    /// Members in declaration order; at least one.
    Struct(Vec<BlockType>),
}

/// Size and alignment of a [`BlockType`] under one rule, in bytes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Extent {
    /// Bytes the value occupies.
    pub size: u32,
    /// Its offset must be a multiple of this.
    pub align: u32,
}

/// Why a block has no layout.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockLayoutError {
    /// Sub-byte, wider than 64 bits, `bool` or complex: no block member of this element.
    Element(ElementKind),
    /// A vector of other than 2, 3 or 4 lanes.
    Lanes(u32),
    /// An array of no elements or a struct of no members.
    Empty,
    /// An offset does not fit in `u32`.
    Overflow,
}

fn scalar_bytes(ty: ElementKind) -> Result<u32, BlockLayoutError> {
    let bits = dtype_storage_bits(ty);
    let excluded = matches!(
        ty,
        ElementKind::Bool | ElementKind::Complex64 | ElementKind::Complex128
    );
    if excluded || !(8..=64).contains(&bits) {
        return Err(BlockLayoutError::Element(ty));
    }
    Ok(bits / 8)
}

fn round_up(value: u32, align: u32) -> Result<u32, BlockLayoutError> {
    value
        .checked_next_multiple_of(align)
        .ok_or(BlockLayoutError::Overflow)
}

/// The alignment of an array or struct whose widest part aligns to `align`.
fn aggregate_align(rule: LayoutRule, align: u32) -> u32 {
    if rule == LayoutRule::Std140 {
        align.max(16)
    } else {
        align
    }
}

fn vector_extent(
    rule: LayoutRule,
    ty: ElementKind,
    lanes: u32,
) -> Result<Extent, BlockLayoutError> {
    if !(2..=4).contains(&lanes) {
        return Err(BlockLayoutError::Lanes(lanes));
    }
    let n = scalar_bytes(ty)?;
    let align = match (rule, lanes) {
        (LayoutRule::Scalar, _) => n,
        (_, 2) => 2 * n,
        _ => 4 * n,
    };
    Ok(Extent {
        size: lanes * n,
        align,
    })
}

impl BlockType {
    /// Size and alignment under `rule`.
    ///
    /// # Errors
    /// See [`BlockLayoutError`].
    pub fn extent(&self, rule: LayoutRule) -> Result<Extent, BlockLayoutError> {
        match self {
            BlockType::Scalar(ty) => {
                let n = scalar_bytes(*ty)?;
                Ok(Extent { size: n, align: n })
            }
            BlockType::Vector(ty, lanes) => vector_extent(rule, *ty, *lanes),
            BlockType::Array(elem, len) => {
                if *len == 0 {
                    return Err(BlockLayoutError::Empty);
                }
                let e = elem.extent(rule)?;
                let align = aggregate_align(rule, e.align);
                let size = round_up(e.size, align)?
                    .checked_mul(*len)
                    .ok_or(BlockLayoutError::Overflow)?;
                Ok(Extent { size, align })
            }
            BlockType::Struct(members) => {
                let (_, end, widest) = place(rule, members)?;
                let align = aggregate_align(rule, widest);
                Ok(Extent {
                    size: round_up(end, align)?,
                    align,
                })
            }
        }
    }
}

/// The offset of each member, the end of the last one and the widest alignment.
fn place(
    rule: LayoutRule,
    members: &[BlockType],
) -> Result<(Vec<u32>, u32, u32), BlockLayoutError> {
    if members.is_empty() {
        return Err(BlockLayoutError::Empty);
    }
    let (mut offsets, mut end, mut widest) = (Vec::with_capacity(members.len()), 0u32, 1u32);
    for m in members {
        let e = m.extent(rule)?;
        let at = round_up(end, e.align)?;
        offsets.push(at);
        end = at.checked_add(e.size).ok_or(BlockLayoutError::Overflow)?;
        widest = widest.max(e.align);
    }
    Ok((offsets, end, widest))
}

/// The byte offset of each member of a block, in declaration order.
///
/// # Errors
/// See [`BlockLayoutError`].
pub fn member_offsets(
    rule: LayoutRule,
    members: &[BlockType],
) -> Result<Vec<u32>, BlockLayoutError> {
    place(rule, members).map(|(offsets, _, _)| offsets)
}

/// A [`ParamsLayout`] of scalar members with the offsets derived rather than written by hand.
///
/// # Errors
/// See [`BlockLayoutError`].
pub fn derive_params(
    rule: LayoutRule,
    fields: &[(&str, ElementKind)],
) -> Result<ParamsLayout, BlockLayoutError> {
    let members: Vec<BlockType> = fields.iter().map(|f| BlockType::Scalar(f.1)).collect();
    let offsets = member_offsets(rule, &members)?;
    let fields = fields
        .iter()
        .zip(offsets)
        .map(|(&(name, ty), at)| ParamField::new(name, at, ty))
        .collect();
    Ok(ParamsLayout::new(rule, fields))
}
