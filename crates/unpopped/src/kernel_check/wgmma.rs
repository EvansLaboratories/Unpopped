// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::Wgmma` (ROADMAP U7 S4, option A): the launch is whole warpgroups of 32-lane subgroups (a block
//! `[x, 1, 1]` with `x` a multiple of 128), `n` is a multiple of 8 up to 256 (the integer forms: 8 to 32, then multiples of
//! 16 up to 224), the inputs are 16-bit floats, an 8-bit float type each for `A` and `B`, `tf32` (`ab: F32`), or `I8` or
//! `U8` each, the accumulator `F32` (`F16` too for `F16` and 8-bit float inputs; `I32`, wrapping, for the integers), both
//! tiles are places of `Shared` allocations of the input type, the fragment is a `Private` allocation of exactly `n / 2`
//! accumulator elements, and `scale_d` is an integer.

use super::{Scope, check_expr, check_place};
use crate::exec::{Extent, MemorySpace};
use crate::ir::ScalarExpr;
use crate::kernel::{KernelError, KernelFn, Major, OperandLayout, Place, Stmt, Swizzle};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

fn refuse(what: &'static str) -> KernelError {
    KernelError::WgmmaUnsupported { what }
}

fn check_launch(k: &KernelFn) -> Result<(), KernelError> {
    let Some(launch) = k.launch.as_ref() else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if !matches!(launch.subgroup, Some(s) if s.min == 32 && s.max == 32) {
        return Err(refuse("a launch whose subgroup size is not exactly 32"));
    }
    let [x, y, z] = launch.block;
    if y != 1 || z != 1 || x % 128 != 0 {
        return Err(refuse(
            "a launch block that is not [x, 1, 1] with x a multiple of 128",
        ));
    }
    Ok(())
}

pub(super) fn check_tile(
    k: &KernelFn,
    place: &Place,
    ab: ElementKind,
    sc: &Scope,
) -> Result<(), KernelError> {
    let Place::Alloc { alloc, .. } = place else {
        return Err(refuse("a tile that is not a Shared allocation place"));
    };
    if k.allocs
        .get(*alloc as usize)
        .is_none_or(|a| a.space != MemorySpace::Shared)
    {
        return Err(refuse("a tile that is not a Shared allocation place"));
    }
    let (elem, _) = check_place(k, place, sc)?;
    if elem != ab {
        return Err(refuse("a tile whose element type is not the input type"));
    }
    Ok(())
}

/// The largest byte offset a matrix descriptor's leading or stride field can carry: 14 bits of `offset >> 4` (PTX ISA 9.5
/// 9.7.17.5.1.2.2, `matrix-descriptor-encode(x) = (x & 0x3FFFF) >> 4`).
pub(super) const MAX_DESCRIPTOR_OFFSET: u32 = (1 << 18) - 16;

/// The leading and stride byte offsets of a `Canonical` layout: a multiple of 16, nonzero, within the descriptor's 14-bit field.
fn check_descriptor_offsets(
    major: Major,
    swizzle: Swizzle,
    (lbo, sbo): (Option<u32>, u32),
    max_lbo: u32,
) -> Result<(), &'static str> {
    // the leading offset is "not used, assumed to be 1" for a swizzled K-major operand (so it must be absent); every
    // other layout needs it
    let swizzled = swizzle != Swizzle::None;
    let offsets_to_check: Vec<(u32, u32)> = match (major == Major::K && swizzled, lbo) {
        (true, None) => vec![(sbo, MAX_DESCRIPTOR_OFFSET)],
        (true, Some(_)) => {
            return Err(
                "a swizzled K-major operand layout with a leading offset (the ISA does not use it)",
            );
        }
        (false, Some(l)) => vec![(l, max_lbo), (sbo, MAX_DESCRIPTOR_OFFSET)],
        (false, None) => {
            return Err("an operand layout without the leading dimension byte offset it needs");
        }
    };
    for (off, max) in offsets_to_check {
        if off == 0 || off % 16 != 0 || off > max {
            return Err(
                "a leading or stride byte offset that is zero, not a multiple of 16, or beyond the descriptor's 14-bit field",
            );
        }
    }
    Ok(())
}

/// Every element of the tile lands inside the allocation (`len` elements, the tile starting at `start`) and no two share a place.
fn check_tile_offsets(
    layout: &OperandLayout,
    (rows, row_len, elem_bytes): (usize, usize, usize),
    (start, len): (usize, usize),
) -> Result<(), &'static str> {
    let mut seen = std::collections::HashSet::new();
    for mn in 0..rows {
        for kk in 0..row_len {
            let Some(off) = layout.element_offset_sized(mn, kk, elem_bytes) else {
                return Err("an operand layout with no element offset");
            };
            if start + off >= len {
                return Err("an operand layout that leaves the allocation");
            }
            if !seen.insert(off) {
                return Err("an operand layout that puts two elements of the tile at one place");
            }
        }
    }
    Ok(())
}

/// Check how a `Wgmma` tile of `rows` rows is laid out. A `Canonical` layout is what an emitter lowers to a descriptor,
/// so it must be one: no swizzle (the others are not built), byte offsets the descriptor can carry (multiples of 16,
/// at most `MAX_DESCRIPTOR_OFFSET`), a start the descriptor can name (a constant, 16-byte aligned, so the descriptor's
/// base offset is 0) and offsets that put every element of the tile at its own place inside the allocation.
pub(super) fn check_layout(
    k: &KernelFn,
    place: &Place,
    layout: &OperandLayout,
    rows: usize,
    max_lbo: u32,
    elem_bytes: usize,
) -> Result<(), &'static str> {
    // a dense tile row is 32 bytes
    check_layout_rows(
        k,
        place,
        layout,
        (rows, 32 / elem_bytes),
        max_lbo,
        elem_bytes,
    )
}

/// [`check_layout`] for a tile of `rows` rows of `row_len` elements.
fn check_layout_rows(
    k: &KernelFn,
    place: &Place,
    layout: &OperandLayout,
    (rows, row_len): (usize, usize),
    max_lbo: u32,
    elem_bytes: usize,
) -> Result<(), &'static str> {
    let OperandLayout::Canonical {
        major,
        swizzle,
        lbo,
        sbo,
    } = *layout
    else {
        return Ok(());
    };
    check_descriptor_offsets(major, swizzle, (lbo, sbo), max_lbo)?;
    let Place::Alloc { alloc, index } = place else {
        return Err("a tile that is not a Shared allocation place");
    };
    let ScalarExpr::ConstInt(start, _) = index else {
        return Err(
            "a Canonical operand layout on a tile whose start is not a constant (the descriptor needs a known, aligned address)",
        );
    };
    // the start is a multiple of the swizzle pattern (16 bytes with none), in elements of `elem_bytes`
    let Ok(start) = usize::try_from(*start) else {
        return Err("a negative tile start");
    };
    if start % (swizzle.pattern_bytes() as usize / elem_bytes) != 0 {
        return Err(
            "a tile start that is not a multiple of the swizzle pattern (1024 / 512 / 256 bytes; 16 with none)",
        );
    }
    let Some(Extent::Static(len)) = k.allocs.get(*alloc as usize).map(|a| a.extent) else {
        return Err("a Canonical operand layout on an allocation without a static extent");
    };
    check_tile_offsets(layout, (rows, row_len, elem_bytes), (start, len as usize))
}

/// Whether `layout` is a transposed (MN-major) one.
pub(super) fn is_mn_major(layout: &OperandLayout) -> bool {
    matches!(
        layout,
        OperandLayout::Canonical {
            major: Major::MN,
            ..
        }
    )
}

/// The A and B types (they differ only as s8 with u8 or e4m3 with e5m2), `satfinite` and the accumulator type.
fn check_wgmma_types(st: &Stmt) -> Result<(), KernelError> {
    let Stmt::Wgmma {
        ab,
        acc,
        b_ty,
        satfinite,
        ..
    } = st
    else {
        unreachable!("check_wgmma_types is called for a Wgmma");
    };
    let fp8 = matches!(ab, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2);
    let int8 = matches!(ab, ElementKind::I8 | ElementKind::U8);
    let b1 = *ab == ElementKind::B1;
    let bt = b_ty.unwrap_or(*ab);
    let b_fp8 = matches!(bt, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2);
    let b_int8 = matches!(bt, ElementKind::I8 | ElementKind::U8);
    if bt != *ab && !((fp8 && b_fp8) || (int8 && b_int8)) {
        return Err(refuse(
            "A and B types that differ other than s8 with u8 or e4m3 with e5m2",
        ));
    }
    if *satfinite && !int8 {
        return Err(refuse("satfinite on a floating-point product"));
    }
    // `.dtype` per input type (the same section's syntax)
    let acc_ok = match ab {
        _ if int8 || b1 => *acc == ElementKind::I32,
        ElementKind::F16 => matches!(acc, ElementKind::F16 | ElementKind::F32),
        _ if fp8 => matches!(acc, ElementKind::F16 | ElementKind::F32),
        _ => *acc == ElementKind::F32,
    };
    if !acc_ok {
        return Err(refuse(
            "an accumulator type the input type does not take (f32; f16 for f16 and 8-bit float inputs; i32 for s8 and u8)",
        ));
    }
    Ok(())
}

/// A transposed (MN-major) operand: not for the 8-bit, tf32 or integer inputs, nor with an f16 accumulator.
fn check_wgmma_transposes(st: &Stmt, narrow: bool) -> Result<(), KernelError> {
    let Stmt::Wgmma {
        acc,
        a_layout,
        b_layout,
        ..
    } = st
    else {
        unreachable!("check_wgmma_transposes is called for a Wgmma");
    };
    if narrow && (is_mn_major(a_layout) || is_mn_major(b_layout)) {
        return Err(refuse("a transposed (MN-major) 8-bit or tf32 operand"));
    }
    if *acc == ElementKind::F16 && (is_mn_major(a_layout) || is_mn_major(b_layout)) {
        return Err(refuse(
            "a transposed (MN-major) operand with an f16 accumulator",
        ));
    }
    Ok(())
}

/// The shape rules of a warpgroup MMA: the n, the input type and its transposes, the A and B types, `satfinite` and the accumulator.
fn check_wgmma_form(st: &Stmt, sparse: bool) -> Result<(), KernelError> {
    let Stmt::Wgmma {
        n,
        ab,
        a_layout,
        b_layout,
        a_regs,
        b_ty,
        satfinite,
        ..
    } = st
    else {
        unreachable!("check_wgmma_form is called for a Wgmma");
    };
    if *n == 0 || *n > 256 || *n % 8 != 0 {
        return Err(refuse("an n that is not a multiple of 8 from 8 to 256"));
    }
    // the 8-bit floats are `m64nNk32` (one-byte elements) and `F32` is `.tf32`, `m64nNk8` (four-byte elements); neither
    // has `imm-trans-a/b` in its syntax
    let fp8 = matches!(ab, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2);
    let tf32 = *ab == ElementKind::F32;
    // `.s8` / `.u8`, `m64nNk32` (PTX ISA 9.5 9.7.17.5.2, p. 679-682): one-byte elements, an `.s32` accumulator
    let int8 = matches!(ab, ElementKind::I8 | ElementKind::U8);
    // `.b1` with `.and.popc`, `m64nNk256` (A and B are one-bit elements, the accumulator `.s32`)
    let b1 = *ab == ElementKind::B1;
    if !(fp8 || tf32 || int8 || b1 || matches!(ab, ElementKind::F16 | ElementKind::Bf16)) {
        return Err(refuse(
            "an input type other than f16, bf16, an 8-bit float (e4m3, e5m2), tf32 (F32), s8, u8 or b1",
        ));
    }
    if b1
        && (a_regs.is_some()
            || b_ty.is_some()
            || *satfinite
            || *a_layout != OperandLayout::RowMajor
            || *b_layout != OperandLayout::RowMajor)
    {
        return Err(refuse(
            "a b1 product with A in registers, another B type, satfinite or a layout (row-major tiles only)",
        ));
    }
    check_wgmma_transposes(st, fp8 || tf32 || int8)?;
    let int_max = if sparse { 256 } else { 224 };
    if int8 && !(*n <= 32 || (*n % 16 == 0 && *n <= int_max)) {
        return Err(refuse(if sparse {
            "an integer n of a sparse product that is not 8, 16, 24, 32 or a multiple of 16 from 48 to 256"
        } else {
            "an integer n that is not 8, 16, 24, 32 or a multiple of 16 from 48 to 224"
        }));
    }
    check_wgmma_types(st)
}

/// The A operand of a warpgroup MMA: a register fragment, or a Shared tile with its layout.
fn check_wgmma_a(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
    (elem_bytes, frag_len): (usize, u32),
) -> Result<(), KernelError> {
    let Stmt::Wgmma {
        ab,
        a,
        a_layout,
        a_regs,
        ..
    } = st
    else {
        unreachable!("check_wgmma_a is called for a Wgmma");
    };
    match a_regs {
        Some(f) => {
            // A in registers: a Private fragment of 8 input elements, no layout (it is not in memory)
            let ok = k.allocs.get(*f as usize).is_some_and(|x| {
                x.space == MemorySpace::Private
                    && x.elem == *ab
                    && x.extent == Extent::Static(frag_len)
            });
            if !ok {
                return Err(refuse(
                    "an A fragment that is not a Private allocation of exactly 8 input elements (16 for 8-bit floats, 4 for tf32)",
                ));
            }
            if *a_layout != OperandLayout::RowMajor {
                return Err(refuse("a layout on an A operand that is in registers"));
            }
        }
        None => {
            check_tile(k, a, *ab, sc)?;
            check_layout(k, a, a_layout, 64, MAX_DESCRIPTOR_OFFSET, elem_bytes).map_err(refuse)?;
        }
    }
    Ok(())
}

/// The B tile, the accumulator fragment and the scale of a warpgroup MMA.
fn check_wgmma_b_and_fragment(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
    (elem_bytes, b_row_len): (usize, usize),
) -> Result<(), KernelError> {
    let Stmt::Wgmma {
        n,
        ab,
        acc,
        b,
        d,
        scale_d,
        b_layout,
        b_ty,
        ..
    } = st
    else {
        unreachable!("check_wgmma_b_and_fragment is called for a Wgmma");
    };
    let bt = b_ty.unwrap_or(*ab);
    check_tile(k, b, bt, sc)?;
    check_layout_rows(
        k,
        b,
        b_layout,
        (*n as usize, b_row_len),
        MAX_DESCRIPTOR_OFFSET,
        elem_bytes,
    )
    .map_err(refuse)?;
    let Some(frag) = k.allocs.get(*d as usize) else {
        return Err(refuse("a fragment that is not a declared allocation"));
    };
    if frag.space != MemorySpace::Private || frag.elem != *acc {
        return Err(refuse(
            "a fragment that is not Private of the accumulator type",
        ));
    }
    if frag.extent != Extent::Static(n / 2) {
        return Err(refuse("a fragment whose length is not n / 2"));
    }
    let int = matches!(check_expr(k, scale_d, sc)?, Ty::Scalar(t) if types::int_range(t).is_some());
    if !int {
        return Err(refuse("a scale_d that is not an integer"));
    }
    Ok(())
}

/// Check a `Stmt::Wgmma`.
pub(super) fn check_wgmma(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    check_wgmma_as(k, st, sc, false)
}

/// Check a `Stmt::WgmmaSparse`: its `op` is a `Wgmma` admitted with a `B` row twice as long and `A` packed in the dense
/// shape, the operands in memory are `Canonical`, the selector suits the type and the metadata is a `U32`.
pub(super) fn check_wgmma_sparse(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::WgmmaSparse { op, meta, sel } = st else {
        unreachable!("check_wgmma_sparse is called for a WgmmaSparse");
    };
    let Stmt::Wgmma {
        ab,
        a_layout,
        b_layout,
        a_regs,
        ..
    } = &**op
    else {
        return Err(refuse(
            "a sparse product of a statement that is not a Wgmma",
        ));
    };
    if *ab == ElementKind::B1 {
        return Err(refuse("a sparse b1 product (there is no such form)"));
    }
    if (a_regs.is_none() && *a_layout == OperandLayout::RowMajor)
        || *b_layout == OperandLayout::RowMajor
    {
        return Err(refuse(
            "a sparse product with a row-major operand (the hardware needs a Canonical layout)",
        ));
    }
    let max_sel = u32::from(matches!(
        ab,
        ElementKind::F16 | ElementKind::Bf16 | ElementKind::F32
    ));
    if *sel > max_sel {
        return Err(refuse(
            "a sparsity selector other than 0 or 1 for f16, bf16 and tf32, or other than 0 for the 8-bit types",
        ));
    }
    check_wgmma_as(k, op, sc, true)?;
    match check_expr(k, meta, sc)? {
        Ty::Scalar(ElementKind::U32) => Ok(()),
        _ => Err(refuse("sparsity metadata that is not a U32")),
    }
}

fn check_wgmma_as(k: &KernelFn, st: &Stmt, sc: &Scope, sparse: bool) -> Result<(), KernelError> {
    check_launch(k)?;
    check_wgmma_form(st, sparse)?;
    let Stmt::Wgmma { ab, .. } = st else {
        unreachable!("check_wgmma_as is called for a Wgmma");
    };
    let fp8 = matches!(ab, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2);
    let int8 = matches!(ab, ElementKind::I8 | ElementKind::U8);
    let b1 = *ab == ElementKind::B1;
    let tf32 = *ab == ElementKind::F32;
    let (elem_bytes, frag_len) = if fp8 || int8 || b1 {
        (1, 16)
    } else if tf32 {
        (4, 4)
    } else {
        (2, 8)
    };
    check_wgmma_a(k, st, sc, (elem_bytes, frag_len))?;
    // a dense tile row of `B` is 32 bytes; the sparse form's `K` is twice the dense one
    let b_row_len = if sparse { 64 } else { 32 } / elem_bytes;
    check_wgmma_b_and_fragment(k, st, sc, (elem_bytes, b_row_len))
}
