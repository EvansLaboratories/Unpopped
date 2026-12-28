// SPDX-License-Identifier: MIT OR Apache-2.0
//! The checker for `Stmt::Tcgen05Mma`, `Stmt::Tcgen05MmaPair` and `Stmt::Tcgen05Ld` (ROADMAP U7 S5): the tensor-memory allocation is `Tensor`,
//! 32-bit elements, `128 * columns` of them (at most 512 columns); the product's tiles are `Shared` places, `n` is a
//! multiple of 8 up to 256, the accumulator fits the input kind; a load needs 32-lane subgroups in a
//! one-dimensional block and a `Private` destination of the tensor element type.

use super::wgmma::{MAX_DESCRIPTOR_OFFSET, check_layout, check_tile, is_mn_major};
use super::{Scope, check_expr};
use crate::exec::{Extent, MemorySpace};
use crate::ir::ScalarExpr;
use crate::kernel::{
    KernelError, KernelFn, OperandLayout, Place, Stmt, Tcgen05BlockScale, Tcgen05ScaleKind,
    TmemShape,
};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

fn refuse(what: &'static str) -> KernelError {
    KernelError::Tcgen05Unsupported { what }
}

/// The element type of the tensor-memory allocation `alloc`, once it is shown to be one.
pub(super) fn check_tmem(k: &KernelFn, alloc: u32) -> Result<ElementKind, KernelError> {
    let Some(a) = k.allocs.get(alloc as usize) else {
        return Err(refuse("a tensor allocation that is not declared"));
    };
    if a.space != MemorySpace::Tensor {
        return Err(refuse(
            "a tensor-memory operand that is not a Tensor allocation",
        ));
    }
    if !matches!(
        a.elem,
        ElementKind::F32 | ElementKind::I32 | ElementKind::U32
    ) {
        return Err(refuse("a tensor-memory element that is not 32 bits"));
    }
    match a.extent {
        Extent::Static(n) if n != 0 && n % 128 == 0 && n / 128 <= 512 => Ok(a.elem),
        _ => Err(refuse(
            "a tensor allocation that is not 128 lanes of 1 to 512 columns",
        )),
    }
}

fn check_int(k: &KernelFn, e: &crate::ir::ScalarExpr, sc: &Scope) -> Result<(), KernelError> {
    match check_expr(k, e, sc)? {
        Ty::Scalar(t) if types::int_range(t).is_some() => Ok(()),
        _ => Err(refuse("a tensor-memory operand that is not an integer")),
    }
}

/// The integer `.kind::i8` and `.kind::ti16` forms: no negate bit, no transposed operand, and the N step of the kind.
fn check_mma_int_form(st: &Stmt, ti16: bool) -> Result<(), KernelError> {
    let Stmt::Tcgen05Mma {
        n,
        m,
        negate_a,
        negate_b,
        a_layout,
        b_layout,
        ..
    } = st
    else {
        unreachable!("check_mma_int_form is called for a Tcgen05Mma");
    };
    // the same tables: no negate bit for `.kind::i8`, and a `dtype` of `S32` only; N steps by 16 above 32
    if *negate_a || *negate_b {
        return Err(refuse("a negated integer operand"));
    }
    if is_mn_major(a_layout) || is_mn_major(b_layout) {
        return Err(refuse("a transposed (MN-major) integer operand"));
    }
    if !ti16 && *n > 32 && *n % 16 != 0 {
        return Err(refuse("an integer n above 32 that is not a multiple of 16"));
    }
    // M = 128 steps N by 16 for `.kind::ti16`; M = 64 steps it by 8 (the general rule above)
    if ti16 && *m == 128 && *n % 16 != 0 {
        return Err(refuse(
            "an s1z4m11 n at m = 128 that is not a multiple of 16",
        ));
    }
    Ok(())
}

/// A 4-bit tile is bytes: its layout is the canonical row-major one.
fn check_mma_fp4_layout(st: &Stmt, bt: ElementKind) -> Result<(), KernelError> {
    let Stmt::Tcgen05Mma {
        ab,
        a_layout,
        b_layout,
        ..
    } = st
    else {
        unreachable!("check_mma_fp4_layout is called for a Tcgen05Mma");
    };
    let fp4 = |t: ElementKind| t == ElementKind::F4E2M1;
    // an FP4 tile is bytes: 16-byte slots of 16 elements (U8 Shared, filled by `CopyUnpack`), row-major, oracle only
    if (fp4(*ab) && *a_layout != OperandLayout::RowMajor)
        || (fp4(bt) && *b_layout != OperandLayout::RowMajor)
    {
        return Err(refuse(
            "a canonical layout for a 4-bit tile (no second source for a 16-byte slot inside a core matrix)",
        ));
    }
    Ok(())
}

/// The accumulator type against the tensor-memory cell it lands in.
fn check_mma_acc(k: &KernelFn, st: &Stmt, int: bool) -> Result<(), KernelError> {
    let Stmt::Tcgen05Mma { acc, d, .. } = st else {
        unreachable!("check_mma_acc is called for a Tcgen05Mma");
    };
    // dtype F32 (a 32-bit float cell) or F16 (a 32-bit word whose low 16 bits are the element: PTX 9.7.18.10.5)
    let cell = check_tmem(k, *d)?;
    let acc_ok = match *acc {
        ElementKind::F32 => !int && cell == ElementKind::F32,
        ElementKind::F16 => !int && cell == ElementKind::U32,
        ElementKind::I32 => int && cell == ElementKind::I32,
        _ => false,
    };
    if !acc_ok {
        return Err(refuse(
            "an accumulator that is not f32 (F32 tensor memory) or f16 (U32 tensor memory words), or i32 (I32 tensor memory) for integer inputs",
        ));
    }
    Ok(())
}

/// The A operand (from tensor memory or a Shared tile) and the B tile.
fn check_mma_tiles(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
    bt: ElementKind,
) -> Result<(), KernelError> {
    let Stmt::Tcgen05Mma {
        ab,
        acc,
        a,
        b,
        a_layout,
        m,
        d_lane,
        block_scale,
        a_tmem,
        ..
    } = st
    else {
        unreachable!("check_mma_tiles is called for a Tcgen05Mma");
    };
    let fp4 = |t: ElementKind| t == ElementKind::F4E2M1;
    let tile_ty = |t: ElementKind| if fp4(t) { ElementKind::U8 } else { t };
    if let Some(t) = a_tmem {
        check_a_tmem(
            k,
            t,
            (*ab, *acc, *m, *d_lane),
            (a, a_layout, block_scale.is_some()),
            sc,
        )?;
    } else {
        check_tile(k, a, tile_ty(*ab), sc)
            .map_err(|_| refuse("an A tile that is not a Shared place of the input type"))?;
    }
    check_tile(k, b, tile_ty(bt), sc)
        .map_err(|_| refuse("a B tile that is not a Shared place of the input type"))?;
    Ok(())
}

/// The block-scale part of a tcgen05 MMA, when it has one.
fn check_mma_block_scale(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
    bt: ElementKind,
) -> Result<(), KernelError> {
    let Stmt::Tcgen05Mma {
        ab,
        acc,
        a_layout,
        b_layout,
        m,
        negate_a,
        negate_b,
        block_scale,
        disable_output_lane,
        ..
    } = st
    else {
        unreachable!("check_mma_block_scale is called for a Tcgen05Mma");
    };
    if let Some(bs) = block_scale {
        if *disable_output_lane != [0; 4] {
            return Err(refuse(BLOCK_SCALED_MASK));
        }
        check_block_scale(
            k,
            bs,
            (*ab, bt),
            (*acc, *m, *negate_a || *negate_b, a_layout, b_layout),
            sc,
        )?;
    }
    Ok(())
}

/// The M and lane alignment, the operand layouts, the scalar operands and the block-scale part.
fn check_mma_geometry(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
    bt: ElementKind,
) -> Result<(), KernelError> {
    let Stmt::Tcgen05Mma {
        n,
        ab,
        a,
        b,
        d_col,
        scale_d,
        a_layout,
        b_layout,
        m,
        d_lane,
        a_tmem,
        ..
    } = st
    else {
        unreachable!("check_mma_geometry is called for a Tcgen05Mma");
    };
    let half = |t: ElementKind| matches!(t, ElementKind::F16 | ElementKind::Bf16);
    let bytes = |t: ElementKind| match t {
        t if half(t) || t == ElementKind::S1Z4M11 => 2,
        ElementKind::F32 => 4,
        _ => 1,
    };
    // the tcgen05 descriptor's leading field is 15 bits (PTX ISA 9.5 9.7.18.4.1): twice the wgmma range
    let max_lbo = 2 * MAX_DESCRIPTOR_OFFSET + 16;
    // PTX ISA 9.5 9.7.18.10.5: M = 64 (non-.ws, cta_group::1: Layout F, lane alignment 0 or 16) or M = 128 (Layout D)
    if !matches!((*m, *d_lane), (128, 0) | (64, 0 | 16)) {
        return Err(refuse(
            "an m other than 128 (d_lane 0) or 64 (d_lane 0 or 16)",
        ));
    }
    if a_tmem.is_none() {
        check_layout(k, a, a_layout, *m as usize, max_lbo, bytes(*ab)).map_err(refuse)?;
    }
    check_layout(k, b, b_layout, *n as usize, max_lbo, bytes(bt)).map_err(refuse)?;
    check_int(k, d_col, sc)?;
    check_int(k, scale_d, sc)?;
    check_mma_block_scale(k, st, sc, bt)
}

/// The tiles, the accumulator, the layouts and the block-scale part of a tcgen05 MMA, once its input types are known.
fn check_mma_operands(
    k: &KernelFn,
    st: &Stmt,
    sc: &Scope,
    (int, bt): (bool, ElementKind),
) -> Result<(), KernelError> {
    check_mma_fp4_layout(st, bt)?;
    check_mma_acc(k, st, int)?;
    check_mma_tiles(k, st, sc, bt)?;
    check_mma_geometry(k, st, sc, bt)
}

fn check_mma(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::Tcgen05Mma {
        n,
        ab,
        acc,
        a_layout,
        b_layout,
        b_ty,
        ..
    } = st
    else {
        unreachable!("check_mma is called for a Tcgen05Mma");
    };
    if k.launch.is_none() {
        return Err(KernelError::ExecWithoutLaunch);
    }
    if *n == 0 || *n > 256 || *n % 8 != 0 {
        return Err(refuse("an n that is not a multiple of 8 from 8 to 256"));
    }
    let bt = b_ty.unwrap_or(*ab);
    let fp8 = |t: ElementKind| matches!(t, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2);
    let half = |t: ElementKind| matches!(t, ElementKind::F16 | ElementKind::Bf16);
    // `.kind::f8f6f4` atype and btype are independent fields; of its types only the 8-bit floats and FP4 are built
    let fp4 = |t: ElementKind| t == ElementKind::F4E2M1;
    let f8f6f4 = |t: ElementKind| fp8(t) || fp4(t);
    // `.kind::tf32` (`F32` operands): one atype/btype pair, like `.kind::f16`
    let tf32 = *ab == ElementKind::F32;
    // `.kind::i8`: `atype` and `btype` are independent signed or unsigned 8-bit fields (PTX ISA 9.5 Table 53)
    let int8 = |t: ElementKind| matches!(t, ElementKind::I8 | ElementKind::U8);
    // `.kind::ti16`: `atype` and `btype` are both `s1z4m11` (a 16-bit signed integer in [-2047, 2047]), `K` is 16, `dtype` is `S32`
    let ti16 = *ab == ElementKind::S1Z4M11 && bt == ElementKind::S1Z4M11;
    let int = (int8(*ab) && int8(bt)) || ti16;
    if !(((half(*ab) || tf32) && bt == *ab) || (f8f6f4(*ab) && f8f6f4(bt)) || int) {
        return Err(refuse(
            "input types other than f16, bf16, tf32 (F32; A and B alike) or 8-bit floats (e4m3, e5m2) and FP4 (e2m1), or 8-bit integers (s8, u8), or s1z4m11 (A and B alike)",
        ));
    }
    // PTX ISA 9.5 9.7.18.10.1: transposed `.kind::tf32` operands need a swizzle that is not modelled
    if tf32 && (is_mn_major(a_layout) || is_mn_major(b_layout)) {
        return Err(refuse("a transposed (MN-major) tf32 operand"));
    }
    if tf32 && *acc != ElementKind::F32 {
        return Err(refuse("a tf32 product with an accumulator other than f32"));
    }
    if int {
        check_mma_int_form(st, ti16)?;
    }
    check_mma_operands(k, st, sc, (int, bt))
}

/// `A` from tensor memory (`[a-tmem]`): the dense one-block `.kind::f16` form only, see [`crate::kernel::Tcgen05ATmem`].
fn check_a_tmem(
    k: &KernelFn,
    t: &crate::kernel::Tcgen05ATmem,
    (ab, acc, m, d_lane): (ElementKind, ElementKind, u32, u32),
    (a, a_layout, scaled): (&Place, &OperandLayout, bool),
    sc: &Scope,
) -> Result<(), KernelError> {
    if !matches!(ab, ElementKind::F16 | ElementKind::Bf16) || acc != ElementKind::F32 {
        return Err(refuse(
            "a tensor-memory A other than f16 or bf16 operands with an f32 accumulator",
        ));
    }
    if m != 128 || d_lane != 0 {
        return Err(refuse("a tensor-memory A with an m other than 128"));
    }
    if scaled {
        return Err(refuse("a tensor-memory A in a block-scaled product"));
    }
    if *a_layout != OperandLayout::RowMajor {
        return Err(refuse("a tensor-memory A with an operand layout"));
    }
    if check_tmem(k, t.alloc)? != ElementKind::U32 {
        return Err(refuse(
            "a tensor-memory A in an allocation that is not U32 words",
        ));
    }
    if !matches!(a, Place::Alloc { alloc, index: ScalarExpr::ConstInt(0, _) } if *alloc == t.alloc)
    {
        return Err(refuse(
            "a tensor-memory A whose place is not index 0 of its own allocation",
        ));
    }
    check_int(k, &t.col, sc)?;
    check_a_columns(k, t)
}

/// The two-block form (`.cta_group::2`, ROADMAP U85): the shapes of PTX ISA 9.5 Tables 50 and 65, a launch whose
/// clusters hold an even number of blocks, no one-block product in the same kernel, and then every operand rule of
/// the one-block form applied to **one block's share** (`m / 2` rows of `A`, `n / 2` columns of `B`).
/// A constant column must leave the 8 columns of a 16-element row inside the allocation; any other expression is the
/// emitter's bound, see [`crate::kernel::Tcgen05ATmem`].
fn check_a_columns(k: &KernelFn, t: &crate::kernel::Tcgen05ATmem) -> Result<(), KernelError> {
    let ScalarExpr::ConstInt(col, _) = &t.col else {
        return Ok(());
    };
    let columns = match k.allocs[t.alloc as usize].extent {
        Extent::Static(n) => i128::from(n / 128),
        _ => return Ok(()),
    };
    if *col < 0 || *col + 8 > columns {
        return Err(refuse(
            "a tensor-memory A whose columns (column to column + 8) are not inside the allocation",
        ));
    }
    Ok(())
}

/// A two-block `n` is a multiple of 32 for integer inputs or a transposed 8-bit B.
fn check_pair_n_alignment(
    n: u32,
    (ab, bt): (ElementKind, ElementKind),
    b_layout: &crate::kernel::OperandLayout,
) -> Result<(), KernelError> {
    let int8 = |t: ElementKind| matches!(t, ElementKind::I8 | ElementKind::U8);
    let fp8 = |t: ElementKind| matches!(t, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2);
    if (int8(ab) || (fp8(bt) && is_mn_major(b_layout))) && n % 32 != 0 {
        return Err(refuse(
            "a two-block n that is not a multiple of 32 for integer inputs or a transposed 8-bit B",
        ));
    }
    Ok(())
}

/// The single-block `Tcgen05Mma` one block of a `Tcgen05MmaPair` runs: half the rows and columns, the rest as the pair states.
fn pair_share(st: &Stmt) -> Stmt {
    let Stmt::Tcgen05MmaPair {
        n,
        m,
        ab,
        b_ty,
        acc,
        a,
        b,
        d,
        d_col,
        scale_d,
        a_layout,
        b_layout,
        negate_a,
        negate_b,
        a_tmem,
        ..
    } = st
    else {
        unreachable!("pair_share is called for a Tcgen05MmaPair");
    };
    Stmt::Tcgen05Mma {
        n: *n / 2,
        ab: *ab,
        acc: *acc,
        a: a.clone(),
        b: b.clone(),
        d: *d,
        d_col: d_col.clone(),
        scale_d: scale_d.clone(),
        a_layout: *a_layout,
        b_layout: *b_layout,
        m: *m / 2,
        d_lane: 0,
        b_ty: *b_ty,
        negate_a: *negate_a,
        negate_b: *negate_b,
        disable_output_lane: [0; 4],
        // checked against the pair's own shapes by `check_pair_scale`
        block_scale: None,
        a_tmem: a_tmem.clone(),
        collector_a: None,
    }
}

/// The operands only tensor memory holds: `A` (`m = 256` only) and the block-scale factors, whose `K` depends on `m`
/// (PTX ISA 9.5 Table 50, `.cta_group::2`).
fn check_pair_tensor_operands(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::Tcgen05MmaPair {
        m,
        ab,
        b_ty,
        acc,
        a_layout,
        b_layout,
        negate_a,
        negate_b,
        a_tmem,
        block_scale,
        ..
    } = st
    else {
        unreachable!("check_pair_tensor_operands is called for a Tcgen05MmaPair");
    };
    if a_tmem.is_some() && *m != 256 {
        return Err(refuse(
            "a tensor-memory A in a two-block product with an m other than 256 (where A sits is not stated)",
        ));
    }
    let Some(bs) = block_scale else {
        return Ok(());
    };
    if a_tmem.is_some() {
        return Err(refuse("a tensor-memory A in a block-scaled product"));
    }
    if matches!(bs.k, 96 | 128) && *m != 256 {
        return Err(refuse(
            "a two-block block-scaled K of 96 or 128 with an m other than 256",
        ));
    }
    let bt = b_ty.unwrap_or(*ab);
    // the one-block rules; 128 stands for "an m the block-scaled forms take", both two-block ones being in the table
    check_block_scale(
        k,
        bs,
        (*ab, bt),
        (*acc, 128, *negate_a || *negate_b, a_layout, b_layout),
        sc,
    )
}

fn check_mma_pair(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::Tcgen05MmaPair {
        n,
        m,
        ab,
        b_ty,
        b_layout,
        ..
    } = st
    else {
        unreachable!("check_mma_pair is called for a Tcgen05MmaPair");
    };
    check_cta_group(k, true)?;
    if !matches!(*m, 128 | 256) {
        return Err(refuse("a two-block m other than 128 or 256"));
    }
    if *n == 0 || *n > 256 || *n % 16 != 0 {
        return Err(refuse(
            "a two-block n that is not a multiple of 16 from 16 to 256",
        ));
    }
    check_pair_n_alignment(*n, (*ab, b_ty.unwrap_or(*ab)), b_layout)?;
    check_pair_tensor_operands(k, st, sc)?;
    check_pair_output_mask(k, st)?;
    check_mma(k, &pair_share(st), sc)
}

/// A two-block `disable-output-lane` mask that is not all zero: not with block scaling, and not in a kernel that shifts
/// tensor memory.
fn check_pair_output_mask(k: &KernelFn, st: &Stmt) -> Result<(), KernelError> {
    let Stmt::Tcgen05MmaPair {
        block_scale,
        disable_output_lane,
        ..
    } = st
    else {
        unreachable!("check_pair_output_mask is called for a Tcgen05MmaPair");
    };
    if *disable_output_lane == [0; 8] {
        return Ok(());
    }
    if block_scale.is_some() {
        return Err(refuse(BLOCK_SCALED_MASK));
    }
    if has_shift(&k.body.0) {
        return Err(refuse(
            "a two-block disable-output-lane mask in a kernel that holds a tcgen05.shift",
        ));
    }
    Ok(())
}

/// PTX ISA 9.5 9.7.18.10.10.1: the block-scaled syntax of `tcgen05.mma` has no `disable-output-lane` operand.
const BLOCK_SCALED_MASK: &str = "a block-scaled product with a disable-output-lane mask";

/// Whether `body` holds a `tcgen05.shift` at any depth.
fn has_shift(body: &[Stmt]) -> bool {
    body.iter().any(|st| match st {
        Stmt::Tcgen05Shift { .. } => true,
        Stmt::If { then, els, .. } => has_shift(&then.0) || has_shift(&els.0),
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_shift(&body.0),
        _ => false,
    })
}

/// The `.cta_group` rules of a statement that takes two blocks (`two_block`) or one: a two-block one needs a launch
/// whose clusters hold an even number of blocks, and every `tcgen05` instruction of a kernel takes the same
/// `.cta_group` (PTX ISA 9.5 9.7.18.10.10.1).
fn check_cta_group(k: &KernelFn, two_block: bool) -> Result<(), KernelError> {
    let Some(launch) = k.launch.as_ref() else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if two_block
        && !launch
            .cluster
            .is_some_and(|c| c.iter().any(|extent| extent % 2 == 0))
    {
        return Err(refuse(
            "a two-block operation in a launch whose clusters do not hold an even number of blocks",
        ));
    }
    if has_cta_group(&k.body.0, !two_block) {
        return Err(refuse(
            "a one-block and a two-block operation in one kernel (every tcgen05 instruction takes the same cta_group)",
        ));
    }
    Ok(())
}

/// Whether `body` holds, at any depth, a product, copy or shift that takes two blocks (`two_block`) or one.
fn has_cta_group(body: &[Stmt], two_block: bool) -> bool {
    body.iter().any(|st| match st {
        Stmt::Tcgen05Mma { .. } => !two_block,
        Stmt::MmaRawDescriptor { op, .. } => has_cta_group(std::slice::from_ref(&**op), two_block),
        Stmt::Tcgen05MmaPair { .. } => two_block,
        Stmt::Tcgen05Cp { two_block: t, .. } | Stmt::Tcgen05Shift { two_block: t, .. } => {
            *t == two_block
        }
        Stmt::If { then, els, .. } => {
            has_cta_group(&then.0, two_block) || has_cta_group(&els.0, two_block)
        }
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_cta_group(&body.0, two_block),
        _ => false,
    })
}

/// `tcgen05.cp` (ROADMAP U86): a `Shared` source a descriptor can name, a tensor-memory destination with the columns
/// the shape fills, and the `.cta_group` rules.
fn check_cp(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::Tcgen05Cp {
        shape,
        src,
        layout,
        d,
        d_col,
        two_block,
        ..
    } = st
    else {
        unreachable!("check_cp is called for a Tcgen05Cp");
    };
    check_cta_group(k, *two_block)?;
    check_tmem(k, *d)?;
    if !matches!(k.allocs[*d as usize].extent, Extent::Static(n) if n / 128 >= shape.columns()) {
        return Err(refuse(
            "a copy into a tensor allocation with fewer columns than the shape fills",
        ));
    }
    let source = match src {
        Place::Alloc { alloc, .. } => k.allocs.get(*alloc as usize),
        _ => None,
    };
    let Some(source) = source.filter(|a| a.space == MemorySpace::Shared) else {
        return Err(refuse(
            "a copy source that is not a Shared allocation place",
        ));
    };
    check_tile(k, src, source.elem, sc)
        .map_err(|_| refuse("a copy source that is not a Shared allocation place"))?;
    if *layout == OperandLayout::RowMajor {
        return Err(refuse(
            "a copy source layout that a shared-memory descriptor cannot name (RowMajor)",
        ));
    }
    let bytes = (types::elem_bits(source.elem) / 8).max(1);
    // no rows: the offsets and the start are what a descriptor carries; which bytes the copy reads is not modelled
    check_layout(k, src, layout, 0, 2 * MAX_DESCRIPTOR_OFFSET + 16, bytes).map_err(refuse)?;
    check_int(k, d_col, sc)
}

/// `tcgen05.shift` (ROADMAP U98): a tensor-memory allocation that holds a 32-byte element, integer addresses, and the
/// `.cta_group` rules.
fn check_shift(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::Tcgen05Shift {
        d,
        lane,
        col,
        two_block,
    } = st
    else {
        unreachable!("check_shift is called for a Tcgen05Shift");
    };
    check_cta_group(k, *two_block)?;
    check_tmem(k, *d)?;
    if !matches!(k.allocs[*d as usize].extent, Extent::Static(n) if n / 128 >= 8) {
        return Err(refuse(
            "a shift in a tensor allocation with fewer than 8 columns",
        ));
    }
    check_int(k, lane, sc)?;
    check_int(k, col, sc)
}

/// A multiply with descriptor words the kernel gives (ROADMAP U99): `op` is a `Wgmma` or a one-block `Tcgen05Mma` that is
/// itself admitted, an operand with a word has the default layout, and each word is `U64`.
fn check_raw_descriptor(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::MmaRawDescriptor { op, a_desc, b_desc } = st else {
        unreachable!("check_raw_descriptor is called for a MmaRawDescriptor");
    };
    if a_desc.is_none() && b_desc.is_none() {
        return Err(refuse("a raw-descriptor multiply that gives no descriptor"));
    }
    let (a_layout, b_layout, a_free) = descriptor_operands(op)?;
    if a_free && a_desc.is_some() {
        return Err(refuse("a descriptor word for an A that is in registers"));
    }
    for (word, layout) in [(a_desc, a_layout), (b_desc, b_layout)] {
        if word.is_some() && *layout != OperandLayout::RowMajor {
            return Err(refuse(
                "a descriptor word for an operand that also names a layout (the word says it)",
            ));
        }
    }
    match &**op {
        Stmt::Wgmma { .. } => super::wgmma::check_wgmma(k, op, sc)?,
        _ => check_tcgen05(k, op, sc)?,
    }
    for word in [a_desc, b_desc].into_iter().flatten() {
        match check_expr(k, word, sc)? {
            Ty::Scalar(ElementKind::U64) => {}
            _ => return Err(refuse("a descriptor word that is not U64")),
        }
    }
    Ok(())
}

/// The `A` and `B` layouts of the multiply a [`Stmt::MmaRawDescriptor`] wraps, and whether its `A` is in registers.
/// Any other statement, and a block-scaled multiply, is refused.
fn descriptor_operands(op: &Stmt) -> Result<(&OperandLayout, &OperandLayout, bool), KernelError> {
    match op {
        Stmt::Wgmma {
            a_layout,
            b_layout,
            a_regs,
            ..
        } => Ok((a_layout, b_layout, a_regs.is_some())),
        Stmt::Tcgen05Mma {
            a_layout,
            b_layout,
            block_scale,
            ..
        } => {
            if block_scale.is_some() {
                return Err(refuse("a descriptor word on a block-scaled multiply"));
            }
            Ok((a_layout, b_layout, false))
        }
        _ => Err(refuse(
            "a raw descriptor on a statement that is not a Wgmma or a Tcgen05Mma",
        )),
    }
}

/// Whether the block-scaled kind takes the operand types, the K, the scale vector length and the scale type.
fn block_scale_facts(
    bs: &Tcgen05BlockScale,
    (ab, bt): (ElementKind, ElementKind),
) -> (bool, bool, bool, bool) {
    let fp4 = |t: ElementKind| t == ElementKind::F4E2M1;
    let fp8 = |t: ElementKind| matches!(t, ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2);
    let wide_k = matches!(bs.k, 64 | 96 | 128);
    match bs.kind {
        Tcgen05ScaleKind::Mxf8f6f4 => (
            (fp4(ab) || fp8(ab)) && (fp4(bt) || fp8(bt)),
            bs.k == 32,
            bs.vec == 1,
            bs.scale_ty == ElementKind::F8E8M0,
        ),
        Tcgen05ScaleKind::Mxf4 => (
            fp4(ab) && fp4(bt),
            wide_k,
            bs.vec == bs.k / 32,
            bs.scale_ty == ElementKind::F8E8M0,
        ),
        Tcgen05ScaleKind::Mxf4Nvf4 => (
            fp4(ab) && fp4(bt),
            wide_k,
            bs.vec == bs.k / 32 || bs.vec == bs.k / 16,
            matches!(
                bs.scale_ty,
                ElementKind::F8E8M0 | ElementKind::F8UE4M3 | ElementKind::F8UE5M3
            ),
        ),
    }
}

/// SFA_ID / SFB_ID by scales per row (PTX ISA 9.5 9.7.18.10.7.2 and .3 and their figures)
fn scale_ids_ok(bs: &Tcgen05BlockScale) -> bool {
    let id_ok = |id: u32| match bs.vec {
        1 | 3 => id < 4,
        2 | 6 => id == 0 || id == 2,
        _ => id == 0,
    };
    id_ok(bs.sfa_id) && id_ok(bs.sfb_id)
}

/// The block-scaled operands (PTX ISA 9.5 9.7.18.10.7; see [`Tcgen05BlockScale`]).
fn check_block_scale(
    k: &KernelFn,
    bs: &Tcgen05BlockScale,
    (ab, bt): (ElementKind, ElementKind),
    (acc, m, negated, a_layout, b_layout): (ElementKind, u32, bool, &OperandLayout, &OperandLayout),
    sc: &Scope,
) -> Result<(), KernelError> {
    let (types_ok, k_ok, vec_ok, scale_ok) = block_scale_facts(bs, (ab, bt));
    if !types_ok {
        return Err(refuse(
            "block-scaled operand types other than FP4 or 8-bit floats (.kind::mxf8f6f4) or FP4 (.kind::mxf4, .kind::mxf4nvf4)",
        ));
    }
    if !k_ok {
        return Err(refuse(
            "a K the block-scaled kind does not take (mxf8f6f4: 32; mxf4 and mxf4nvf4: 64, 96 or 128)",
        ));
    }
    if !vec_ok {
        return Err(refuse(
            "a scale_vec that PTX does not give the kind at this K (mxf8f6f4: 1; mxf4: K/32; mxf4nvf4: K/32 or K/16)",
        ));
    }
    if !scale_ok {
        return Err(refuse(
            "a scale type that PTX does not give the kind (ue8m0; ue4m3 and ue5m3 for mxf4nvf4 only)",
        ));
    }
    if !scale_ids_ok(bs) {
        return Err(refuse(
            "a scale factor ID outside the range for the scale_vec (1 or 3: 0 to 3; 2 or 6: 0 or 2; 4 or 8: 0)",
        ));
    }
    if acc != ElementKind::F32 || negated || m != 128 {
        return Err(refuse(
            "a block-scaled product with an accumulator other than f32, a negated operand, or m other than 128",
        ));
    }
    if *a_layout != OperandLayout::RowMajor || *b_layout != OperandLayout::RowMajor {
        return Err(refuse(
            "a block-scaled product with a canonical tile layout",
        ));
    }
    check_tmem(k, bs.sfa)?;
    check_tmem(k, bs.sfb)?;
    check_int(k, &bs.sfa_col, sc)?;
    check_int(k, &bs.sfb_col, sc)
}

fn check_ld(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    // a load and a store name the same two allocations, in opposite directions
    let (tmem, col, count, private, shape, pack) = match st {
        Stmt::Tcgen05Ld {
            src,
            col,
            count,
            dst,
            shape,
            pack,
            ..
        } => (src, col, count, dst, *shape, *pack),
        Stmt::Tcgen05St {
            dst,
            col,
            count,
            src,
            shape,
            pack,
        } => (dst, col, count, src, *shape, *pack),
        _ => unreachable!("check_ld is called for a Tcgen05Ld or a Tcgen05St"),
    };
    check_warp_launch(k)?;
    let elem = check_tmem(k, *tmem)?;
    if !count.is_power_of_two() || *count > shape.max_count() {
        return Err(refuse(
            "a .num that is not a power of two up to the shape's largest",
        ));
    }
    if matches!(
        shape,
        TmemShape::L16B32X2 { upper, split_lanes, .. }
            if split_lanes > if upper { 0 } else { 16 }
    ) {
        return Err(refuse(
            "a split offset that leaves the warp's 32 lanes of tensor memory",
        ));
    }
    let side = LdSide {
        elem,
        shape,
        private: *private,
        count: *count,
        pack,
    };
    check_ld_side(k, st, side)?;
    check_int(k, col, sc)
}

/// What a tensor-memory load or store moves: the element type, the shape, the private register allocation, the `.num` count and
/// whether it packs.
#[derive(Clone, Copy)]
struct LdSide {
    elem: ElementKind,
    shape: TmemShape,
    private: u32,
    count: u32,
    pack: bool,
}

/// The register side and the `.red` and `.compress` forms of a tensor-memory load or store `st` of `elem` in `shape`.
fn check_ld_side(k: &KernelFn, st: &Stmt, side: LdSide) -> Result<(), KernelError> {
    let LdSide {
        elem,
        shape,
        private,
        count,
        pack,
    } = side;
    let compress = matches!(
        st,
        Stmt::Tcgen05Ld {
            compress: Some(_),
            ..
        }
    );
    let registers = shape.registers() * count;
    check_registers(
        k,
        private,
        elem,
        registers / if compress { 2 } else { 1 },
        pack,
    )?;
    if let Stmt::Tcgen05Ld { red: Some(r), .. } = st {
        if pack {
            return Err(refuse("a .red load with .pack::16b"));
        }
        check_ld_red(k, r, elem, shape)?;
    }
    if let Stmt::Tcgen05Ld {
        compress: Some(c),
        red,
        ..
    } = st
    {
        check_ld_compress(k, c, red.as_ref(), elem, shape, count, pack)?;
    }
    Ok(())
}

/// The launch a tensor-memory load, store or wait needs.
fn check_warp_launch(k: &KernelFn) -> Result<(), KernelError> {
    let Some(launch) = k.launch.as_ref() else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if !matches!(launch.subgroup, Some(s) if s.min == 32 && s.max == 32)
        || launch.block[1] != 1
        || launch.block[2] != 1
    {
        return Err(refuse(
            "a tensor-memory load or store outside a one-dimensional launch of 32-lane subgroups",
        ));
    }
    Ok(())
}

/// The register side of a load or store of `registers` 32-bit registers from tensor memory of `elem`: with `pack` it is
/// twice as many 16-bit elements.
fn check_registers(
    k: &KernelFn,
    private: u32,
    elem: ElementKind,
    registers: u32,
    pack: bool,
) -> Result<(), KernelError> {
    let ok = k.allocs.get(private as usize).is_some_and(|a| {
        let (typed, len) = if pack {
            (PACKED.contains(&a.elem), 2 * registers)
        } else {
            (a.elem == elem, registers)
        };
        a.space == MemorySpace::Private
            && typed
            && matches!(a.extent, Extent::Static(n) if n >= len)
    });
    if ok {
        Ok(())
    } else if pack {
        Err(refuse(
            "a packed register side that is not Private of a 16-bit element type and at least twice the registers long",
        ))
    } else {
        Err(refuse(
            "a register side that is not Private of the tensor element type and at least count long",
        ))
    }
}

/// The element types of a `.pack::16b` / `.unpack::16b` register side.
const PACKED: [ElementKind; 4] = [
    ElementKind::F16,
    ElementKind::Bf16,
    ElementKind::I16,
    ElementKind::U16,
];

/// The `.red` of a `tcgen05.ld`: `.32x32b` or `.16x32bx2`, `f32`, `i32` or `u32` elements (`.abs` and `.NaN` for
/// `f32` only), and a `Private` result allocation of the element type.
fn check_ld_red(
    k: &KernelFn,
    r: &crate::kernel::Tcgen05Reduce,
    elem: ElementKind,
    shape: TmemShape,
) -> Result<(), KernelError> {
    if !matches!(shape, TmemShape::L32B32 | TmemShape::L16B32X2 { .. }) {
        return Err(refuse(
            "a .red load of a shape other than .32x32b or .16x32bx2",
        ));
    }
    match elem {
        ElementKind::F32 => {}
        ElementKind::I32 | ElementKind::U32 if !r.abs && !r.nan => {}
        _ => {
            return Err(refuse(
                "a .red load of an element other than f32, or of i32 or u32 with .abs or .NaN",
            ));
        }
    }
    let ok = k.allocs.get(r.dst as usize).is_some_and(|a| {
        a.space == MemorySpace::Private
            && a.elem == elem
            && matches!(a.extent, Extent::Static(n) if n >= 1)
    });
    if !ok {
        return Err(refuse(
            "a .red result that is not a Private allocation of the tensor element type",
        ));
    }
    Ok(())
}

/// The `.spcompress` of a `tcgen05.ld`: `.32x32b`, `f32`, a `.num` of at least 4, no `.pack::16b`, a `Private` `U32`
/// index allocation of `ceil(count / 32)` elements, and with `.red` the same operator and `.abs`.
fn check_ld_compress(
    k: &KernelFn,
    c: &crate::kernel::Tcgen05Compress,
    red: Option<&crate::kernel::Tcgen05Reduce>,
    elem: ElementKind,
    shape: TmemShape,
    count: u32,
    pack: bool,
) -> Result<(), KernelError> {
    if shape != TmemShape::L32B32 || elem != ElementKind::F32 || pack || count < 4 {
        return Err(refuse(
            "a .spcompress load that is not .32x32b of f32 with .num of at least 4 and no .pack::16b",
        ));
    }
    if red.is_some_and(|r| r.max != c.max || r.abs != c.abs) {
        return Err(refuse(
            "a .spcompress load whose .red does not use the same operator and .abs",
        ));
    }
    let words = count.div_ceil(32);
    let ok = k.allocs.get(c.mdata as usize).is_some_and(|a| {
        a.space == MemorySpace::Private
            && a.elem == ElementKind::U32
            && matches!(a.extent, Extent::Static(n) if n >= words)
    });
    if ok {
        Ok(())
    } else {
        Err(refuse(
            "a .spcompress index side that is not a Private U32 allocation of ceil(count / 32) elements",
        ))
    }
}

/// `tcgen05.commit` with `.multicast::cluster` (ROADMAP U95): the barrier rules of `tcgen05.commit`, a launch that
/// names clusters, and a `U32` mask.
fn check_commit_multicast(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    let Stmt::Tcgen05CommitMulticast { bar, cta_mask, .. } = st else {
        unreachable!("check_commit_multicast is called for a Tcgen05CommitMulticast");
    };
    let Some(launch) = k.launch.as_ref() else {
        return Err(KernelError::ExecWithoutLaunch);
    };
    if launch.cluster.is_none() {
        return Err(refuse(
            "a multicast commit in a launch that does not name clusters",
        ));
    }
    super::mbar::check_mbar(k, &Stmt::Tcgen05Commit { bar: bar.clone() }, sc)?;
    match check_expr(k, cta_mask, sc)? {
        Ty::Scalar(ElementKind::U32) => Ok(()),
        _ => Err(refuse("a multicast mask that is not U32")),
    }
}

/// Check a `tcgen05` statement.
pub(super) fn check_tcgen05(k: &KernelFn, st: &Stmt, sc: &Scope) -> Result<(), KernelError> {
    match st {
        Stmt::Tcgen05Mma { .. } => {
            check_cta_group(k, false)?;
            check_mma(k, st, sc)
        }
        Stmt::Tcgen05MmaPair { .. } => check_mma_pair(k, st, sc),
        Stmt::Tcgen05Cp { .. } => check_cp(k, st, sc),
        Stmt::Tcgen05Shift { .. } => check_shift(k, st, sc),
        Stmt::MmaRawDescriptor { .. } => check_raw_descriptor(k, st, sc),
        Stmt::Tcgen05CommitMulticast { .. } => check_commit_multicast(k, st, sc),
        Stmt::Tcgen05Alloc { d, ncols } | Stmt::Tcgen05Dealloc { d, ncols } => {
            if k.launch.is_none() {
                return Err(KernelError::ExecWithoutLaunch);
            }
            check_tmem(k, *d)?;
            // PTX ISA 9.5 9.7.18.7.1: "the operand nCols must be a power of 2, in the range [32, 512]"
            if !ncols.is_power_of_two() || !(32..=512).contains(ncols) {
                return Err(refuse("an nCols that is not a power of two from 32 to 512"));
            }
            match k.allocs[*d as usize].extent {
                Extent::Static(n) if n == 128 * ncols => Ok(()),
                _ => Err(refuse(
                    "an nCols that is not the declared column count of the tensor allocation",
                )),
            }
        }
        Stmt::Tcgen05RelinquishPermit => {
            if k.launch.is_none() {
                return Err(KernelError::ExecWithoutLaunch);
            }
            Ok(())
        }
        Stmt::Tcgen05WaitLd | Stmt::Tcgen05WaitSt | Stmt::Tcgen05Fence { .. } => {
            check_warp_launch(k)
        }
        _ => check_ld(k, st, sc),
    }
}
