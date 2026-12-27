// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What `Stmt::Tcgen05Mma`, `Stmt::Tcgen05Shift` and `Stmt::Tcgen05Ld` do** (ROADMAP U7 slice S5; no descriptors, no swizzle, no `alloc`). A
//! tensor-memory allocation is `128 * columns` 32-bit cells in the block's array (`MemorySpace::Tensor`, stored beside
//! `Shared`), cell `(lane, column)` at `lane * columns + column`. The issuing thread of a `Tcgen05Mma` reads the `A` tile
//! (128 rows) and the `B` tile (`n` rows) as ordinary logged `Shared` loads, forms `D = A.B + scale_d * D` with the
//! numeric contract of `Stmt::Mma` (exact `f64` products, ascending `k`, one `F32` rounding) and writes `D` into tensor
//! memory as logged writes by that thread; row `m` is lane `m`. A thread that later reads it must have acquired an
//! `mbarrier` the issuer released after the write (`Tcgen05Commit`), or the read is a `DataRace`. `Tcgen05Ld` is the
//! default `32x32b` shape: thread `l` of warp `w` reads lane `32 (w % 4) + l`; `TmemShape::cell` gives the others.

use super::accum_policy::{tf32, to_f16};
use super::elem::load_val;
use super::float_codec::{f16_to_f64, f32_to_f16_bits};
use super::kernel_eval::{KernelTrap, Machine};
use super::kernel_mem::AccessKind;
use super::kernel_wgmma::ReadMark;
use super::{Val, store_val};
use crate::exec::{ExecId, MemorySpace};
use crate::ir::ScalarExpr;
use crate::kernel::{
    Place, Stmt, Tcgen05BlockScale, Tcgen05CollectorOp, Tcgen05Compress, Tcgen05CpShape,
    Tcgen05CpUnpack, Tcgen05Reduce, Tcgen05ScaleKind, TmemShape,
};
use unpopped_vocab::ElementKind;

/// Lanes of tensor memory, rows of `A` and of `D`.
const M: usize = 128;
/// Rows a `Tcgen05Shift` moves within, and the columns of its 32-byte element.
const SHIFT_ROWS: usize = 32;
const SHIFT_COLS: usize = 8;

/// The cell moves of one `tcgen05.shift.down`, as `(from, to)`, in an order that never reads a cell already written.
fn shift_moves(cols: usize, lane: usize, col: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..SHIFT_ROWS - 1).rev().flat_map(move |r| {
        (col..col + SHIFT_COLS).map(move |c| ((lane + r) * cols + c, (lane + r + 1) * cols + c))
    })
}

/// Move the cells (4 bytes each) and their initialised marks, then leave row `lane` uninitialised: PTX does not say
/// what it holds.
fn shift_cells(bytes: &mut [u8], init: &mut [bool], cols: usize, lane: usize, col: usize) {
    for (from, to) in shift_moves(cols, lane, col) {
        bytes.copy_within(4 * from..4 * from + 4, 4 * to);
        init[to] = init[from];
    }
    init[lane * cols + col..lane * cols + col + SHIFT_COLS].fill(false);
}

fn cell(i: usize) -> ScalarExpr {
    ScalarExpr::ConstInt(i as i128, ElementKind::I64)
}

impl Machine<'_> {
    /// Columns of the tensor allocation `alloc`.
    fn tmem_columns(&self, alloc: u32) -> usize {
        self.ctx
            .as_ref()
            .and_then(|c| c.mem(alloc, MemorySpace::Tensor))
            .map_or(0, |m| m.init.len() / M)
    }

    /// `tcgen05.alloc` (`alloc = true`) or `tcgen05.dealloc` for the `Tensor` allocation `d` with `ncols` columns. The
    /// instruction is issued by a whole warp (`.sync.aligned`): the warp's first lane acts, the others do nothing.
    pub(super) fn tcgen05_alloc(
        &mut self,
        d: u32,
        ncols: u32,
        alloc: bool,
    ) -> Result<(), KernelTrap> {
        let t = self.exec_val(ExecId::ThreadIdx(0))? as usize;
        if t % 32 != 0 {
            return Ok(());
        }
        let declared = self.tmem_columns(d) as u32;
        let Some(c) = self.ctx.as_mut() else {
            return Err(KernelTrap::Unsupported("tensor memory outside run_launch"));
        };
        let misuse = |what| Err(KernelTrap::TmemMisuse { what });
        let tmem = &mut c.block.tmem;
        if alloc {
            if tmem.relinquished {
                return misuse("a tcgen05.alloc after tcgen05.relinquish_alloc_permit");
            }
            if tmem.live.contains_key(&d) {
                return misuse("a tcgen05.alloc of tensor memory that is already allocated");
            }
            if ncols != declared {
                return misuse("a tcgen05.alloc whose nCols is not the declared column count");
            }
            if tmem.last_cols.is_some_and(|last| ncols > last) {
                return misuse("the number of columns allocated increased between two allocations");
            }
            tmem.live.insert(d, ncols);
            tmem.last_cols = Some(ncols);
        } else {
            match tmem.live.get(&d) {
                None => return misuse("a tcgen05.dealloc of tensor memory that is not allocated"),
                Some(&n) if n != ncols => {
                    return misuse("a tcgen05.dealloc whose nCols is not the allocated count");
                }
                Some(_) => {
                    tmem.live.remove(&d);
                }
            }
        }
        Ok(())
    }

    /// `tcgen05.relinquish_alloc_permit` (the warp's first lane acts).
    pub(super) fn tcgen05_relinquish(&mut self) -> Result<(), KernelTrap> {
        let t = self.exec_val(ExecId::ThreadIdx(0))? as usize;
        if t % 32 == 0 {
            if let Some(c) = self.ctx.as_mut() {
                c.block.tmem.relinquished = true;
            }
        }
        Ok(())
    }

    /// The `Tensor` allocation `d` must be allocated (PTX ISA 9.5 9.7.18.1.2).
    fn require_tmem(&self, d: u32) -> Result<(), KernelTrap> {
        match &self.ctx {
            Some(c) if !c.block.tmem.live.contains_key(&d) => Err(KernelTrap::TmemMisuse {
                what: "tensor memory used before tcgen05.alloc or after tcgen05.dealloc",
            }),
            _ => Ok(()),
        }
    }

    /// The `rows` rows of `K` elements of the tile at `place`.
    fn tcgen05_tile(
        &mut self,
        place: &Place,
        rows: usize,
        layout: &crate::kernel::OperandLayout,
        k: usize,
    ) -> Result<Vec<Vec<Val>>, KernelTrap> {
        (0..rows)
            .map(|r| self.wgmma_row(place, r, layout, (k, ReadMark::Tcgen05)))
            .collect()
    }

    /// The `rows` rows of 32 `F4E2M1` elements of the tile at `place`, a `U8` `Shared` allocation holding two 16-byte slots
    /// per row (what a `CopyUnpack` writes): element `k` of a row is nibble `(k % 16) % 2` (0 = low) of byte
    /// `(k % 16) / 2` of slot `k / 16`. The padding bytes of a slot are never read.
    fn tcgen05_tile_f4(&mut self, place: &Place, rows: usize) -> Result<Vec<Vec<Val>>, KernelTrap> {
        let Place::Alloc { alloc, index } = place else {
            return Err(KernelTrap::Unsupported(
                "a tcgen05 tile that is not an allocation place",
            ));
        };
        let first = self.wgmma_int(index)?;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(32);
            for k in 0..32usize {
                let off = r * 32 + (k / 16) * 16 + (k % 16) / 2;
                let at_i = first + off as i128;
                let at = ScalarExpr::ConstInt(at_i, ElementKind::I64);
                let byte = self.alloc_load(*alloc, &at)?.f64() as u64;
                self.require_proxy_fenced(*alloc, at_i as usize)?;
                self.mark_tcgen05_read(*alloc, at_i as usize);
                let bits = if k % 2 == 0 {
                    byte & 0xf
                } else {
                    (byte >> 4) & 0xf
                };
                row.push(Val::Float(crate::cast_ref::decode_mx(
                    u128::from(bits),
                    2,
                    1,
                )));
            }
            out.push(row);
        }
        Ok(out)
    }

    /// The `rows` rows of `k` `F4E2M1` elements of the tile at `place`, a `U8` `Shared` allocation holding `k / 2` bytes
    /// per row with no padding (`.kind::mxf4`, `.kind::mxf4nvf4`: PTX ISA 9.5 9.7.18.10.4.6): element `k` of a row is nibble `k % 2`
    /// (0 = low) of byte `k / 2`.
    fn tcgen05_tile_f4_packed(
        &mut self,
        place: &Place,
        rows: usize,
        width: usize,
    ) -> Result<Vec<Vec<Val>>, KernelTrap> {
        let Place::Alloc { alloc, index } = place else {
            return Err(KernelTrap::Unsupported(
                "a tcgen05 tile that is not an allocation place",
            ));
        };
        let first = self.wgmma_int(index)?;
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(width);
            for k in 0..width {
                let at_i = first + (r * width / 2 + k / 2) as i128;
                let at = ScalarExpr::ConstInt(at_i, ElementKind::I64);
                let byte = self.alloc_load(*alloc, &at)?.f64() as u64;
                self.require_proxy_fenced(*alloc, at_i as usize)?;
                self.mark_tcgen05_read(*alloc, at_i as usize);
                let bits = if k % 2 == 0 {
                    byte & 0xf
                } else {
                    (byte >> 4) & 0xf
                };
                row.push(Val::Float(crate::cast_ref::decode_mx(
                    u128::from(bits),
                    2,
                    1,
                )));
            }
            out.push(row);
        }
        Ok(out)
    }

    /// The 32-bit word at tensor-memory `(lane, column)` of the allocation `alloc` (`cols` columns).
    fn tmem_word(
        &mut self,
        alloc: u32,
        cols: usize,
        lane: usize,
        col: usize,
    ) -> Result<u32, KernelTrap> {
        Ok(match self.alloc_load(alloc, &cell(lane * cols + col))? {
            Val::Float(f) => (f as f32).to_bits(),
            // the bits of a 32-bit cell, as the interpreter stores a `Tensor` element it has not typed
            Val::Raw(bits, _) => bits as u32,
            v => v.f64() as i64 as u32,
        })
    }

    /// The scale factors of `count` rows of `A` (`is_a`) or columns of `B`: `count` vectors of `bs.vec` values, from the
    /// words laid out as [`Tcgen05BlockScale`] says. For `B` the four 32-lane partitions must hold the same bytes.
    ///
    /// The bytes `id .. id + vec` of a row are numbered across column groups: byte `p` is byte `p % 4` of the word of
    /// group `p / 4`.
    /// A block-scale factor of B is the same in all four 32-lane partitions of tensor memory, over the bytes in use (`used_mask`).
    fn check_b_duplicated(
        &mut self,
        sa: ScaleAlloc,
        (lane, at): (usize, usize),
        (w, used_mask): (u32, u32),
    ) -> Result<(), KernelTrap> {
        let ScaleAlloc { alloc, cols } = sa;
        for part in 1..4 {
            if self.tmem_word(alloc, cols, 32 * part + lane, at)? & used_mask != w & used_mask {
                return Err(KernelTrap::TmemMisuse {
                    what: "a block-scale factor of B that is not duplicated to all four 32-lane partitions",
                });
            }
        }
        Ok(())
    }

    fn tcgen05_scales(
        &mut self,
        bs: &Tcgen05BlockScale,
        is_a: bool,
        count: usize,
    ) -> Result<Vec<Vec<f64>>, KernelTrap> {
        let (alloc, col_expr, id) = if is_a {
            (bs.sfa, &bs.sfa_col, bs.sfa_id)
        } else {
            (bs.sfb, &bs.sfb_col, bs.sfb_id)
        };
        self.require_tmem(alloc)?;
        let cols = self.tmem_columns(alloc);
        let sa = ScaleAlloc { alloc, cols };
        // one column of 128 lanes, or one column per 32 rows (columns); the next group of bytes is `stride` columns on
        let wide = is_a && bs.sfa_128_lane;
        let words = if wide { 1 } else { count.div_ceil(32) };
        let stride = scale_stride(is_a, wide, count);
        let (first, end) = (id as usize, (id + bs.vec) as usize);
        let groups = end.div_ceil(4);
        let col0 = usize::try_from(self.wgmma_int(col_expr)?)
            .ok()
            .filter(|c| c + (groups - 1) * stride + words <= cols)
            .ok_or(KernelTrap::AllocOutOfBounds { alloc })?;
        let decode = |byte: u32| decode_scale(bs.scale_ty, byte);
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let (lane, col) = if wide {
                (i, col0)
            } else {
                (i % 32, col0 + i / 32)
            };
            let mut row = Vec::with_capacity(bs.vec as usize);
            for group in 0..groups {
                let used = first.max(4 * group)..end.min(4 * group + 4);
                if used.is_empty() {
                    continue;
                }
                let at = col + group * stride;
                let w = self.tmem_word(alloc, cols, lane, at)?;
                if !is_a {
                    let used_mask = scale_used_mask(&used);
                    self.check_b_duplicated(sa, (lane, at), (w, used_mask))?;
                }
                row.extend(used.map(|p| decode((w >> (8 * (p % 4))) & 0xFF)));
            }
            out.push(row);
        }
        Ok(out)
    }

    /// The A and B operand tiles of a `Tcgen05Mma`: packed FP4, FP4 or a canonical tile, by the kind.
    fn tcgen05_operands(
        &mut self,
        st: &Stmt,
        (n, k): (usize, usize),
        (packed, bt): (bool, &unpopped_vocab::ElementKind),
    ) -> Result<(Vec<Vec<Val>>, Vec<Vec<Val>>), KernelTrap> {
        let Stmt::Tcgen05Mma {
            a,
            b,
            a_layout,
            b_layout,
            m: rows,
            ab,
            ..
        } = st
        else {
            unreachable!("tcgen05_operands is called for a Tcgen05Mma");
        };
        let fp4 = |t: &unpopped_vocab::ElementKind| *t == unpopped_vocab::ElementKind::F4E2M1;
        let a = if packed {
            self.tcgen05_tile_f4_packed(a, *rows as usize, k)?
        } else if fp4(ab) {
            self.tcgen05_tile_f4(a, *rows as usize)?
        } else {
            self.tcgen05_tile(a, *rows as usize, a_layout, k)?
        };
        let b = if packed {
            self.tcgen05_tile_f4_packed(b, n, k)?
        } else if fp4(bt) {
            self.tcgen05_tile_f4(b, n)?
        } else {
            self.tcgen05_tile(b, n, b_layout, k)?
        };
        Ok((a, b))
    }

    /// One cell of the product `D = A B + D`: the dot of row `m` of A and row `j` of B, with block scales, written to its lane.
    fn tcgen05_cell(
        &mut self,
        run: &MmaRun,
        (m, j): (usize, usize),
        (arow, brow): (&[Val], &[Val]),
    ) -> Result<(), KernelTrap> {
        // PTX ISA 9.5 Layout D (m = 128): row r is lane r. Layout F (m = 64): rows 16w..16w+15 are in warp w's
        // quadrant, in the half `d_lane` picks (Figures 221, 222)
        let lane = if run.rows == 64 {
            32 * (m / 16) + run.d_lane as usize + m % 16
        } else {
            m
        };
        if run.disable[lane / 32] >> (lane % 32) & 1 != 0 {
            return Ok(());
        }
        let at = cell(lane * run.cols + run.col0 + j);
        let c = if !run.accumulate {
            0.0
        } else if run.half_acc {
            // the old D is a word whose low 16 bits are a binary16
            let w = self.alloc_load(run.d, &at)?.f64() as u64;
            f16_to_f64((w & 0xFFFF) as u16)
        } else {
            self.alloc_load(run.d, &at)?.f64()
        };
        // `tf32` operands are rounded before the product (`cvt.rna.tf32.f32`)
        let operand = |v: &Val| if run.narrow { tf32(v.f64()) } else { v.f64() };
        let sum = arow.iter().zip(brow).enumerate().fold(c, |s, (i, (x, y))| {
            let scale = run
                .scales
                .as_ref()
                .map_or(1.0, |(sa, sb, chunk)| sa[m][i / chunk] * sb[j][i / chunk]);
            s + run.sign * scale * (operand(x) * operand(y))
        });
        let out = if run.acc == unpopped_vocab::ElementKind::I32 {
            // exact in `f64`; the `.s32` accumulator wraps (this statement carries no saturate bit)
            Val::Int(i128::from(sum as i64 as i32))
        } else if run.half_acc {
            let h = to_f16(sum) as f32;
            Val::Int(i128::from(f32_to_f16_bits(h)))
        } else {
            Val::Float(f64::from(sum as f32))
        };
        self.alloc_store(run.d, &at, out)?;
        Ok(())
    }

    /// The tensor columns of allocation `d` and the first column of `D`, which must fit `n` columns.
    fn tcgen05_dest(
        &mut self,
        d: u32,
        d_col: &ScalarExpr,
        n: usize,
    ) -> Result<(usize, usize), KernelTrap> {
        self.require_tmem(d)?;
        let cols = self.tmem_columns(d);
        let col0 = usize::try_from(self.wgmma_int(d_col)?)
            .ok()
            .filter(|c| c + n <= cols)
            .ok_or(KernelTrap::AllocOutOfBounds { alloc: d })?;
        Ok((cols, col0))
    }

    /// Block scaling: one scale per chunk of `K / vec` elements of a row of A and a column of B (PTX ISA 9.5 9.7.18.10.7).
    fn tcgen05_block_scales(
        &mut self,
        block_scale: &Option<Tcgen05BlockScale>,
        (rows, n, k): (usize, usize, usize),
    ) -> Result<Option<(Vec<Vec<f64>>, Vec<Vec<f64>>, usize)>, KernelTrap> {
        match block_scale {
            Some(bs) => Ok(Some((
                self.tcgen05_scales(bs, true, rows)?,
                self.tcgen05_scales(bs, false, n)?,
                k / bs.vec as usize,
            ))),
            None => Ok(None),
        }
    }

    /// Everything a `Tcgen05Mma` needs before its cells run: the shared run state and the A and B tiles.
    fn tcgen05_prepare(&mut self, st: &Stmt) -> Result<(MmaRun, Tiles), KernelTrap> {
        let Stmt::Tcgen05Mma {
            n,
            d,
            d_col,
            scale_d,
            m: rows,
            d_lane,
            ab,
            acc,
            negate_a,
            negate_b,
            b_ty,
            disable_output_lane,
            block_scale,
            ..
        } = st
        else {
            unreachable!("tcgen05_mma is called for a Tcgen05Mma");
        };
        require_runnable_mma(st)?;
        let (n, d) = (*n as usize, *d);
        let (cols, col0) = self.tcgen05_dest(d, d_col, n)?;
        let accumulate = self.wgmma_int(scale_d)? != 0;
        // negating A's or B's elements flips every product's sign; both cancel
        let sign = if negate_a ^ negate_b { -1.0 } else { 1.0 };
        // `.kind::f8f6f4` takes K = 32 per instruction, the 16-bit kinds 16, `.kind::tf32` 8 (PTX ISA 9.5 Table 50)
        let bt = b_ty.unwrap_or(*ab);
        let narrow = *ab == unpopped_vocab::ElementKind::F32;
        let packed = matches!(
            block_scale.as_ref().map(|s| s.kind),
            Some(Tcgen05ScaleKind::Mxf4 | Tcgen05ScaleKind::Mxf4Nvf4)
        );
        let k = mma_k(ab, narrow, (packed, block_scale));
        let (a, b) = self.tcgen05_operands(st, (n, k), (packed, &bt))?;
        let scales = self.tcgen05_block_scales(block_scale, (*rows as usize, n, k))?;
        let run = MmaRun {
            d,
            cols,
            col0,
            rows: *rows,
            d_lane: *d_lane,
            disable: *disable_output_lane,
            accumulate,
            half_acc: *acc == unpopped_vocab::ElementKind::F16,
            sign,
            narrow,
            acc: *acc,
            scales,
        };
        Ok((run, (a, b)))
    }

    /// Run a `Tcgen05Mma`: `D` of `n` columns from `d_col` of the tensor allocation `d`.
    pub(super) fn tcgen05_mma(&mut self, st: &Stmt) -> Result<(), KernelTrap> {
        let (run, (a, b)) = self.tcgen05_prepare(st)?;
        for (m, arow) in a.iter().enumerate() {
            for (j, brow) in b.iter().enumerate() {
                self.tcgen05_cell(&run, (m, j), (arow, brow))?;
            }
        }
        Ok(())
    }

    /// Run a unicast `Tcgen05Cp` (ROADMAP U61): `.128x256b` or `.128x128b`, `.cta_group::1`, with or without decompression
    /// (`unpack`: each packed 16-byte source word expands to one 16-byte destination word), a K-major `Canonical` source, swizzled or not (design-wgmma-descriptors.md 5m, 5c; the walk is
    /// `OperandLayout::element_offset_sized`). Lane `l = 8 i + r` of the destination receives the 16-byte words at byte
    /// offsets `16 r + i SBO + c LBO` of the source (swizzled: `16 s r + i SBO + 16 c`, then the XOR), `c` in `0..2` (`.128x128b`:
    /// `c = 0` only), as the 32-bit cells `col + 4 c .. col + 4 c + 4` of that lane. The source bytes are logged
    /// `Shared` reads by the issuer (proxy-fenced as `Tcgen05Mma`'s are), the cells logged writes by the issuer, so a
    /// reader needs the `Tcgen05Commit` acquire as it does after a `Tcgen05Mma`. Every other form is refused by name.
    pub(super) fn tcgen05_cp(&mut self, st: &Stmt) -> Result<(), KernelTrap> {
        let Stmt::Tcgen05Cp {
            shape,
            unpack,
            src,
            layout,
            d,
            d_col,
            two_block,
        } = st
        else {
            unreachable!("tcgen05_cp is called for a Tcgen05Cp");
        };
        let words_per_lane = cp_form(shape, *two_block, layout)?;
        let refuse = |what| Err(KernelTrap::Unsupported(what));
        let Place::Alloc { alloc, index } = src else {
            return refuse("tcgen05.cp: the source is not an allocation place");
        };
        self.require_tmem(*d)?;
        let cols = self.tmem_columns(*d);
        let col0 = usize::try_from(self.wgmma_int(d_col)?)
            .ok()
            .filter(|c| c + 4 * words_per_lane <= cols)
            .ok_or(KernelTrap::AllocOutOfBounds { alloc: *d })?;
        let first = self.wgmma_int(index)?;
        let dst_elem = self.alloc_k.allocs[*d as usize].elem;
        for lane in 0..M {
            for c in 0..words_per_lane {
                let words = self.cp_dest_words(*alloc, first, layout, (lane, c), *unpack)?;
                for (w, bits) in words.into_iter().enumerate() {
                    let cell_at = cell(lane * cols + col0 + 4 * c + w);
                    self.alloc_store(*d, &cell_at, Val::Raw(u128::from(bits), dst_elem))?;
                }
            }
        }
        Ok(())
    }

    /// The four 32-bit cells destination word `c` of `lane` receives: source bytes `16 c .. 16 c + 16` of the lane's row
    /// (through the descriptor's K-major walk), or, with `unpack`, the 16 bytes the packed data of that source word
    /// decompresses to (PTX ISA 9.5 9.7.18.9.1). The expanded values never depend on the padding; the read set is limited to the data words by construction, which no test pins.
    fn cp_dest_words(
        &mut self,
        alloc: u32,
        first: i128,
        layout: &crate::kernel::OperandLayout,
        (lane, c): (usize, usize),
        unpack: Option<Tcgen05CpUnpack>,
    ) -> Result<[u32; 4], KernelTrap> {
        let read = unpack.map_or(4, |u| u.data_bytes() / 4);
        let mut src = [0u32; 4];
        for (w, slot) in src.iter_mut().enumerate().take(read) {
            // byte `16 c + 4 w` of the lane's row, through the descriptor's K-major walk and swizzle
            let byte = layout.element_offset_sized(lane, 16 * c + 4 * w, 1).ok_or(
                KernelTrap::Unsupported(
                    "tcgen05.cp: the source layout lacks an offset the walk needs",
                ),
            )?;
            *slot = self.cp_source_word(alloc, first, byte)?;
        }
        Ok(match unpack {
            None => src,
            Some(u) => unpack_word(u, src),
        })
    }

    /// The 32-bit word at byte `byte` of the `Shared` allocation `alloc`, counted from element `first`, as the
    /// `4 / es` source elements it spans: each a proxy-fenced, marked `Tcgen05` read of the issuer.
    fn cp_source_word(&mut self, alloc: u32, first: i128, byte: usize) -> Result<u32, KernelTrap> {
        let ty = self.alloc_k.allocs[alloc as usize].elem;
        let es = (crate::types::elem_bits(ty) / 8).max(1);
        if es > 4 {
            return Err(KernelTrap::Unsupported(
                "tcgen05.cp: a source element wider than 32 bits is not interpreted",
            ));
        }
        let mut bytes = [0u8; 4];
        for e in 0..4 / es {
            let at_i = first + (byte / es + e) as i128;
            let at = ScalarExpr::ConstInt(at_i, ElementKind::I64);
            let v = self.alloc_load(alloc, &at)?;
            self.require_proxy_fenced(alloc, at_i as usize)?;
            self.mark_tcgen05_read(alloc, at_i as usize);
            store_val(v, ty, &mut bytes, e);
        }
        Ok(u32::from_le_bytes(bytes))
    }

    /// Run a one-block `Tcgen05Shift`: every cell it reads or writes is a logged access of the issuing thread.
    pub(super) fn tcgen05_shift(
        &mut self,
        d: u32,
        lane: &ScalarExpr,
        col: &ScalarExpr,
    ) -> Result<(), KernelTrap> {
        self.require_tmem(d)?;
        let cols = self.tmem_columns(d);
        let lane = usize::try_from(self.wgmma_int(lane)?)
            .ok()
            .filter(|l| *l < M && l % SHIFT_ROWS == 0)
            .ok_or(KernelTrap::TmemMisuse {
                what: "a tcgen05.shift whose lane is not 0, 32, 64 or 96",
            })?;
        let col = usize::try_from(self.wgmma_int(col)?)
            .ok()
            .filter(|c| c.checked_add(SHIFT_COLS).is_some_and(|end| end <= cols))
            .ok_or(KernelTrap::AllocOutOfBounds { alloc: d })?;
        let Some(c) = self.ctx.as_mut() else {
            return Err(KernelTrap::Unsupported("tensor memory outside run_launch"));
        };
        for (from, to) in shift_moves(cols, lane, col) {
            c.log_shared(d, from, MemorySpace::Tensor, AccessKind::Read)?;
            c.log_shared_write(d, to, MemorySpace::Tensor, AccessKind::Write, false)?;
        }
        // row `lane` loses its value, which is a write too
        for i in lane * cols + col..lane * cols + col + SHIFT_COLS {
            c.log_shared_write(d, i, MemorySpace::Tensor, AccessKind::Write, false)?;
        }
        let m = c
            .mem_mut(d, MemorySpace::Tensor)
            .expect("the tensor allocation has an instance");
        shift_cells(&mut m.bytes, &mut m.init, cols, lane, col);
        Ok(())
    }

    /// Run a `Tcgen05St`: this thread's registers of `src` into its cells of `dst`.
    pub(super) fn tcgen05_st(
        &mut self,
        dst: u32,
        col: &ScalarExpr,
        count: u32,
        src: u32,
        shape: TmemShape,
        pack: bool,
    ) -> Result<(), KernelTrap> {
        for (r, at) in self.tmem_cells(dst, col, count, shape, pack)? {
            let mut v = self.alloc_load(src, &cell(r))?;
            if pack {
                v = self.low_half_as(v, src, dst);
            }
            self.alloc_store(dst, &cell(at), v)?;
            self.ctx
                .as_mut()
                .expect("tmem_cells found a launch context")
                .mark_tmem_store(dst, at);
        }
        Ok(())
    }

    /// Run a `Tcgen05Ld`: this thread's cells of `src` into its registers `dst`.
    pub(super) fn tcgen05_ld(&mut self, st: &Stmt) -> Result<(), KernelTrap> {
        let Stmt::Tcgen05Ld {
            src,
            col,
            count,
            dst,
            shape,
            pack,
            red,
            compress,
        } = st
        else {
            unreachable!("tcgen05_ld is called for a Tcgen05Ld");
        };
        let (src, dst, count, shape, pack) = (*src, *dst, *count, *shape, *pack);
        let (red, compress) = (red.as_ref(), compress.as_ref());
        let mut seen = Vec::new();
        for (r, at) in self.tmem_cells(src, col, count, shape, pack)? {
            let mut v = self.alloc_load(src, &cell(at))?;
            if let Val::Raw(bits, _) = v {
                seen.push(bits as u32);
            }
            if pack {
                v = self.low_half_as(v, src, dst);
            }
            if compress.is_none() {
                self.alloc_store(dst, &cell(r), v)?;
            }
            self.ctx
                .as_mut()
                .expect("tmem_cells found a launch context")
                .mark_tmem_load(src, at);
        }
        if let Some(c) = compress {
            self.store_compressed(&seen, c, dst)?;
        }
        if let Some(red) = red {
            let dt = self.alloc_k.allocs[src as usize].elem;
            let out = reduce_bits(&seen, dt, red);
            self.alloc_store(red.dst, &cell(0), Val::Raw(u128::from(out), dt))?;
        }
        Ok(())
    }

    /// The compressed form of the words a `tcgen05.ld` read: the kept values go to `dst`, the metadata words to `c.mdata`.
    fn store_compressed(
        &mut self,
        seen: &[u32],
        c: &Tcgen05Compress,
        dst: u32,
    ) -> Result<(), KernelTrap> {
        let (kept, words) = spcompress_bits(seen, c);
        for (i, bits) in kept.into_iter().enumerate() {
            let v = Val::Raw(u128::from(bits), ElementKind::F32);
            self.alloc_store(dst, &cell(i), v)?;
        }
        for (i, w) in words.into_iter().enumerate() {
            let v = Val::Raw(u128::from(w), ElementKind::U32);
            self.alloc_store(c.mdata, &cell(i), v)?;
        }
        Ok(())
    }

    /// `tcgen05.wait::ld` (`store = false`) or `tcgen05.wait::st` by this thread.
    pub(super) fn tmem_wait(&mut self, store: bool) -> Result<(), KernelTrap> {
        let c = self
            .ctx
            .as_mut()
            .ok_or(KernelTrap::Unsupported("tensor memory outside run_launch"))?;
        if store {
            c.tmem_wait_st()
        } else {
            c.tmem_wait_ld()
        }
    }

    /// The low 16 bits of `v`, an element of allocation `from`, as an element of allocation `to` (zero above them).
    fn low_half_as(&mut self, v: Val, from: u32, to: u32) -> Val {
        let dtype = |a: u32| self.alloc_k.allocs[a as usize].elem;
        let (from, to) = (dtype(from), dtype(to));
        let mut bytes = [0u8; 32];
        store_val(v, from, &mut bytes, 0);
        bytes[2..].fill(0);
        load_val(&bytes, 0, to)
    }

    /// For each register-side element `r` of this thread, the tensor-memory cell it moves (with `pack`, two elements
    /// and two adjacent cells per register). The whole instruction's columns must be inside the allocation, whichever
    /// of them this thread reaches.
    fn tmem_cells(
        &mut self,
        tmem: u32,
        col: &ScalarExpr,
        count: u32,
        shape: TmemShape,
        pack: bool,
    ) -> Result<Vec<(usize, usize)>, KernelTrap> {
        let t = self.exec_val(ExecId::ThreadIdx(0))? as usize;
        self.require_tmem(tmem)?;
        let chunk = 32 * ((t / 32) % 4);
        let cols = self.tmem_columns(tmem);
        let split = match shape {
            TmemShape::L16B32X2 { split_cols, .. } => split_cols as usize,
            _ => 0,
        };
        let wide: u32 = if pack { 2 } else { 1 };
        let width = (wide * count * shape.columns()) as usize + split;
        let col0 = usize::try_from(self.wgmma_int(col)?)
            .ok()
            .filter(|c| c.checked_add(width).is_some_and(|end| end <= cols))
            .ok_or(KernelTrap::AllocOutOfBounds { alloc: tmem })?;
        Ok((0..wide * shape.registers() * count)
            .map(|e| {
                let (lane, c) = shape.cell((t % 32) as u32, e / wide);
                // the split offset is part of the address, so packing widens only what is past it
                let skip = match shape {
                    TmemShape::L16B32X2 { split_cols, .. } if t % 32 >= 16 => split_cols,
                    _ => 0,
                };
                let c = skip + wide * (c - skip) + e % wide;
                (
                    e as usize,
                    (chunk + lane as usize) * cols + col0 + c as usize,
                )
            })
            .collect())
    }
}

/// The form of a `Tcgen05Cp` the oracle interprets: the 16-byte words per lane, or a refusal by name for every other
/// form.
fn cp_form(
    shape: &Tcgen05CpShape,
    two_block: bool,
    layout: &crate::kernel::OperandLayout,
) -> Result<usize, KernelTrap> {
    let refuse = |what| Err(KernelTrap::Unsupported(what));
    let words_per_lane = match shape {
        Tcgen05CpShape::L128B256 => 2usize,
        Tcgen05CpShape::L128B128 => 1,
        _ => {
            return refuse(
                "tcgen05.cp: only the unicast .128x256b and .128x128b shapes are interpreted",
            );
        }
    };
    if two_block {
        return refuse("tcgen05.cp: .cta_group::2 is not interpreted");
    }
    if !matches!(
        layout,
        crate::kernel::OperandLayout::Canonical {
            major: crate::kernel::Major::K,
            ..
        }
    ) {
        return refuse("tcgen05.cp: only a K-major canonical source is interpreted");
    }
    Ok(words_per_lane)
}

/// The 16 bytes one packed source word decompresses to, as four little-endian 32-bit cells (PTX ISA 9.5 Figures 197-201):
/// element `i` is bits `[4 i, 4 i + 4)` (4-bit) or `[6 i, 6 i + 6)` (6-bit) of the data bytes, low bits first (the
/// repo's reading of the figures, design-wgmma-descriptors.md 5j). A 4-bit element `S E2 M1` becomes the byte
/// `0 0 S E2 M1 0 0` (the value shifted left by two); a 6-bit element becomes the byte `0 0` followed by its six bits,
/// for both E3M2 and E2M3. `data` holds the data words (2 for 4-bit, 3 for 6-bit); the rest is ignored.
fn unpack_word(u: Tcgen05CpUnpack, data: [u32; 4]) -> [u32; 4] {
    let bits_per = u.element_bits();
    let (lo, hi) = (
        u64::from(data[0]) | u64::from(data[1]) << 32,
        u64::from(data[2]),
    );
    let stream = u128::from(lo) | u128::from(hi) << 64;
    let mut out = [0u8; 16];
    for (i, byte) in out.iter_mut().enumerate() {
        let v = ((stream >> (bits_per * i)) & ((1u128 << bits_per) - 1)) as u8;
        *byte = if bits_per == 4 { v << 2 } else { v };
    }
    std::array::from_fn(|w| {
        u32::from_le_bytes([out[4 * w], out[4 * w + 1], out[4 * w + 2], out[4 * w + 3]])
    })
}

/// The `.spcompress` of `values` (`f32` bit patterns): the kept values in column order and the packed 2-bit indices.
fn spcompress_bits(values: &[u32], c: &Tcgen05Compress) -> (Vec<u32>, Vec<u32>) {
    let key = |b: u32| {
        let f = f32::from_bits(b);
        let f = if c.abs { f.abs() } else { f };
        if c.max { f } else { -f }
    };
    // larger is kept first; a NaN outranks everything; `-0.0` below `+0.0`; a tie keeps the lower column
    let rank = |b: u32| {
        let k = key(b);
        (k.is_nan(), f64::from(k))
    };
    let (mut kept, mut words) = (Vec::new(), vec![0u32; values.len().div_ceil(32)]);
    for group in values.chunks(4) {
        let mut order: Vec<usize> = (0..group.len()).collect();
        order.sort_by(|&a, &b| {
            let (ra, rb) = (rank(group[a]), rank(group[b]));
            rb.0.cmp(&ra.0).then(rb.1.total_cmp(&ra.1)).then(a.cmp(&b))
        });
        let mut pick = order[..2].to_vec();
        pick.sort_unstable();
        for i in pick {
            let j = kept.len();
            words[j / 16] |= (i as u32) << (2 * (j % 16));
            kept.push(group[i]);
        }
    }
    (kept, words)
}

/// The `.red` result of `values` (32-bit patterns of `dt`): see [`Tcgen05Reduce`].
fn reduce_bits(values: &[u32], dt: ElementKind, red: &Tcgen05Reduce) -> u32 {
    let better = |new: bool, old: bool| if red.max { new } else { old };
    match dt {
        ElementKind::I32 => values
            .iter()
            .map(|&b| b as i32)
            .reduce(|a, b| if better(b > a, b < a) { b } else { a })
            .map_or(0, |v| v as u32),
        ElementKind::U32 => values
            .iter()
            .copied()
            .reduce(|a, b| if better(b > a, b < a) { b } else { a })
            .unwrap_or(0),
        _ => {
            let vals = values.iter().map(|&b| {
                let f = f32::from_bits(b);
                if red.abs { f.abs() } else { f }
            });
            let nan = f32::from_bits(0x7fff_ffff);
            if red.nan && vals.clone().any(f32::is_nan) {
                return nan.to_bits();
            }
            vals.filter(|f| !f.is_nan())
                .reduce(|a, b| if better(b > a, b < a) { b } else { a })
                .unwrap_or(nan)
                .to_bits()
        }
    }
}

/// The tensor-memory allocation a block-scale factor is in, and its width in columns.
#[derive(Clone, Copy)]
struct ScaleAlloc {
    alloc: u32,
    cols: usize,
}

/// The bytes of a 32-bit tensor-memory word that the scale positions `used` select.
fn scale_used_mask(used: &std::ops::Range<usize>) -> u32 {
    used.clone().fold(0u32, |m, p| m | (0xFF << (8 * (p % 4))))
}

/// How many tensor-memory columns the next group of four scale bytes is on: 1 for the 128-lane form of A, 4 otherwise, and 8
/// for a B of more than 128 rows.
fn scale_stride(is_a: bool, wide: bool, count: usize) -> usize {
    match (is_a, wide) {
        (true, true) => 1,
        (true, false) => 4,
        (false, _) if count > 128 => 8,
        (false, _) => 4,
    }
}

/// One block-scale byte as the number it stands for, in the scale type `ty`.
fn decode_scale(ty: ElementKind, byte: u32) -> f64 {
    match ty {
        ElementKind::F8UE4M3 => crate::cast_ref::decode_ue4m3(u128::from(byte)),
        ElementKind::F8UE5M3 => crate::cast_ref::decode_ue5m3(u128::from(byte)),
        _ => crate::cast_ref::decode_e8m0(u128::from(byte)),
    }
}

/// K per instruction: the block-scale K for the packed kinds, 8 for `.kind::tf32`, 16 for the 16-bit kinds, else 32.
fn mma_k(
    ab: &unpopped_vocab::ElementKind,
    narrow: bool,
    (packed, block_scale): (bool, &Option<crate::kernel::Tcgen05BlockScale>),
) -> usize {
    if let (true, Some(bs)) = (packed, block_scale) {
        bs.k as usize
    } else if narrow {
        8
    } else if matches!(
        ab,
        unpopped_vocab::ElementKind::F16
            | unpopped_vocab::ElementKind::Bf16
            | unpopped_vocab::ElementKind::S1Z4M11
    ) {
        16
    } else {
        32
    }
}

/// What every cell of one `Tcgen05Mma` shares: where `D` is, its lane layout, the accumulate mode, the operand rounding and the
/// block scales.
struct MmaRun {
    d: u32,
    cols: usize,
    col0: usize,
    rows: u32,
    d_lane: u32,
    disable: [u32; 4],
    accumulate: bool,
    half_acc: bool,
    sign: f64,
    narrow: bool,
    acc: ElementKind,
    scales: Option<(Vec<Vec<f64>>, Vec<Vec<f64>>, usize)>,
}

/// The A and B operand tiles of a `Tcgen05Mma`.
type Tiles = (Vec<Vec<Val>>, Vec<Vec<Val>>);

/// A `Tcgen05Mma` the interpreter runs: A from a Shared tile, no `.collector::a` usage.
fn require_runnable_mma(st: &Stmt) -> Result<(), KernelTrap> {
    let Stmt::Tcgen05Mma {
        a_tmem,
        collector_a,
        ..
    } = st
    else {
        unreachable!("require_runnable_mma is called for a Tcgen05Mma");
    };
    // `Some(Discard)` spells the instruction's default, so it runs as `None` does.
    let usage = collector_a.is_some_and(|op| op != Tcgen05CollectorOp::Discard);
    if a_tmem.is_some() || usage {
        return Err(KernelTrap::Unsupported(
            "tcgen05.mma with A in tensor memory or a .collector::a usage (NVIDIA only; the interpreter does not run it)",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 128 rows of `cols` cells, cell `i` holding `i`.
    fn memory(cols: usize) -> (Vec<u8>, Vec<bool>) {
        let bytes = (0..M * cols).flat_map(|i| (i as u32).to_le_bytes());
        (bytes.collect(), vec![true; M * cols])
    }

    fn word(bytes: &[u8], i: usize) -> usize {
        u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()) as usize
    }

    #[test]
    fn a_shift_moves_each_row_of_the_strip_down_one_and_nothing_else() {
        let (cols, lane, col) = (32, 64, 8);
        let (mut bytes, mut init) = memory(cols);
        shift_cells(&mut bytes, &mut init, cols, lane, col);
        for row in 0..M {
            for c in 0..cols {
                let i = row * cols + c;
                let in_strip = (col..col + SHIFT_COLS).contains(&c);
                if in_strip && row == lane {
                    assert!(!init[i], "row {row} column {c} is left uninitialised");
                    continue;
                }
                assert!(init[i]);
                let moved = in_strip && (lane + 1..lane + SHIFT_ROWS).contains(&row);
                let expected = if moved { i - cols } else { i };
                assert_eq!(word(&bytes, i), expected, "row {row} column {c}");
            }
        }
    }

    #[test]
    fn a_shift_carries_the_uninitialised_marks_with_the_rows() {
        let cols = 8;
        let (mut bytes, mut init) = memory(cols);
        init[3 * cols..4 * cols].fill(false);
        shift_cells(&mut bytes, &mut init, cols, 0, 0);
        let unset: Vec<usize> = (0..M).filter(|row| !init[row * cols]).collect();
        assert_eq!(unset, [0, 4]);
    }
}
