// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What a `Stmt::Wgmma` computes** (ROADMAP U7 slice S4, option A: no swizzle, no descriptor bits). The 128 threads of
//! a warpgroup stop at the statement. Thread `t` reads, as ordinary logged `Shared` loads, row `t` of `A` (when `t < 64`)
//! and rows `t` and `t + 128` of `B` (when below `n`), 16 elements each (both tiles are K-major, row-major), and hands
//! them over with its current accumulator fragment (only when `scale_d` is nonzero). When all 128 have arrived,
//! [`compute`] forms `D = A.B + scale_d * C`: every product is exact in `f64`, the sum starts from `C` and takes the 16
//! products in ascending `k`, and it is rounded once to the accumulator type, the same contract as `Stmt::Mma`. Each
//! thread's share of `D` is queued on the thread and written to its `Private` fragment at the `WgmmaWait` that covers
//! its committed group.
//!
//! **Fragment layout** (`wgmma.m64nNk16`, from the PTX ISA description; no ISA text was read in this repository): warp
//! `w` holds rows `16 w ..`, and value `v` of lane `l` is n8 block `v / 4`, row `l / 4 + 8 * ((v % 4) / 2)`, column
//! `2 * (l % 4) + v % 2` within the block.

use super::Val;
use super::accum_policy::{tf32, to_f16};
use super::kernel_eval::{KernelTrap, Machine};
use crate::exec::ExecId;
use crate::ir::ScalarExpr;
use crate::kernel::{OperandLayout, Place, Stmt};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

/// Which async operation reads a tile through [`Machine::wgmma_row`], and so which completion signal ends the read being in flight: a
/// `Wgmma`'s is its `WgmmaWait`, a `Tcgen05Mma`'s the `Tcgen05Commit` that follows it (ROADMAP U51).
#[derive(Clone, Copy)]
pub(super) enum ReadMark {
    /// A `Wgmma`.
    Wgmma,
    /// A `Tcgen05Mma`.
    Tcgen05,
}

/// Threads in a warpgroup.
pub(super) const WARPGROUP: usize = 128;
/// Rows of `A` and of `D`.
const M: usize = 64;
/// Elements along `k` for the 16-bit input types (one instruction).
const K: usize = 16;
/// Elements along `k` for the 8-bit float types (`m64nNk32`).
const K_FP8: usize = 32;
/// Elements along `k` for `tf32` (`m64nNk8`).
const K_TF32: usize = 8;
/// `K` of `.b1` (`m64nNk256`).
const K_B1: usize = 256;

/// One thread's hand-over.
#[derive(Clone, Debug)]
pub(super) struct WgmmaContribution {
    pub(super) n: usize,
    pub(super) acc: ElementKind,
    /// Elements along `k`: 16, 32 for the 8-bit float inputs, or 8 for `tf32` (whose elements are rounded to tf32
    /// before their products).
    pub(super) k: usize,
    /// Limit the integer sum to the `i32` range instead of wrapping.
    pub(super) satfinite: bool,
    /// Row `t` of `A`, for `t < 64` (from `Shared`).
    pub(super) a_row: Option<Vec<Val>>,
    /// This thread's `A` fragment (8 values, 16 for 8-bit floats, 4 for `tf32`) when `A` comes from registers.
    pub(super) a_frag: Option<Vec<Val>>,
    /// Rows of `B` this thread read: `(row, elements)`.
    pub(super) b_rows: Vec<(usize, Vec<Val>)>,
    pub(super) scale_d: bool,
    /// The thread's current accumulator fragment (empty when `scale_d` is 0).
    pub(super) c: Vec<Val>,
    /// The `Private` allocation `D` lands in.
    pub(super) d: u32,
}

/// The `(row, column)` of `D` that value `v` of thread `t` (in the warpgroup) holds.
fn position(t: usize, v: usize) -> (usize, usize) {
    let (w, l) = (t / 32, t % 32);
    (
        16 * w + l / 4 + 8 * ((v % 4) / 2),
        8 * (v / 4) + 2 * (l % 4) + v % 2,
    )
}

/// The `(row, column)` of `A` that value `i` of thread `t` holds when `A` is in registers (PTX ISA 9.5 Figure 151, a page
/// image; cross-checked against the PTX text for `mma.m16n8k16` A and CUTLASS's `GMMA::ALayout_64x16`: see
/// `tests/kernel_wgmma.rs`, `fill_a_fragment`): warp
/// `w` holds rows `16 w ..`; lane `l` holds rows `l / 4` and `l / 4 + 8`, columns `2 * (l % 4)` and `+ 1`, and the same
/// again 8 columns on.
fn a_position(t: usize, i: usize) -> (usize, usize) {
    let (w, l) = (t / 32, t % 32);
    (
        16 * w + l / 4 + 8 * ((i / 2) % 2),
        2 * (l % 4) + i % 2 + 8 * (i / 4),
    )
}

/// [`a_position`] for the sixteen 8-bit values of `m64nNk32` (PTX ISA 9.5 9.7.16.5.10's `mma.m16n8k32` `A` formulas for
/// one warp; CUTLASS `GMMA::ALayout_64x32` at 5c179ede agrees, with warp `w` at rows `16 w ..`).
fn a_position_k32(t: usize, i: usize) -> (usize, usize) {
    let (w, l) = (t / 32, t % 32);
    (
        16 * w + l / 4 + 8 * ((i / 4) % 2),
        4 * (l % 4) + i % 4 + 16 * (i / 8),
    )
}

/// [`a_position`] for the four `tf32` values of `m64nNk8` (CUTLASS `GMMA::ALayout_64x8` at 5c179ede; PTX ISA 9.5
/// 9.7.16.5.7's `mma.m16n8k8` `tf32` `A` formulas give the same within a warp): rows `l / 4` and `l / 4 + 8`, columns
/// `l % 4` and `l % 4 + 4`.
fn a_position_tf32(t: usize, i: usize) -> (usize, usize) {
    let (w, l) = (t / 32, t % 32);
    (16 * w + l / 4 + 8 * (i % 2), l % 4 + 4 * (i / 2))
}

/// The rows of `A` (64) and of `B` (`n`) the threads read, in row order.
#[allow(
    clippy::type_complexity,
    reason = "the pair of row-reference vectors is local to this one helper; a named type would add nothing"
)]
fn tile_rows(lanes: &[WgmmaContribution]) -> Result<(Vec<Vec<Val>>, Vec<&Vec<Val>>), KernelTrap> {
    let k = lanes[0].k;
    let a: Vec<Vec<Val>> = if lanes[0].a_frag.is_some() {
        // `A` in registers: scatter every thread's fragment to its (row, column)
        let mut rows: Vec<Vec<Option<Val>>> = vec![vec![None; k]; M];
        for (t, l) in lanes.iter().enumerate() {
            let frag = l.a_frag.as_ref().ok_or(KernelTrap::Unsupported(
                "a wgmma whose threads disagree on where A is",
            ))?;
            for (i, v) in frag.iter().enumerate() {
                let (row, col) = if k == K_FP8 {
                    a_position_k32(t, i)
                } else if k == K_TF32 {
                    a_position_tf32(t, i)
                } else {
                    a_position(t, i)
                };
                rows[row][col] = Some(*v);
            }
        }
        rows.into_iter()
            .map(|r| r.into_iter().collect::<Option<Vec<Val>>>())
            .collect::<Option<_>>()
            .ok_or(KernelTrap::Unsupported(
                "a wgmma A element no fragment held",
            ))?
    } else {
        (0..M)
            .map(|r| {
                lanes[r]
                    .a_row
                    .clone()
                    .ok_or(KernelTrap::Unsupported("a wgmma A row no thread read"))
            })
            .collect::<Result<_, _>>()?
    };
    let mut b: Vec<Option<&Vec<Val>>> = vec![None; lanes[0].n];
    for l in lanes {
        for (r, row) in &l.b_rows {
            b[*r] = Some(row);
        }
    }
    let b = b
        .into_iter()
        .collect::<Option<_>>()
        .ok_or(KernelTrap::Unsupported("a wgmma B row no thread read"))?;
    Ok((a, b))
}

/// The accumulator `C` as a row-major `64 x n` matrix: the threads' fragments when `scale_d` is set, otherwise zero.
fn accumulator(lanes: &[WgmmaContribution]) -> Vec<f64> {
    let n = lanes[0].n;
    let mut c = vec![0.0f64; M * n];
    if lanes[0].scale_d {
        for (t, l) in lanes.iter().enumerate() {
            for (v, x) in l.c.iter().enumerate() {
                let (row, col) = position(t, v);
                c[row * n + col] = x.f64();
            }
        }
    }
    c
}

/// Every thread's `D` fragment, in thread order.
pub(super) fn compute(lanes: &[WgmmaContribution]) -> Result<Vec<Vec<Val>>, KernelTrap> {
    if lanes.len() != WARPGROUP {
        return Err(KernelTrap::Unsupported(
            "a wgmma over a group that is not 128 threads",
        ));
    }
    let (n, acc) = (lanes[0].n, lanes[0].acc);
    let (a, b) = tile_rows(lanes)?;
    let c = accumulator(lanes);
    let dot = |row: usize, col: usize| -> Val {
        // `tf32` elements are rounded before the product (`cvt.rna`)
        let operand = |v: Val| {
            if lanes[0].k == K_TF32 {
                tf32(v.f64())
            } else {
                v.f64()
            }
        };
        let sum = a[row]
            .iter()
            .zip(b[col])
            .fold(c[row * n + col], |s, (x, y)| s + operand(*x) * operand(*y));
        match acc {
            // every integer sum here is far inside `f64`'s exact range; the `.s32` accumulator wraps, or saturates with `.satfinite` (`as` clamps)
            ElementKind::I32 if lanes[0].satfinite => Val::Int(i128::from(sum as i32)),
            ElementKind::I32 => Val::Int(i128::from(sum as i64 as i32)),
            ElementKind::F16 => Val::Float(to_f16(sum)),
            _ => Val::Float(f64::from(sum as f32)),
        }
    };
    Ok((0..WARPGROUP)
        .map(|t| {
            (0..n / 2)
                .map(|v| {
                    let (row, col) = position(t, v);
                    dot(row, col)
                })
                .collect()
        })
        .collect())
}

/// The number of elements a `wgmma` thread's A row holds for the operand type `ab`.
fn wgmma_k(ab: ElementKind) -> usize {
    match ab {
        ElementKind::Fp8E4M3FN | ElementKind::Fp8E5M2 | ElementKind::I8 | ElementKind::U8 => K_FP8,
        ElementKind::F32 => K_TF32,
        ElementKind::B1 => K_B1,
        _ => K,
    }
}

impl Machine<'_> {
    /// Thread `t`'s A operand: the fragment in the `a_regs` allocation, or else row `t` of the `Shared` tile `a`.
    #[allow(clippy::type_complexity)]
    fn wgmma_a(
        &mut self,
        a: &Place,
        a_regs: Option<u32>,
        t: usize,
        layout: &OperandLayout,
        k: usize,
    ) -> Result<(Option<Vec<Val>>, Option<Vec<Val>>), KernelTrap> {
        let a_frag = match a_regs {
            Some(f) => Some(self.private_all(f)?),
            None => None,
        };
        let a_row = if a_frag.is_none() && t < M {
            Some(self.wgmma_row(a, t, layout, (k, ReadMark::Wgmma))?)
        } else {
            None
        };
        Ok((a_row, a_frag))
    }

    /// The rows of B that thread `t` of a warpgroup hands over, below `n`.
    fn wgmma_b_rows(
        &mut self,
        b: &Place,
        (t, n): (usize, usize),
        layout: &OperandLayout,
        k: usize,
    ) -> Result<Vec<(usize, Vec<Val>)>, KernelTrap> {
        let mut rows = Vec::new();
        for row in [t, t + WARPGROUP] {
            if row < n {
                rows.push((row, self.wgmma_row(b, row, layout, (k, ReadMark::Wgmma))?));
            }
        }
        Ok(rows)
    }

    /// This thread's hand-over for the `Stmt::Wgmma` `st`.
    pub(super) fn wgmma_contribution(
        &mut self,
        st: &Stmt,
    ) -> Result<WgmmaContribution, KernelTrap> {
        let Stmt::Wgmma {
            n,
            ab,
            acc,
            a,
            b,
            d,
            scale_d,
            a_layout,
            b_layout,
            a_regs,
            satfinite,
            ..
        } = st
        else {
            unreachable!("wgmma_contribution is called for a Wgmma");
        };
        let t = self.exec_val(ExecId::ThreadIdx(0))? as usize % WARPGROUP;
        let n = *n as usize;
        let k = wgmma_k(*ab);
        self.require_wgmma_fence(*d, *a_regs, (n as u32, k))?;
        let (a_row, a_frag) = self.wgmma_a(a, *a_regs, t, a_layout, k)?;
        let b_rows = self.wgmma_b_rows(b, (t, n), b_layout, k)?;
        let scale_d = self.wgmma_int(scale_d)? != 0;
        let c = if scale_d {
            self.private_all(*d)?
        } else {
            Vec::new()
        };
        Ok(WgmmaContribution {
            n,
            acc: *acc,
            k,
            satfinite: *satfinite,
            a_row,
            a_frag,
            b_rows,
            scale_d,
            c,
            d: *d,
        })
    }

    pub(super) fn wgmma_int(&mut self, e: &ScalarExpr) -> Result<i128, KernelTrap> {
        let Ty::Scalar(t) = types::infer_ty_in(e, self.k.compute, &self.local_tys)
            .map_err(|_| KernelTrap::Unsupported("a wgmma operand type"))?
        else {
            return Err(KernelTrap::Unsupported("a packed wgmma operand"));
        };
        self.eval_int(e, t)
    }

    /// Row `row` (`k` elements) of the tile whose first element is `place`, as logged `Shared` loads, read through
    /// `layout` (element `k` of the row is at `layout.element_offset(row, k)` from the tile's first element).
    pub(super) fn wgmma_row(
        &mut self,
        place: &Place,
        row: usize,
        layout: &OperandLayout,
        (k, mark): (usize, ReadMark),
    ) -> Result<Vec<Val>, KernelTrap> {
        let Place::Alloc { alloc, index } = place else {
            return Err(KernelTrap::Unsupported(
                "a wgmma tile that is not an allocation place",
            ));
        };
        let first = self.wgmma_int(index)?;
        (0..k)
            .map(|j| {
                // a row-major tile's row is `k` elements long (16 for the 16-bit kinds, 32 for 8-bit, 8 for tf32)
                let off = (if *layout == OperandLayout::RowMajor {
                    Some(row * k + j)
                } else {
                    layout.element_offset_sized(row, j, 32 / k)
                })
                .ok_or(KernelTrap::Unsupported(
                    "a wgmma operand layout the oracle does not read (a swizzle, or no leading offset)",
                ))?;
                let at_i = first + off as i128;
                let at = ScalarExpr::ConstInt(at_i, ElementKind::I64);
                let v = self.alloc_load(*alloc, &at)?;
                // the async proxy reads this tile: a generic write to it needs this writer's `ProxyFence` first
                self.require_proxy_fenced(*alloc, at_i as usize)?;
                // and keeps reading it until the `WgmmaWait` that covers this operation's group; a `Tcgen05Mma` reads through the same
                // function but completes on an mbarrier, which retires nothing here, so it must not mark (a mark nothing retires would
                // trap every later store to the tile)
                match mark {
                    ReadMark::Wgmma => self.mark_async_read(*alloc, at_i as usize),
                    ReadMark::Tcgen05 => self.mark_tcgen05_read(*alloc, at_i as usize),
                }
                Ok(v)
            })
            .collect()
    }
}
