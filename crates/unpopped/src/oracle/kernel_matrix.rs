// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What a `Stmt::MatrixLoad` computes** (ROADMAP U8b, `docs/options-u8-copy-atoms.md` S2). Each lane that supplies a row
//! (lane `8 * t + r` supplies row `r` of tile `t`) reads its 8 contiguous `Shared` elements at the statement, as ordinary
//! logged loads (so a race with another lane's store is the usual `DataRace`), and hands them over. When all 32 lanes have
//! arrived, [`distribute`] gives lane `l` its elements as [`Shape::at`] places them. For 16-bit elements (8 x 8 tiles),
//! tile `t`, without `trans`, row `l / 4`, columns `2 * (l % 4)` and `+ 1`; with `trans`, rows `2 * (l % 4)` and `+ 1`,
//! column `l / 4`. The 8-bit forms (`trans` only) are in [`Shape`].

use super::Val;
use super::kernel_eval::{KernelTrap, Machine};
use super::value::raw_to_i128;
use crate::exec::ExecId;
use crate::ir::ScalarExpr;
use crate::kernel::{Place, Stmt};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

/// Lanes in the warp a matrix load is a rendezvous of.
pub(super) const WARP: usize = 32;

/// The geometry of one tile, fixed by the element width and the direction. A "line" is what one supplying lane names: a run
/// of `line` contiguous `Shared` elements. Lane `lines * t + i` supplies line `i` of tile `t`.
///
/// * 16 bits (`m8n8`): 8 lines of 8; each lane holds 2 elements per tile.
/// * 8 bits, load (`m16n16.trans`): 16 lines of 16; each lane holds 8 (two registers of four).
/// * 8 bits, store (`m16n8.trans`): 8 lines of 16; each lane holds 4 (one register).
///
/// With `trans` a line is a column of the matrix. The 8-bit load and store are therefore not inverses of each other.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
    pub(super) lines: usize,
    pub(super) line: usize,
    pub(super) per_lane: usize,
    /// `.s8.s4`: the line holds signed 4-bit elements and the fragment receives them as 8-bit ones.
    pub(super) widen: bool,
}

impl Shape {
    fn of(elem: ElementKind, store: bool) -> Shape {
        let (lines, line, per_lane) = match (types::elem_bits(elem), store) {
            (8, false) => (16, 16, 8),
            (8, true) => (8, 16, 4),
            (4, false) => (8, 16, 4),
            _ => (8, 8, 2),
        };
        Shape {
            lines,
            line,
            per_lane,
            widen: types::elem_bits(elem) == 4,
        }
    }

    /// Where lane `l`'s element `e` of a tile lives: `(line, position in the line)`.
    fn at(self, trans: bool, l: usize, e: usize) -> (usize, usize) {
        match self.per_lane {
            // `.s8.s4`: row `l / 4`, four consecutive columns (PTX ISA 9.5 Figure 109)
            _ if self.widen => (l / 4, 4 * (l % 4) + e),
            // load: register `e / 4` is 8 positions further along, its four bytes are four consecutive lines
            8 => (4 * (l % 4) + e % 4, 8 * (e / 4) + l / 4),
            // store: bytes 0, 1 are two consecutive lines; bytes 2, 3 the same lines 8 positions further along
            4 => (2 * (l % 4) + e % 2, 8 * (e / 2) + l / 4),
            _ if trans => (2 * (l % 4) + e, l / 4),
            _ => (l / 4, 2 * (l % 4) + e),
        }
    }
}

/// One lane's hand-over: its line (when it supplies one) and where its fragment goes.
#[derive(Clone, Debug)]
pub(super) struct MatrixContribution {
    pub(super) count: u32,
    pub(super) trans: bool,
    pub(super) shape: Shape,
    /// The elements of this lane's line, `None` for a lane that supplies none.
    pub(super) row: Option<Vec<Val>>,
    pub(super) dst: u32,
}

/// Every lane's fragment (`shape.per_lane * count` elements), in lane order.
pub(super) fn distribute(lanes: &[MatrixContribution]) -> Result<Vec<Vec<Val>>, KernelTrap> {
    if lanes.len() != WARP {
        return Err(KernelTrap::Unsupported(
            "a matrix load over a subgroup that is not 32 lanes",
        ));
    }
    let count = lanes[0].count as usize;
    let (trans, shape) = (lanes[0].trans, lanes[0].shape);
    let element = |t: usize, line: usize, pos: usize| -> Result<Val, KernelTrap> {
        lanes[shape.lines * t + line]
            .row
            .as_ref()
            .map(|r| r[pos])
            .ok_or(KernelTrap::Unsupported("a matrix row no lane supplied"))
    };
    (0..WARP)
        .map(|l| {
            let mut frag = Vec::with_capacity(shape.per_lane * count);
            for t in 0..count {
                for e in 0..shape.per_lane {
                    let (line, pos) = shape.at(trans, l, e);
                    frag.push(element(t, line, pos)?);
                }
            }
            Ok(frag)
        })
        .collect()
}

/// A signed 4-bit element as the signed 8-bit one of the same value.
fn widen_s4(v: Val) -> Result<Val, KernelTrap> {
    match v {
        Val::Raw(bits, from) => Ok(Val::Raw(
            u128::from(raw_to_i128(bits, from) as u8),
            ElementKind::I8,
        )),
        Val::Int(i) => Ok(Val::Int(i)),
        _ => Err(KernelTrap::Unsupported(
            "a 4-bit matrix element that is not an integer",
        )),
    }
}

impl Machine<'_> {
    /// This lane's hand-over for the `Stmt::MatrixLoad` `st`: a lane below `8 * count` reads its row now.
    pub(super) fn matrix_contribution(
        &mut self,
        st: &Stmt,
    ) -> Result<MatrixContribution, KernelTrap> {
        let Stmt::MatrixLoad {
            count,
            trans,
            src,
            dst,
        } = st
        else {
            unreachable!("matrix_contribution is called for a MatrixLoad");
        };
        // the place decides the shape: an `I4` source is `.s8.s4`, whose `I8` fragment has the 8-bit width
        let Place::Alloc { alloc: from, .. } = src else {
            return Err(KernelTrap::Unsupported(
                "a matrix load source that is not an allocation place",
            ));
        };
        let shape = Shape::of(self.k.allocs[*from as usize].elem, false);
        let lane = self.exec_val(ExecId::LaneId)?;
        let row = if lane < shape.lines as i128 * i128::from(*count) {
            let Place::Alloc { alloc, index } = src else {
                return Err(KernelTrap::Unsupported(
                    "a matrix load source that is not an allocation place",
                ));
            };
            let Ty::Scalar(t) = types::infer_ty_in(index, self.k.compute, &self.local_tys)
                .map_err(|_| KernelTrap::Unsupported("matrix load index type"))?
            else {
                return Err(KernelTrap::Unsupported("a packed matrix load index"));
            };
            let first = self.eval_int(index, t)?;
            let mut vals = Vec::with_capacity(shape.line);
            for j in 0..shape.line as i128 {
                let at = ScalarExpr::ConstInt((first + j) as i64, t);
                let v = self.alloc_load(*alloc, &at)?;
                vals.push(if shape.widen { widen_s4(v)? } else { v });
            }
            Some(vals)
        } else {
            None
        };
        Ok(MatrixContribution {
            count: *count,
            trans: *trans,
            shape,
            row,
            dst: *dst,
        })
    }
}

/// One lane's hand-over to a `Stmt::MatrixStore`: its fragment and, when it supplies a row, where that row goes.
#[derive(Clone, Debug)]
pub(super) struct StoreContribution {
    pub(super) count: u32,
    pub(super) trans: bool,
    pub(super) shape: Shape,
    /// The lane's `shape.per_lane * count` fragment elements.
    pub(super) frag: Vec<Val>,
    /// The `Shared` allocation and first element index of this lane's line, `None` for a lane that supplies none.
    pub(super) row: Option<(u32, i128, ElementKind)>,
}

/// A `Shared` write a lane owes once the warp's store has been assembled: performed (and logged) by that lane.
#[derive(Clone, Debug)]
pub(super) struct PendingStore {
    pub(super) alloc: u32,
    pub(super) index: ScalarExpr,
    pub(super) value: Val,
}

/// The elements of every line a lane supplies (`None` for the others), in lane order: the inverse of the distribution, so
/// lane `l`'s element `e` of tile `t` lands where [`Shape::at`] says.
pub(super) fn assemble(lanes: &[StoreContribution]) -> Result<Vec<Option<Vec<Val>>>, KernelTrap> {
    if lanes.len() != WARP {
        return Err(KernelTrap::Unsupported(
            "a matrix store over a subgroup that is not 32 lanes",
        ));
    }
    let (count, trans, shape) = (lanes[0].count as usize, lanes[0].trans, lanes[0].shape);
    let mut lines = vec![vec![None; shape.line]; shape.lines * count];
    for (l, c) in lanes.iter().enumerate() {
        for t in 0..count {
            for e in 0..shape.per_lane {
                let (line, pos) = shape.at(trans, l, e);
                lines[shape.lines * t + line][pos] = Some(c.frag[shape.per_lane * t + e]);
            }
        }
    }
    let mut lines = lines.into_iter();
    (0..WARP)
        .map(|_| match lines.next() {
            None => Ok(None),
            Some(line) => line
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .map(Some)
                .ok_or(KernelTrap::Unsupported("a matrix cell no lane supplied")),
        })
        .collect()
}

impl Machine<'_> {
    /// This lane's hand-over for the `Stmt::MatrixStore` `st`: its fragment, and the row address when it supplies one.
    pub(super) fn matrix_store_contribution(
        &mut self,
        st: &Stmt,
    ) -> Result<StoreContribution, KernelTrap> {
        let Stmt::MatrixStore {
            count,
            trans,
            dst,
            src,
        } = st
        else {
            unreachable!("matrix_store_contribution is called for a MatrixStore");
        };
        let shape = Shape::of(self.k.allocs[*src as usize].elem, true);
        let n = shape.per_lane * *count as usize;
        let mut frag = Vec::with_capacity(n);
        for i in 0..n as i64 {
            frag.push(self.alloc_load(*src, &ScalarExpr::ConstInt(i, ElementKind::U32))?);
        }
        let lane = self.exec_val(ExecId::LaneId)?;
        let row = if lane < shape.lines as i128 * i128::from(*count) {
            let Place::Alloc { alloc, index } = dst else {
                return Err(KernelTrap::Unsupported(
                    "a matrix store destination that is not an allocation place",
                ));
            };
            let Ty::Scalar(t) = types::infer_ty_in(index, self.k.compute, &self.local_tys)
                .map_err(|_| KernelTrap::Unsupported("matrix store index type"))?
            else {
                return Err(KernelTrap::Unsupported("a packed matrix store index"));
            };
            Some((*alloc, self.eval_int(index, t)?, t))
        } else {
            None
        };
        Ok(StoreContribution {
            count: *count,
            trans: *trans,
            shape,
            frag,
            row,
        })
    }

    /// Perform the writes a matrix store left for this lane (logged as this lane's `Shared` writes).
    pub(super) fn perform_pending(&mut self, pending: Vec<PendingStore>) -> Result<(), KernelTrap> {
        for p in pending {
            self.alloc_store(p.alloc, &p.index, p.value)?;
        }
        Ok(())
    }
}
