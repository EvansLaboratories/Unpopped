// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Masked and strided lane accesses** (union row Mojo 55): [`Stmt::LoadLanes`] and [`Stmt::StoreLanes`] are rewritten
//! into one scalar (masked) load or store per lane, in lane order, so the checker, the interpreter and a lane-by-lane
//! emitter see only scalar accesses. A malformed one is left in place for the checker to refuse.

use crate::ir::ScalarExpr;
use crate::kernel::{LocalDecl, Place, Stmt};

/// The place `lane * stride` past `place` along its last index; `None` for a place with no such index.
fn past(place: &Place, stride: &ScalarExpr, lane: u8) -> Option<Place> {
    let mut out = place.clone();
    let index = match &mut out {
        Place::Logical { coords, .. } => coords.last_mut()?,
        Place::Alloc { index, .. }
        | Place::View { index, .. }
        | Place::Tile { index, .. } => index,
        _ => return None,
    };
    // repeated addition, so that every term has the index's own type
    for _ in 0..lane {
        *index = ScalarExpr::Add(Box::new(index.clone()), Box::new(stride.clone()));
    }
    Some(out)
}

/// Lane `lane` of the packed local `local`.
fn lane_of(local: u32, lane: u8) -> ScalarExpr {
    ScalarExpr::Extract(Box::new(ScalarExpr::Local(local)), lane)
}

/// The declaration of local `id`, when it is packed.
fn packed(decls: &[LocalDecl], id: u32) -> Option<LocalDecl> {
    decls.get(id as usize).copied().filter(|d| d.lanes > 1)
}

/// The per-lane loads of a `LoadLanes`, each into a new scalar local, then the packed local declared from them.
fn loads(
    decls: &mut Vec<LocalDecl>,
    local: u32,
    place: &Place,
    stride: &ScalarExpr,
    masked: Option<(u32, u32)>,
) -> Option<Vec<Stmt>> {
    let to = packed(decls, local)?;
    if let Some((mask, fill)) = masked {
        let fill = packed(decls, fill)?;
        if packed(decls, mask)?.lanes != to.lanes || (fill.lanes, fill.elem) != (to.lanes, to.elem)
        {
            return None;
        }
    }
    let mut out = Vec::with_capacity(usize::from(to.lanes) + 1);
    let mut read = Vec::with_capacity(usize::from(to.lanes));
    for lane in 0..to.lanes {
        let temp = decls.len() as u32;
        decls.push(LocalDecl::scalar(to.elem));
        let place = past(place, stride, lane)?;
        out.push(match masked {
            Some((mask, fill)) => Stmt::MaskedLoad {
                local: temp,
                place,
                mask: lane_of(mask, lane),
                fill: lane_of(fill, lane),
            },
            None => Stmt::Load { local: temp, place },
        });
        read.push(ScalarExpr::Local(temp));
    }
    out.push(Stmt::Let {
        local,
        init: ScalarExpr::Pack(read),
    });
    Some(out)
}

/// The per-lane stores of a `StoreLanes`.
fn stores(
    decls: &[LocalDecl],
    place: &Place,
    value: u32,
    stride: &ScalarExpr,
    mask: Option<u32>,
) -> Option<Vec<Stmt>> {
    let from = packed(decls, value)?;
    if mask.is_some_and(|m| packed(decls, m).is_none_or(|d| d.lanes != from.lanes)) {
        return None;
    }
    (0..from.lanes)
        .map(|lane| {
            let place = past(place, stride, lane)?;
            let value = lane_of(value, lane);
            Some(match mask {
                Some(mask) => Stmt::MaskedStore {
                    place,
                    value,
                    mask: lane_of(mask, lane),
                },
                None => Stmt::Store { place, value },
            })
        })
        .collect()
}

/// What replaces a lane access; `None` for any other statement, and for a malformed one. `decls` gains the temporaries.
pub(crate) fn expand(st: &Stmt, decls: &mut Vec<LocalDecl>) -> Option<Vec<Stmt>> {
    match st {
        Stmt::LoadLanes {
            local,
            place,
            stride,
            mask,
            fill,
        } => {
            let masked = match (mask, fill) {
                (Some(mask), Some(fill)) => Some((*mask, *fill)),
                (None, None) => None,
                _ => return None,
            };
            loads(decls, *local, place, stride, masked)
        }
        Stmt::StoreLanes {
            place,
            value,
            stride,
            mask,
        } => stores(decls, place, *value, stride, *mask),
        _ => None,
    }
}
