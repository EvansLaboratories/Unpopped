// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tangents of what a kernel reads and writes: its buffers and its allocations.

use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::kernel::{KernelFn, Place};
use unpopped_vocab::ElementKind;

use crate::floats::has_tangent;
use crate::{AutodiffError, Tangents, is_integer, variant_name};

/// Add to `out` a tangent allocation for each floating-point allocation of `k` that a program can write. A `Constant`
/// one needs none: nothing writes it, so its tangent is zero. Returns each allocation's element type and tangent.
pub(crate) fn declare_allocs(
    k: &KernelFn,
    out: &mut KernelFn,
) -> Result<Vec<(ElementKind, Option<u32>)>, AutodiffError> {
    let mut allocs = Vec::new();
    for (i, a) in k.allocs.iter().enumerate() {
        let float = !is_integer(a.elem);
        if float && !has_tangent(a.elem) {
            return Err(AutodiffError::MixedFloat(format!("allocation {i}")));
        }
        let written = matches!(
            a.space,
            MemorySpace::Private | MemorySpace::Shared | MemorySpace::Global
        );
        let tangent = (float && written).then(|| {
            let mut d = a.clone();
            d.name = format!("d_{}", a.name);
            // A table's values are constants: the tangent starts at zero (the bit pattern of +0.0).
            d.init = a.init.as_ref().map(|v| vec![0; v.len()]);
            out.allocs.push(d);
            (out.allocs.len() - 1) as u32
        });
        allocs.push((a.elem, tangent));
    }
    Ok(allocs)
}

/// Add to `out` an adjoint allocation for each floating-point `Private`, `Shared` or `Global` allocation of `k`. A
/// `Constant` one needs none, and neither does an integer one.
///
/// A `Private` adjoint starts as zeros. `Shared` and `Global` allocations can have no initial values, so the forward
/// sweep zeroes an element of their adjoints wherever it stores to the original ([`zeroed_by_stores`]).
pub(crate) fn declare_adjoints(
    k: &KernelFn,
    out: &mut KernelFn,
) -> Result<Vec<Option<u32>>, AutodiffError> {
    let mut adjoints = Vec::new();
    for (i, a) in k.allocs.iter().enumerate() {
        adjoints.push(match a.space {
            _ if is_integer(a.elem) => None,
            _ if !has_tangent(a.elem) => {
                return Err(AutodiffError::MixedFloat(format!("allocation {i}")));
            }
            MemorySpace::Constant => None,
            MemorySpace::Private => {
                out.allocs.push(zeroed(a)?);
                Some((out.allocs.len() - 1) as u32)
            }
            MemorySpace::Shared | MemorySpace::Global => {
                let mut d = a.clone();
                d.name = format!("d_{}", a.name);
                out.allocs.push(d);
                Some((out.allocs.len() - 1) as u32)
            }
            space => {
                let what = format!("reverse mode of a float {space:?} allocation");
                return Err(AutodiffError::Unsupported(what));
            }
        });
    }
    Ok(adjoints)
}

/// For each allocation of `k` whose adjoint the forward sweep must zero: that adjoint and its element type.
pub(crate) fn zeroed_by_stores(
    k: &KernelFn,
    adjoints: &[Option<u32>],
) -> Vec<Option<(u32, ElementKind)>> {
    let pairs = k.allocs.iter().zip(adjoints);
    pairs
        .map(|(a, adjoint)| {
            let needed = matches!(a.space, MemorySpace::Shared | MemorySpace::Global);
            adjoint.filter(|_| needed).map(|d| (d, a.elem))
        })
        .collect()
}

/// A copy of `a` that starts as zeros (the bit pattern of +0.0). Only an allocation of a fixed size and no layout can
/// say so.
fn zeroed(a: &AllocDecl) -> Result<AllocDecl, AutodiffError> {
    let plain = a.layout.is_none() && a.dyn_layout.is_none();
    let Extent::Static(n) = a.extent else {
        let what = "reverse mode of a float allocation sized by a parameter";
        return Err(AutodiffError::Unsupported(what.into()));
    };
    if !plain {
        let what = "reverse mode of a float allocation with a layout";
        return Err(AutodiffError::Unsupported(what.into()));
    }
    let mut d = a.clone();
    d.name = format!("d_{}", a.name);
    d.init = Some(vec![0; n as usize]);
    Ok(d)
}

impl Tangents {
    /// The tangent of a place a float is loaded from: `None` where the buffer or allocation is not differentiated.
    pub(crate) fn tangent_place(&self, place: &Place) -> Result<Option<Place>, AutodiffError> {
        Ok(match place {
            Place::Logical { buffer, coords } => {
                let tangent = self.buffers.get(*buffer as usize).copied().flatten();
                tangent.map(|buffer| Place::Logical {
                    buffer,
                    coords: coords.clone(),
                })
            }
            Place::Alloc { alloc, index } => {
                let tangent = self.allocs.get(*alloc as usize).and_then(|a| a.1);
                tangent.map(|alloc| Place::Alloc {
                    alloc,
                    index: index.clone(),
                })
            }
            other => {
                let what = format!("a {} place holding a float", variant_name(other));
                return Err(AutodiffError::Unsupported(what));
            }
        })
    }

    /// The tangent of a place a statement writes: `None` where nothing needs writing (an integer buffer or allocation,
    /// or a write-only buffer that is not differentiated).
    pub(crate) fn stored(&self, place: &Place) -> Result<Option<Place>, AutodiffError> {
        let elem = match place {
            Place::Logical { buffer, .. } => self.elems.get(*buffer as usize).copied().flatten(),
            Place::Alloc { alloc, .. } => self.allocs.get(*alloc as usize).map(|a| a.0),
            _ => None,
        };
        if elem.is_some_and(is_integer) {
            return Ok(None);
        }
        self.tangent_place(place)
    }
}
