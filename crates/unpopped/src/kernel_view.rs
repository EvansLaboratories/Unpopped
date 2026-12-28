// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A tile value as a non-owning view** (`docs/design-tile-values-views.md`; union rows CuTe 17 and 22 to 25,
//! ThunderKittens 6): [`ViewDecl`] names a sub-tile of an allocation by a static layout and a run-time origin, and
//! [`Place::View`] is an element of it. [`KernelFn::resolve_aggregates`](crate::kernel::KernelFn::resolve_aggregates)
//! rewrites a view element into the [`Place::Alloc`] element it names before a kernel is checked, run or lowered.
//!
//! A `slice`, a `local_tile` or a partition of the layout algebra
//! ([`unpopped_vocab::layout_algebra`]) gives the layout and a static offset; the algebra refuses there a tiling that does
//! not divide the shape. A coordinate known only at run time goes into the origin.

use serde::{Deserialize, Serialize};
use unpopped_vocab::ElementKind::{self, I32};
use unpopped_vocab::layout_algebra::{IntTuple, Layout, LayoutError, SliceCrd};

use crate::exec::AllocDecl;
use crate::ir::ScalarExpr;
use crate::kernel::{Block, Place, Stmt};
use crate::types::elem_bits;

/// A sub-tile of an allocation: element `i` of the view is element `origin + layout(i)` of allocation `alloc`, counted as
/// that allocation's own logical index is. `origin` and every index into the view are `I32`. An index past the layout's
/// size is not a trap of its own: it is trapped where the element it names is outside the allocation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ViewDecl {
    /// Name, for diagnostics.
    pub name: String,
    /// The allocation viewed: an index into [`KernelFn::allocs`](crate::kernel::KernelFn::allocs).
    pub alloc: u32,
    /// The view's index to the offset from `origin`.
    #[serde(with = "layout_text")]
    pub layout: Layout,
    /// The allocation element the view starts at, counted in the view's element type.
    pub origin: ScalarExpr,
    /// The element type the view reads and writes its allocation as, when it is not the allocation's ([`ViewDecl::recast`]).
    #[serde(default, skip_serializing_if = "Option::is_none", with = "elem_text")]
    pub elem: Option<ElementKind>,
}

impl ViewDecl {
    /// A view of allocation `alloc` through `layout`, starting at `origin`.
    #[must_use]
    pub fn new(name: impl Into<String>, alloc: u32, layout: Layout, origin: ScalarExpr) -> Self {
        Self {
            name: name.into(),
            alloc,
            layout,
            origin,
            elem: None,
        }
    }

    /// This view under other strides over the same allocation and element type.
    fn with_layout(&self, name: impl Into<String>, layout: Layout, origin: ScalarExpr) -> Self {
        let mut out = Self::new(name, self.alloc, layout, origin);
        out.elem = self.elem;
        out
    }

    /// The same bytes read as `to` (CuTe's `recast`): [`Layout::recast_layout`] of the layout, and the origin counted in
    /// the new elements. `alloc` is the declaration of the allocation viewed. Refused (`NotDivisible`) for a type narrower
    /// than a byte, where the layout cannot be recast, and where a wider element would not start on the origin: an origin
    /// known only at run time cannot be widened.
    pub fn recast(
        &self,
        name: impl Into<String>,
        alloc: &AllocDecl,
        to: ElementKind,
    ) -> Result<Self, LayoutError> {
        let from = self.elem.unwrap_or(alloc.elem);
        let (old, new) = (elem_bits(from), elem_bits(to));
        if old < 8 || new < 8 {
            return Err(LayoutError::NotDivisible);
        }
        let (old, new) = (old as i64, new as i64);
        let layout = self.layout.recast_layout(old, new)?;
        let int = |v: i64| ScalarExpr::ConstInt(v.into(), I32);
        let origin = match &self.origin {
            ScalarExpr::ConstInt(v, _) => {
                let bytes = i64::try_from(*v)
                    .ok()
                    .and_then(|v| v.checked_mul(old / 8))
                    .filter(|b| b % (new / 8) == 0)
                    .ok_or(LayoutError::NotDivisible)?;
                int(bytes / (new / 8))
            }
            origin if new <= old => {
                ScalarExpr::Mul(Box::new(origin.clone()), Box::new(int(old / new)))
            }
            _ => return Err(LayoutError::NotDivisible),
        };
        let mut out = Self::new(name, self.alloc, layout, origin);
        out.elem = Some(to);
        Ok(out)
    }

    /// The place element `index` of the view is; `None` when [`ViewDecl::element`] is.
    pub(crate) fn place(&self, index: &ScalarExpr) -> Option<Place> {
        let element = self.element(index)?;
        let Some(elem) = self.elem else {
            return Some(Place::Alloc {
                alloc: self.alloc,
                index: element,
            });
        };
        let size = ScalarExpr::ConstInt((elem_bits(elem) / 8) as i128, I32);
        Some(Place::AllocRaw {
            alloc: self.alloc,
            byte_offset: ScalarExpr::Mul(Box::new(element), Box::new(size)),
            elem,
        })
    }

    /// The view's index of the element at `coords`, one `I32` per leaf mode of the layout, in the layout's order; `None`
    /// when the count differs or an extent is outside `I32`.
    #[must_use]
    pub fn index_of(&self, coords: &[ScalarExpr]) -> Option<ScalarExpr> {
        let shape = self.layout.shape().leaves();
        if coords.len() != shape.len() {
            return None;
        }
        let mut below = 1_i64;
        let mut out: Option<ScalarExpr> = None;
        for (coord, extent) in coords.iter().zip(shape) {
            let term = if below == 1 {
                coord.clone()
            } else {
                let step = ScalarExpr::ConstInt(i32::try_from(below).ok()?.into(), I32);
                ScalarExpr::Mul(Box::new(coord.clone()), Box::new(step))
            };
            out = Some(match out {
                Some(sum) => ScalarExpr::Add(Box::new(sum), Box::new(term)),
                None => term,
            });
            below = below.checked_mul(extent)?;
        }
        out
    }

    /// A slice of this view: [`Layout::slice`] of its layout, with the fixed coordinates added to the origin.
    pub fn slice(&self, name: impl Into<String>, pattern: &SliceCrd) -> Result<Self, LayoutError> {
        let (layout, offset) = self.layout.slice(pattern)?;
        let offset = i32::try_from(offset).map_err(|_| LayoutError::Overflow)?;
        let offset = ScalarExpr::ConstInt(offset.into(), I32);
        let origin = match &self.origin {
            ScalarExpr::ConstInt(0, _) => offset,
            origin => ScalarExpr::Add(Box::new(origin.clone()), Box::new(offset)),
        };
        Ok(self.with_layout(name, layout, origin))
    }

    /// This view under another shape ([`Layout::reshape`]): the same elements in the same index order.
    pub fn reshape(&self, name: impl Into<String>, shape: IntTuple) -> Result<Self, LayoutError> {
        let layout = self.layout.reshape(shape)?;
        Ok(self.with_layout(name, layout, self.origin.clone()))
    }

    /// A view of this view: element `i` is element `inner(i)` of this one. `inner` may not reach past this view.
    pub fn view(&self, name: impl Into<String>, inner: &Layout) -> Result<Self, LayoutError> {
        let layout = self.layout.composition_within(inner)?;
        Ok(self.with_layout(name, layout, self.origin.clone()))
    }

    /// The allocation element that element `index` of the view is; `None` when a stride or an extent of the layout is
    /// outside `I32`.
    #[must_use]
    pub fn element(&self, index: &ScalarExpr) -> Option<ScalarExpr> {
        let int = |v: i64| {
            i32::try_from(v)
                .ok()
                .map(|v| ScalarExpr::ConstInt(v.into(), I32))
        };
        let shape = self.layout.shape().leaves();
        let stride = self.layout.stride().leaves();
        let mut out = match &self.origin {
            ScalarExpr::ConstInt(0, _) => None,
            origin => Some(origin.clone()),
        };
        // the view's index is colex over the leaf modes: `crd_i = (index / product of the earlier extents) % extent_i`
        let mut below = 1_i64;
        for (i, (&extent, &step)) in shape.iter().zip(&stride).enumerate() {
            if extent != 1 && step != 0 {
                let mut term = index.clone();
                if below != 1 {
                    term = ScalarExpr::Div(Box::new(term), Box::new(int(below)?));
                }
                // the outermost mode keeps what is left, so an index past the view is not wrapped back into it
                if i + 1 != shape.len() {
                    // the remainder, from the quotient that divides integers
                    let extent = int(extent)?;
                    let quotient =
                        ScalarExpr::Div(Box::new(term.clone()), Box::new(extent.clone()));
                    let whole = ScalarExpr::Mul(Box::new(quotient), Box::new(extent));
                    term = ScalarExpr::Sub(Box::new(term), Box::new(whole));
                }
                if step != 1 {
                    term = ScalarExpr::Mul(Box::new(term), Box::new(int(step)?));
                }
                out = Some(match out {
                    Some(sum) => ScalarExpr::Add(Box::new(sum), Box::new(term)),
                    None => term,
                });
            }
            below = below.checked_mul(extent)?;
        }
        out.or_else(|| int(0))
    }
}

/// The canonical text of a view's element type, present only when it has one.
mod elem_text {
    use serde::{Deserializer, Serializer};
    use unpopped_vocab::ElementKind;

    pub(super) fn serialize<S: Serializer>(
        v: &Option<ElementKind>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match v {
            Some(dt) => crate::text::ek::serialize(dt, s),
            None => s.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<ElementKind>, D::Error> {
        crate::text::ek::deserialize(d).map(Some)
    }
}

/// The canonical text of a [`Layout`] in a document.
pub(crate) mod layout_text {
    use serde::{Deserialize, Deserializer, Serializer};
    use unpopped_vocab::layout_algebra::Layout;

    pub(crate) fn serialize<S: Serializer>(v: &Layout, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(v)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Layout, D::Error> {
        String::deserialize(d)?
            .parse()
            .map_err(|e| serde::de::Error::custom(format!("a view layout: {e:?}")))
    }
}

/// Rewrite every `Load` and `Store` of a view element in `b`, at any depth, into the element of its allocation; whether
/// any was. A view element anywhere else, or of a view that does not exist, is left for `check_kernel` to refuse.
pub(crate) fn resolve(b: &mut Block, views: &[ViewDecl]) -> bool {
    let mut changed = false;
    for st in &mut b.0 {
        match st {
            Stmt::Load { place, .. } | Stmt::Store { place, .. } => {
                let element = match place {
                    Place::View { view, index } => {
                        views.get(*view as usize).and_then(|v| v.place(index))
                    }
                    _ => None,
                };
                if let Some(element) = element {
                    *place = element;
                    changed = true;
                }
            }
            Stmt::If { then, els, .. } => {
                changed |= resolve(then, views);
                changed |= resolve(els, views);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => changed |= resolve(body, views),
            _ => {}
        }
    }
    changed
}
