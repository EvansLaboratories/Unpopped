// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pointer values in the interpreter (ROADMAP U9c slice 2, `docs/design-u9c-place-ptr.md`): a pointer local holds
//! (base, element offset), and a `Place::Ptr` access is turned into the place it names, so bounds, initialization and
//! races are those of an ordinary access to that base. Into a buffer, element 0 is the view origin and strides are
//! ignored, as for `Place::Raw`.

use super::Val;
use super::kernel_eval::{KernelArg, KernelTrap, Machine};
use crate::ir::ScalarExpr;
use crate::kernel::{Place, PtrBase, PtrExpr};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

const I64: ElementKind = ElementKind::I64;

fn overflow() -> KernelTrap {
    KernelTrap::Unsupported("a pointer offset outside 64 bits")
}

impl Machine<'_> {
    /// The integer value of `e` in its own type.
    fn ptr_int(&mut self, e: &ScalarExpr) -> Result<i64, KernelTrap> {
        match self.eval_expr(e)? {
            Val::Raw(bits, t) if types::int_range(t).is_some() => {
                i64::try_from(super::raw_to_i128(bits, t)).map_err(|_| overflow())
            }
            Val::Int(v) => i64::try_from(v).map_err(|_| overflow()),
            _ => Err(KernelTrap::Unsupported(
                "a pointer offset that is not an integer",
            )),
        }
    }

    fn pointer(&self, local: u32) -> Result<(PtrBase, i64), KernelTrap> {
        match self.locals[local as usize] {
            Some(Val::Ptr(base, at)) => Ok((base, at)),
            _ => Err(KernelTrap::Unsupported("a pointer read before it is set")),
        }
    }

    /// Run a `SetPtr`. An offset out of the base's bounds is not an error until it is dereferenced.
    pub(super) fn set_ptr(&mut self, local: u32, value: &PtrExpr) -> Result<(), KernelTrap> {
        let (base, at) = match value {
            PtrExpr::Base { base, index } => (*base, self.ptr_int(index)?),
            PtrExpr::FromArray { array, index } => {
                let i = self.ptr_int(index)?;
                if !self.bufmap.is_empty() {
                    return Err(KernelTrap::Unsupported(
                        "a pointer array read inside a callee",
                    ));
                }
                let Some(KernelArg::PtrArray(v)) = self.args.get(self.dev_base() + *array as usize)
                else {
                    return Err(KernelTrap::ArgMismatch(
                        "a pointer array without its pointers",
                    ));
                };
                let (buffer, at) = usize::try_from(i)
                    .ok()
                    .and_then(|i| v.get(i))
                    .copied()
                    .ok_or(KernelTrap::Unsupported(
                        "a pointer array index out of its length",
                    ))?;
                (PtrBase::Buffer(buffer), at)
            }
            PtrExpr::Offset { from, by } => {
                let (base, at) = self.pointer(*from)?;
                let by = self.ptr_int(by)?;
                (base, at.checked_add(by).ok_or_else(overflow)?)
            }
            PtrExpr::Select { cond, then, els } => {
                let from = if self.truthy(cond)? { then } else { els };
                self.pointer(*from)?
            }
        };
        self.locals[local as usize] = Some(Val::Ptr(base, at));
        Ok(())
    }

    /// The place `offset` elements past the pointer in `local`.
    pub(super) fn ptr_place(
        &mut self,
        local: u32,
        offset: &ScalarExpr,
    ) -> Result<Place, KernelTrap> {
        let (base, at) = self.pointer(local)?;
        let by = self.ptr_int(offset)?;
        let at = at.checked_add(by).ok_or_else(overflow)?;
        Ok(match base {
            PtrBase::Alloc(alloc) => Place::Alloc {
                alloc,
                index: ScalarExpr::ConstInt(i128::from(at), I64),
            },
            PtrBase::Buffer(buffer) => {
                let Ty::Scalar(elem) = self.local_tys[local as usize] else {
                    return Err(KernelTrap::Unsupported("a packed pointer"));
                };
                let size = i64::from(types::raw_access_bytes(elem).ok_or_else(overflow)?);
                Place::Raw {
                    buffer,
                    byte_offset: ScalarExpr::ConstInt(
                        i128::from(at.checked_mul(size).ok_or_else(overflow)?),
                        I64,
                    ),
                    elem,
                }
            }
        })
    }
}
