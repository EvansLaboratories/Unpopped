// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pointer locals, `SetPtr` and `Place::Ptr` in the serial C (ROADMAP U9c slice 4, `docs/design-u9c-place-ptr.md`): a
//! pointer is the machine address, a native `T*`. No base id exists at run time. Into a buffer, element 0 is the view
//! origin and strides are ignored, as in the interpreter. The C ABI carries no storage length, so a dereference is not
//! bounds-checked: finding an out-of-range one is the interpreter's job.

use unpopped::backend::LowerError;
use unpopped::exec::MemorySpace;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{LocalDecl, PtrBase, PtrExpr};

use crate::base::{Emitter, ctype, refuse};

/// The second dimension of local `d`'s C declaration: its packed lanes, or a pointer array's length.
pub(crate) fn inner_len(d: &LocalDecl) -> Option<u32> {
    d.array.or((d.lanes > 1).then_some(u32::from(d.lanes)))
}

/// The C type of local `i`: its element type, or a pointer to it.
pub(crate) fn decl_ctype(d: &LocalDecl, i: usize) -> Result<String, LowerError> {
    let t = ctype(d.elem, &format!("local {i}"))?;
    Ok(match d.pointer {
        Some(_) => format!("{t} *"),
        None => t.to_string(),
    })
}

impl Emitter<'_> {
    /// A serial function declares its pointer locals up front: the first `SetPtr` of a scope may sit inside a block
    /// that a later use is outside of in C's scoping. (A launched one already declares every local as an array.)
    pub(crate) fn declare_pointers(&mut self) -> Result<(), LowerError> {
        for (i, d) in self.k.locals.iter().enumerate() {
            if d.pointer.is_some() {
                let t = decl_ctype(d, i)?;
                match d.array {
                    Some(n) => self.line(&format!("{t} l{i}[{n}] = {{0}};")),
                    None => self.line(&format!("{t} l{i} = 0;")),
                }
            }
        }
        Ok(())
    }

    pub(crate) fn set_ptr(&mut self, local: u32, value: &PtrExpr) -> Result<(), LowerError> {
        let d = &self.k.locals[local as usize];
        let t = decl_ctype(d, local as usize)?;
        let v = match value {
            PtrExpr::Base { base, index } => {
                let (start, at) = (self.base_start(*base)?, self.expr(index)?);
                displaced(&t, &start, &at)
            }
            PtrExpr::Offset { from, by } => {
                let by = self.expr(by)?;
                displaced(&t, &self.local_ref(*from), &by)
            }
            PtrExpr::Select { cond, then, els } => {
                let c = self.expr(cond)?;
                let (a, b) = (self.local_ref(*then), self.local_ref(*els));
                format!("({c}) != 0 ? {a} : {b}")
            }
            PtrExpr::Element { array, index } => format!("({t}){}", self.element(*array, index)?),
            PtrExpr::FromInt { value } => {
                format!("({t})(unsigned long long)({})", self.expr(value)?)
            }
            _ => {
                return Err(refuse(
                    "a pointer expression this emitter has not been taught",
                ));
            }
        };
        let r = self.local_ref(local);
        self.line(&format!("{r} = {v};"));
        Ok(())
    }

    /// Element `index` of the pointer array `array`, as an lvalue.
    fn element(&mut self, array: u32, index: &ScalarExpr) -> Result<String, LowerError> {
        let at = self.expr(index)?;
        Ok(format!("{}[(long long)({at})]", self.local_ref(array)))
    }

    pub(crate) fn store_ptr(
        &mut self,
        array: u32,
        index: &ScalarExpr,
        from: u32,
    ) -> Result<(), LowerError> {
        let lhs = self.element(array, index)?;
        let v = self.local_ref(from);
        self.line(&format!("{lhs} = {v};"));
        Ok(())
    }

    pub(crate) fn ptr_to_int(&mut self, local: u32, from: u32) -> Result<(), LowerError> {
        let t = decl_ctype(&self.k.locals[local as usize], local as usize)?;
        let (r, p) = (self.local_ref(local), self.local_ref(from));
        self.line(&format!("{r} = ({t})(unsigned long long){p};"));
        Ok(())
    }

    /// The address of element 0 of `base`: a buffer's view origin, or an array (a `Private` one: this thread's slice).
    fn base_start(&self, base: PtrBase) -> Result<String, LowerError> {
        match base {
            PtrBase::Buffer(b) => Ok(format!("(b{b} + b{b}_base)")),
            PtrBase::Alloc(a) => {
                let decl = &self.k.allocs[a as usize];
                if self.launch.is_none() {
                    return Err(refuse(
                        "a pointer into an allocation without a launch shape",
                    ));
                }
                if decl.space != MemorySpace::Private {
                    return Ok(format!("sh{a}"));
                }
                let extent = crate::dynamic::extent_expr(self.k, decl)?;
                Ok(format!("(sh{a} + (long long)t * {extent})"))
            }
            _ => Err(refuse("a pointer base this emitter has not been taught")),
        }
    }

    /// The lvalue `offset` elements past the pointer in `local`.
    pub(crate) fn ptr_address(
        &mut self,
        local: u32,
        offset: &ScalarExpr,
    ) -> Result<String, LowerError> {
        let at = self.expr(offset)?;
        Ok(format!("{}[(long long)({at})]", self.local_ref(local)))
    }
}

/// `p` plus `by` elements, as integer arithmetic: an offset that leaves the base's bounds in between is legal in the
/// IR and undefined as C pointer arithmetic. (`const` is cast away: the checker refuses a store through a pointer
/// that may name a read-only base.)
fn displaced(t: &str, p: &str, by: &str) -> String {
    format!(
        "({t})((unsigned long long){p} + (unsigned long long)(long long)({by}) * sizeof(*({t})0))"
    )
}
