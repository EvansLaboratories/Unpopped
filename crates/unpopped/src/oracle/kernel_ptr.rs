// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pointer values in the interpreter (ROADMAP U9c slice 2, `docs/design-u9c-place-ptr.md`): a pointer local holds
//! (base, element offset), and a `Place::Ptr` access is turned into the place it names, so bounds, initialization and
//! races are those of an ordinary access to that base. Into a buffer, element 0 is the view origin and strides are
//! ignored, as for `Place::Raw`.

use super::Val;
use super::kernel_eval::{KernelArg, KernelTrap, Machine};
use super::kernel_mem::AccessKind;
use crate::exec::MemorySpace;
use crate::ir::ScalarExpr;
use crate::kernel::{BufferRole, KernelFn, ParamKind, Place, PtrBase, PtrCompareOp, PtrExpr};
use crate::types::{self, Ty};
use unpopped_vocab::ElementKind;

const I64: ElementKind = ElementKind::I64;

/// An address is `region << REGION_SHIFT | (BIAS + byte offset)`: every base of every owner has a region of its own,
/// aligned for any element, so arithmetic on an address stays in it.
const REGION_SHIFT: u32 = 44;
const BIAS: i64 = 1 << 43;
const MAX_REGIONS: u64 = 1 << 19;

/// The pointer arrays of one frame, by local id (empty for every local that is not one). They hold pointers only, apart
/// from the frame's other locals.
pub(super) type PtrArrays = Vec<Vec<Option<(PtrBase, i64)>>>;

/// Fresh pointer arrays for a frame of `k`: no element is stored.
pub(super) fn frame_arrays(k: &KernelFn) -> PtrArrays {
    k.locals
        .iter()
        .map(|d| vec![None; d.array.unwrap_or(0) as usize])
        .collect()
}

fn no_block() -> KernelTrap {
    KernelTrap::Unsupported("a shared pointer array outside run_launch")
}

fn no_memory() -> KernelTrap {
    KernelTrap::Unsupported("an integer that names no memory this thread can reach")
}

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

    pub(super) fn pointer(&self, local: u32) -> Result<(PtrBase, i64), KernelTrap> {
        match self.locals[local as usize] {
            Some(Val::Ptr(base, at)) => Ok((base, at)),
            _ => Err(KernelTrap::Unsupported("a pointer read before it is set")),
        }
    }

    /// A byte-offset view of a base: the offset must be a whole number of pointee elements.
    fn byte_view_ptr(
        &mut self,
        local: u32,
        base: &PtrBase,
        byte_offset: &ScalarExpr,
    ) -> Result<(PtrBase, i64), KernelTrap> {
        Ok({
            let bytes = self.ptr_int(byte_offset)?;
            let size = self.pointee_size(local)?;
            if bytes % size != 0 {
                return Err(KernelTrap::MisalignedAccess {
                    buffer: match base {
                        PtrBase::Buffer(b) | PtrBase::Alloc(b) => *b,
                        PtrBase::Peer { alloc, .. } => *alloc,
                    },
                    byte_offset: i128::from(bytes),
                });
            }
            (*base, bytes / size)
        })
    }

    /// One pointer of an entry pointer-array argument, by index.
    fn array_arg_ptr(
        &mut self,
        array: &u32,
        index: &ScalarExpr,
    ) -> Result<(PtrBase, i64), KernelTrap> {
        Ok({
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
        })
    }

    /// The same allocation on another block of the cluster, by rank.
    fn peer_ptr(&mut self, from: &u32, rank: &ScalarExpr) -> Result<(PtrBase, i64), KernelTrap> {
        Ok({
            let (PtrBase::Alloc(alloc), at) = self.pointer(*from)? else {
                return Err(KernelTrap::Unsupported(
                    "a peer of a pointer that is not into a Shared allocation",
                ));
            };
            let r = self.ptr_int(rank)?;
            let rank = u32::try_from(r).map_err(|_| KernelTrap::ClusterRankOutOfRange {
                rank: i128::from(r),
            })?;
            (PtrBase::Peer { alloc, rank }, at)
        })
    }

    /// One element of a pointer array local to the kernel.
    fn element_ptr(
        &mut self,
        array: &u32,
        index: &ScalarExpr,
    ) -> Result<(PtrBase, i64), KernelTrap> {
        Ok({
            let i = self.element_index(*array, index)?;
            let stored = if self.k.shared_pointer_arrays.contains(array) {
                self.shared_element(*array, i, AccessKind::Read)?
            } else {
                self.ptr_arrays[*array as usize][i]
            };
            stored.ok_or(KernelTrap::Unsupported(
                "a pointer array element read before it is stored",
            ))?
        })
    }

    /// Run a `SetPtr`. An offset out of the base's bounds is not an error until it is dereferenced.
    pub(super) fn set_ptr(&mut self, local: u32, value: &PtrExpr) -> Result<(), KernelTrap> {
        let (base, at) = match value {
            PtrExpr::Base { base, index } => (*base, self.ptr_int(index)?),
            PtrExpr::ByteView { base, byte_offset } => {
                self.byte_view_ptr(local, base, byte_offset)?
            }
            PtrExpr::FromArray { array, index } => self.array_arg_ptr(array, index)?,
            PtrExpr::Offset { from, by } => {
                let (base, at) = self.pointer(*from)?;
                let by = self.ptr_int(by)?;
                (base, at.checked_add(by).ok_or_else(overflow)?)
            }
            PtrExpr::Peer { from, rank } => self.peer_ptr(from, rank)?,
            PtrExpr::Select { cond, then, els } => {
                let from = if self.truthy(cond)? { then } else { els };
                self.pointer(*from)?
            }
            PtrExpr::Element { array, index } => self.element_ptr(array, index)?,
            PtrExpr::FromInt { value } => {
                let address = self.ptr_int(value)?;
                self.decode(local, address)?
            }
        };
        self.locals[local as usize] = Some(Val::Ptr(base, at));
        Ok(())
    }

    /// The checked element number of `index` in the pointer array `array`.
    fn element_index(&mut self, array: u32, index: &ScalarExpr) -> Result<usize, KernelTrap> {
        let i = self.ptr_int(index)?;
        let len = self.ptr_arrays[array as usize].len();
        usize::try_from(i)
            .ok()
            .filter(|i| *i < len)
            .ok_or(KernelTrap::Unsupported(
                "a pointer array index out of its length",
            ))
    }

    pub(super) fn store_ptr(
        &mut self,
        array: u32,
        index: &ScalarExpr,
        from: u32,
    ) -> Result<(), KernelTrap> {
        let pointer = self.pointer(from)?;
        let i = self.element_index(array, index)?;
        if self.k.shared_pointer_arrays.contains(&array) {
            self.log_shared_element(array, i, AccessKind::Write)?;
            let len = self.ptr_arrays[array as usize].len();
            let c = self.ctx.as_mut().ok_or_else(no_block)?;
            c.block
                .ptr_shared
                .entry(array)
                .or_insert_with(|| vec![None; len])[i] = Some(pointer);
            return Ok(());
        }
        self.ptr_arrays[array as usize][i] = Some(pointer);
        Ok(())
    }

    /// Log an access to element `i` of the block's shared pointer array `array`, as any `Shared` element's is: under a key past the
    /// allocations, so it meets none of theirs.
    fn log_shared_element(
        &mut self,
        array: u32,
        i: usize,
        kind: AccessKind,
    ) -> Result<(), KernelTrap> {
        let key = self.alloc_k.allocs.len() as u32 + array;
        let c = self.ctx.as_mut().ok_or_else(no_block)?;
        c.log_shared(key, i, MemorySpace::Shared, kind)
    }

    /// Element `i` of the block's shared pointer array `array`, logged as a read.
    fn shared_element(
        &mut self,
        array: u32,
        i: usize,
        kind: AccessKind,
    ) -> Result<Option<(PtrBase, i64)>, KernelTrap> {
        self.log_shared_element(array, i, kind)?;
        let c = self.ctx.as_ref().ok_or_else(no_block)?;
        Ok(c.block
            .ptr_shared
            .get(&array)
            .and_then(|v| v.get(i))
            .copied()
            .flatten())
    }

    /// Which instance of `base`'s memory this thread sees: 0 for a buffer or a `Constant` table, the block's for
    /// `Shared`, the thread's for `Private`.
    fn owner(&self, base: PtrBase) -> u64 {
        let (PtrBase::Alloc(a), Some(c)) = (base, self.ctx.as_ref()) else {
            return 0;
        };
        match self.alloc_k.allocs[a as usize].space {
            MemorySpace::Shared => 1 + u64::from(c.block_lin),
            MemorySpace::Private => {
                let threads: u64 = c.launch.block.iter().map(|&n| u64::from(n)).product();
                1 + u64::from(c.block_lin) * threads + u64::from(c.thread_lin)
            }
            _ => 0,
        }
    }

    fn pointee_size(&self, local: u32) -> Result<i64, KernelTrap> {
        let Ty::Scalar(elem) = self.local_tys[local as usize] else {
            return Err(KernelTrap::Unsupported("a packed pointer"));
        };
        Ok(i64::from(
            types::raw_access_bytes(elem).ok_or_else(overflow)?,
        ))
    }

    /// The slots an address can name: the buffer parameters, then the allocations.
    fn address_slots(&self) -> u64 {
        (self.alloc_k.params.len() + self.alloc_k.allocs.len()) as u64
    }

    /// The memory a base names in the running function: the root argument of a buffer (two parameters may alias one), or the allocation.
    fn base_key(&self, base: PtrBase) -> usize {
        match base {
            PtrBase::Buffer(b) => self.root(b),
            PtrBase::Alloc(a) => super::kernel_eval::ALLOC_BIND + a as usize,
            // another block's copy is another memory: the allocation and the block together
            PtrBase::Peer { alloc, rank } => {
                super::kernel_eval::ALLOC_BIND
                    + (1usize << 32) * (1 + rank as usize)
                    + alloc as usize
            }
        }
    }

    /// Run a `PtrCompare`: pointers into one memory compare by element offset; into two memories `==` is false and `<` traps.
    pub(super) fn ptr_compare(
        &mut self,
        local: u32,
        op: PtrCompareOp,
        lhs: u32,
        rhs: u32,
    ) -> Result<(), KernelTrap> {
        let ((base_a, at_a), (base_b, at_b)) = (self.pointer(lhs)?, self.pointer(rhs)?);
        let same = self.base_key(base_a) == self.base_key(base_b);
        let answer = match op {
            PtrCompareOp::Eq => same && at_a == at_b,
            PtrCompareOp::Lt if same => at_a < at_b,
            _ => {
                return Err(KernelTrap::Unsupported(
                    "an order between pointers into different memories",
                ));
            }
        };
        self.locals[local as usize] = Some(Val::Int(i128::from(answer)));
        Ok(())
    }

    pub(super) fn ptr_to_int(&mut self, local: u32, from: u32) -> Result<(), KernelTrap> {
        let (base, at) = self.pointer(from)?;
        if !self.bufmap.is_empty() {
            return Err(KernelTrap::Unsupported("an address taken inside a callee"));
        }
        let slot = match base {
            PtrBase::Buffer(b) => u64::from(b),
            PtrBase::Alloc(a) => self.alloc_k.params.len() as u64 + u64::from(a),
            // no integer address of a peer pointer exists (the checker refuses the conversion)
            PtrBase::Peer { .. } => return Err(no_memory()),
        };
        let region = 1 + slot + self.address_slots() * self.owner(base);
        let bytes = at
            .checked_mul(self.pointee_size(from)?)
            .filter(|b| (-BIAS..BIAS).contains(b))
            .ok_or_else(overflow)?;
        if region >= MAX_REGIONS {
            return Err(KernelTrap::Unsupported(
                "more memory regions than the interpreter's addresses name",
            ));
        }
        let address = (region << REGION_SHIFT) + (BIAS + bytes) as u64;
        self.locals[local as usize] = Some(Val::Raw(u128::from(address), ElementKind::U64));
        Ok(())
    }

    /// The pointer `address` names, for the pointer local `local`: its element type and space must be the memory's.
    fn decode(&self, local: u32, address: i64) -> Result<(PtrBase, i64), KernelTrap> {
        let address = u64::try_from(address).map_err(|_| no_memory())?;
        let region = (address >> REGION_SHIFT)
            .checked_sub(1)
            .ok_or_else(no_memory)?;
        let bytes = (address & ((1 << REGION_SHIFT) - 1)) as i64 - BIAS;
        let slots = self.address_slots();
        if slots == 0 || !self.bufmap.is_empty() {
            return Err(no_memory());
        }
        let (slot, owner) = ((region % slots) as usize, region / slots);
        let decl = self.k.locals[local as usize];
        let params = self.alloc_k.params.len();
        let (base, elem, space) = if slot < params {
            let ParamKind::Buffer { elem, .. } = self.alloc_k.params[slot].kind else {
                return Err(no_memory());
            };
            (PtrBase::Buffer(slot as u32), elem, MemorySpace::Global)
        } else {
            let a = &self.alloc_k.allocs[slot - params];
            (PtrBase::Alloc((slot - params) as u32), a.elem, a.space)
        };
        let takes = decl
            .pointer
            .is_some_and(|want| want == space || want == MemorySpace::Generic);
        let size = self.pointee_size(local)?;
        if owner != self.owner(base) || elem != decl.elem || !takes {
            return Err(no_memory());
        }
        if bytes % size != 0 {
            return Err(KernelTrap::Unsupported(
                "an address that is not a multiple of the pointee's size",
            ));
        }
        Ok((base, bytes / size))
    }

    /// What a pointer may do is what its base allows: the checker proves it for every pointer but one made from an
    /// integer, whose base is only known here.
    fn require_role(&self, base: PtrBase, write: bool) -> Result<(), KernelTrap> {
        let allowed = match base {
            PtrBase::Buffer(b) => match self.k.params.get(b as usize).map(|p| &p.kind) {
                Some(ParamKind::Buffer { role, .. }) => match role {
                    BufferRole::Read => !write,
                    BufferRole::Write => write,
                    BufferRole::ReadWrite => true,
                },
                _ => true,
            },
            PtrBase::Alloc(a) | PtrBase::Peer { alloc: a, .. } => {
                !write || self.alloc_k.allocs[a as usize].space != MemorySpace::Constant
            }
        };
        if allowed {
            Ok(())
        } else {
            Err(KernelTrap::Unsupported(
                "an access the memory behind an integer's pointer does not allow",
            ))
        }
    }

    /// The place `elem` bytes names `byte_offset` bytes past the pointer in `local`: the pointer's own byte position plus the offset as
    /// written (never masked, rounded or aligned), as the byte-addressed place of the storage it names. A misaligned or an
    /// out-of-range access is that place's own typed trap. Reads only.
    pub(super) fn ptr_bytes_place(
        &mut self,
        local: u32,
        byte_offset: &ScalarExpr,
        elem: ElementKind,
    ) -> Result<Place, KernelTrap> {
        let (base, at) = self.pointer(local)?;
        self.require_role(base, false)?;
        let by = self.ptr_int(byte_offset)?;
        let Ty::Scalar(pointee) = self.local_tys[local as usize] else {
            return Err(KernelTrap::Unsupported("a packed pointer"));
        };
        let size = i64::from(types::raw_access_bytes(pointee).ok_or_else(overflow)?);
        let bytes = at
            .checked_mul(size)
            .and_then(|b| b.checked_add(by))
            .ok_or_else(overflow)?;
        let byte_offset = ScalarExpr::ConstInt(i128::from(bytes), I64);
        match base {
            PtrBase::Buffer(buffer) => Ok(Place::Raw {
                buffer,
                byte_offset,
                elem,
            }),
            PtrBase::Alloc(alloc) => Ok(Place::AllocRaw {
                alloc,
                byte_offset,
                elem,
            }),
            PtrBase::Peer { .. } => Err(KernelTrap::Unsupported(
                "a PtrBytes read of a pointer into another block's memory",
            )),
        }
    }

    /// The place `offset` elements past the pointer in `local`.
    pub(super) fn ptr_place(
        &mut self,
        local: u32,
        offset: &ScalarExpr,
        write: bool,
    ) -> Result<Place, KernelTrap> {
        let (base, at) = self.pointer(local)?;
        self.require_role(base, write)?;
        let by = self.ptr_int(offset)?;
        let at = at.checked_add(by).ok_or_else(overflow)?;
        if let PtrBase::Alloc(alloc) = base {
            let Ty::Scalar(elem) = self.local_tys[local as usize] else {
                return Err(KernelTrap::Unsupported("a packed pointer"));
            };
            // a byte view: the allocation's elements are bytes and the pointer's are not, so the access is byte-addressed
            if self.alloc_k.allocs[alloc as usize].elem != elem {
                let size = i64::from(types::raw_access_bytes(elem).ok_or_else(overflow)?);
                let bytes = at.checked_mul(size).ok_or_else(overflow)?;
                return Ok(Place::AllocRaw {
                    alloc,
                    byte_offset: ScalarExpr::ConstInt(i128::from(bytes), I64),
                    elem,
                });
            }
        }
        Ok(match base {
            PtrBase::Alloc(alloc) => Place::Alloc {
                alloc,
                index: ScalarExpr::ConstInt(i128::from(at), I64),
            },
            PtrBase::Peer { alloc, rank } => Place::ClusterPeer {
                alloc,
                block: ScalarExpr::ConstInt(i128::from(rank), I64),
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
