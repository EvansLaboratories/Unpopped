// SPDX-License-Identifier: MIT OR Apache-2.0
//! Packed locals and vector accesses (ROADMAP U15, slice 2): a packed local is a small C array (`l0[4]`, or `l0[t][4]`
//! in a launch), a lane of it an array element, and a `Load` into or a `Store` of a packed value is one `memcpy` of
//! `lanes` consecutive elements. The program names what is packed; nothing here chooses what to pack.
//!
//! # What the C returns
//!
//! A vector access whose first element is not a multiple of the lane count returns `4` (the oracle's
//! `UnalignedVectorAccess`). One that runs past the allocation, or past the reach of a buffer's view, returns `1`.
//! The C ABI carries no storage length, so the buffer bound is the highest element the view's shape and strides can
//! name: a vector access the oracle allows only because the storage is longer than its view returns `1` here.
//!
//! A packed function result crosses a call through the same out-pointer as a scalar one, which then points to an
//! array of the lanes, copied whole at each `Return` and again into the caller's local.
//!
//! # Declined by name
//!
//! A `BitcastPacked` to a lane type other than the integers, `F32`, `F16`, `Bf16` and `I4`/`U4`, a packed atomic other than the two-lane `F16`/`Bf16` `Add`, and a vector access of a laid-out allocation.

use unpopped::backend::LowerError;
use unpopped::exec::MemorySpace;
use unpopped::ir::{BinaryOp, CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{AtomicOp, KernelFn, LocalDecl, ParamKind, Place};
use unpopped::types::{self, Ty, lane_of, map_children};
use unpopped_vocab::ElementKind;

use crate::base::{Emitter, ctype, refuse};

/// The refusal for a packed local this emitter does not spell.
pub(crate) fn admit_local(i: usize, d: &LocalDecl) -> Result<(), LowerError> {
    if d.lanes == 1 {
        return Ok(());
    }
    ctype(d.elem, &format!("local {i}")).map(|_| ())
}

/// The id of the pseudo-local that names lane `j` of the first packed local; lane ids follow the real locals.
fn lane_ids(k: &KernelFn) -> impl Iterator<Item = (u32, u8)> {
    k.locals
        .iter()
        .zip(0u32..)
        .filter(|(d, _)| d.lanes != 1)
        .flat_map(|(d, p)| (0..d.lanes).map(move |j| (p, j)))
}

/// The local types the lowering sees: the real locals, then one scalar per lane of each packed local.
pub(crate) fn local_types(k: &KernelFn) -> Vec<Ty> {
    let lanes = lane_ids(k).map(|(p, _)| Ty::Scalar(k.locals[p as usize].elem));
    k.locals.iter().map(|d| d.ty()).chain(lanes).collect()
}

/// `(packed local, lane)` when `id` is a pseudo-local.
pub(crate) fn lane_of_id(k: &KernelFn, id: u32) -> Option<(u32, u8)> {
    let n = (id as usize).checked_sub(k.locals.len())?;
    lane_ids(k).nth(n)
}

/// Lane `j` of a `BitcastPacked` of `x`: the operand's bits as an unsigned word, shifted down (lane 0 least
/// significant) and truncated to the lane. Integer, `F32`, `F16`, `Bf16` and four-bit lanes of an operand of 8 to 64 bits; anything else is declined.
fn bits_lane(
    k: &KernelFn,
    x: &ScalarExpr,
    (elem, lanes): (ElementKind, u8),
    j: u8,
) -> Result<ScalarExpr, LowerError> {
    let declined = || {
        refuse(format!(
            "a packed BitcastPacked to {lanes} lanes of {elem:?}"
        ))
    };
    let tys = local_types(k);
    let Ok(Ty::Scalar(from)) = types::infer_ty_in(x, k.compute, &tys) else {
        return Err(declined());
    };
    let word = match types::typed_bits(from) {
        Some(8 | 16 | 32) => ElementKind::U32,
        Some(64) => ElementKind::U64,
        _ => return Err(declined()),
    };
    let width = types::lane_bits(elem).ok_or_else(declined)?;
    let spelled = types::is_cast_int(elem)
        || types::is_subbyte_int(elem)
        || matches!(
            elem,
            ElementKind::F32 | ElementKind::F16 | ElementKind::Bf16
        );
    if j >= lanes || !spelled {
        return Err(declined());
    }
    let bits = shifted_word(x, from, word, u32::from(j) * width);
    Ok(cut_lane(bits, word, elem))
}

/// The bits of `x` (typed `from`) as the unsigned `word`, shifted down by `by` bits.
fn shifted_word(x: &ScalarExpr, from: ElementKind, word: ElementKind, by: u32) -> ScalarExpr {
    let bits = match types::typed_bits(from) {
        _ if from == word => x.clone(),
        // an 8- or 16-bit operand: its own bits as the unsigned type of its width, zero-extended into the word
        Some(w @ (8 | 16)) => {
            let own = if w == 8 {
                ElementKind::U8
            } else {
                ElementKind::U16
            };
            let same = if from == own {
                x.clone()
            } else {
                ScalarExpr::Bitcast(Box::new(x.clone()), own)
            };
            let spec = CastSpec {
                to: word,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            };
            ScalarExpr::Cast(Box::new(same), spec)
        }
        _ => ScalarExpr::Bitcast(Box::new(x.clone()), word),
    };
    if by == 0 {
        return bits;
    }
    let by = ScalarExpr::ConstInt(i128::from(by), word);
    ScalarExpr::Binary(BinaryOp::Shr, Box::new(bits), Box::new(by))
}

/// The low bits of the shifted `word` as a lane of `elem`.
fn cut_lane(mut bits: ScalarExpr, word: ElementKind, elem: ElementKind) -> ScalarExpr {
    // a float lane is cut as the unsigned word of its own width, then reinterpreted
    let to = match elem {
        ElementKind::F32 => ElementKind::U32,
        ElementKind::F16 | ElementKind::Bf16 => ElementKind::U16,
        _ => elem,
    };
    // there is no exact `U64` conversion helper: a wrapping cut of the same bits read as `I64` keeps the same low bits
    if word == ElementKind::U64 {
        bits = ScalarExpr::Bitcast(Box::new(bits), ElementKind::I64);
    }
    let cut = if to == ElementKind::U32 && word == ElementKind::U32 {
        bits
    } else {
        let spec = CastSpec {
            to,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        };
        ScalarExpr::Cast(Box::new(bits), spec)
    };
    if matches!(
        elem,
        ElementKind::F32 | ElementKind::F16 | ElementKind::Bf16
    ) {
        ScalarExpr::Bitcast(Box::new(cut), elem)
    } else {
        cut
    }
}

/// The element of local `id`: a real local's, or that of the packed local whose lane the pseudo-local names.
pub(crate) fn elem_of(k: &KernelFn, id: u32) -> Option<ElementKind> {
    let real = lane_of_id(k, id).map_or(id, |(p, _)| p);
    k.locals.get(real as usize).map(|d| d.elem)
}

/// A packed local read whole, as the `Pack` of its lanes' pseudo-locals.
fn as_pack(k: &KernelFn, p: u32) -> ScalarExpr {
    let lanes = (k.locals.len()..)
        .zip(lane_ids(k))
        .filter(|(_, (q, _))| *q == p)
        .map(|(id, _)| ScalarExpr::Local(id as u32))
        .collect();
    ScalarExpr::Pack(lanes)
}

/// `e` with every lane of a packed value spelled as scalar code over the pseudo-locals.
pub(crate) fn scalarize(k: &KernelFn, e: &ScalarExpr) -> Result<ScalarExpr, LowerError> {
    match e {
        ScalarExpr::Local(p) if k.locals.get(*p as usize).is_some_and(|d| d.lanes != 1) => {
            Ok(as_pack(k, *p))
        }
        // the `Pack` of its lanes, each sliced from the operand's bits: a lane-wise operator over it takes lanes of it
        ScalarExpr::BitcastPacked(y, elem, lanes) => {
            let y = scalarize(k, y)?;
            let lanes = (0..*lanes)
                .map(|j| bits_lane(k, &y, (*elem, *lanes), j))
                .collect::<Result<_, _>>()?;
            Ok(ScalarExpr::Pack(lanes))
        }
        ScalarExpr::Extract(x, j) => {
            let x = scalarize(k, x)?;
            match lane_of(&x, *j) {
                Ok(lane) => Ok(lane),
                // no packed local is involved: the lowering spells or declines the node itself
                Err(_) if k.locals.iter().all(|d| d.lanes == 1) => {
                    Ok(ScalarExpr::Extract(Box::new(x), *j))
                }
                Err(err) => Err(refuse(format!("a lane of a packed value: {err:?}"))),
            }
        }
        _ => map_children(e, &mut |c| scalarize(k, c)),
    }
}

impl Emitter<'_> {
    /// `(element, lanes)` when `local` is packed.
    pub(crate) fn packed_local(&self, local: u32) -> Option<(ElementKind, u8)> {
        let d = &self.k.locals[local as usize];
        (d.lanes != 1).then_some((d.elem, d.lanes))
    }

    /// Whether `value` is a packed value (a whole one, as a vector `Store` takes).
    pub(crate) fn is_packed_value(&self, value: &ScalarExpr) -> bool {
        let tys: Vec<Ty> = self.k.locals.iter().map(|d| d.ty()).collect();
        matches!(
            types::infer_ty_in(value, self.k.compute, &tys),
            Ok(Ty::Packed(..))
        )
    }

    /// The C of each lane of the packed expression `value`, converted to `elem`.
    fn lanes_c(
        &self,
        value: &ScalarExpr,
        (elem, lanes): (ElementKind, u8),
    ) -> Result<Vec<String>, LowerError> {
        let whole = scalarize(self.k, value)?;
        let t = ctype(elem, "a packed lane")?;
        (0..lanes)
            .map(|j| {
                let lane = lane_of(&whole, j)
                    .map_err(|err| refuse(format!("a packed expression: {err:?}")))?;
                Ok(format!("({t})({})", self.value_expr(&lane)?))
            })
            .collect()
    }

    /// The statement that hands result local `r` of this function to its out-pointer `to`.
    pub(crate) fn result_store(&self, to: &str, r: u32) -> String {
        match self.packed_local(r) {
            Some(_) => format!("memcpy({to}, l{r}, sizeof l{r}); "),
            None => format!("*{to} = l{r}; "),
        }
    }

    /// Declare `name`, which receives a callee's result of type `t` and `lanes` lanes, and return the argument that
    /// points the callee at it.
    pub(crate) fn declare_return(&mut self, name: &str, (t, lanes): (&str, u8)) -> String {
        if lanes == 1 {
            self.line(&format!("{t} {name} = 0;"));
            return format!("&{name}");
        }
        self.line(&format!("{t} {name}[{lanes}] = {{0}};"));
        name.to_string()
    }

    /// Bind the value a callee left in `name` to the caller's local `dst`.
    pub(crate) fn bind_return(&mut self, dst: u32, name: &str) -> Result<(), LowerError> {
        if self.packed_local(dst).is_none() {
            return self.bind_local(dst, name);
        }
        let r = self.local_ref(dst);
        self.line(&format!("memcpy({r}, {name}, sizeof {name});"));
        Ok(())
    }

    /// Declare the packed local `l<i>` of a serial kernel, zeroed.
    pub(crate) fn declare_serial_packed(&mut self) -> Result<(), LowerError> {
        for (i, d) in self.k.locals.iter().enumerate() {
            if d.lanes != 1 {
                let t = ctype(d.elem, &format!("local {i}"))?;
                self.line(&format!("{t} l{i}[{}] = {{0}};", d.lanes));
            }
        }
        Ok(())
    }

    /// `local = value` for a packed local: every lane is computed from the old values before any is written.
    pub(crate) fn bind_packed(
        &mut self,
        local: u32,
        value: &ScalarExpr,
        shape: (ElementKind, u8),
    ) -> Result<(), LowerError> {
        let lanes = self.lanes_c(value, shape)?;
        let t = ctype(shape.0, "a packed lane")?;
        let r = self.local_ref(local);
        let n = self.fresh;
        self.fresh += 1;
        self.line(&format!(
            "{{ {t} pk{n}[{}] = {{{}}}; memcpy({r}, pk{n}, sizeof pk{n}); }}",
            shape.1,
            lanes.join(", ")
        ));
        Ok(())
    }

    /// The two-lane `Add` on a pair of `F16` or `Bf16` elements (ROADMAP U12b): each lane decoded, added and encoded
    /// once. The pair is aligned to two elements and lies inside the buffer; a `Place::Multicast` adds into the pair of
    /// every device's copy. `old` receives the pair read.
    pub(crate) fn atomic_pair(
        &mut self,
        op: AtomicOp,
        place: &Place,
        value: &ScalarExpr,
        old: Option<u32>,
    ) -> Result<(), LowerError> {
        let elem = self.place_elem(place)?;
        if op != AtomicOp::Add || !crate::narrow::is_narrow(elem) {
            return Err(refuse(format!("a packed atomic {op:?} on {elem:?}")));
        }
        let t = ctype(elem, "an atomic element")?;
        let parts = self.lanes_c(value, (elem, 2))?;
        let m = self.fresh;
        self.fresh += 1;
        self.line("{");
        self.depth += 1;
        self.line(&format!("{t} av{m}[2] = {{{}}};", parts.join(", ")));
        let sums = [0, 1].map(|j| {
            crate::launch::atomic_new(op, elem, &format!("ap{m}[{j}]"), &format!("av{m}[{j}]"))
        });
        let [low, high] = sums;
        let update = format!("ap{m}[0] = {}; ap{m}[1] = {};", low?, high?);
        if let Place::Multicast { buffer, coords } = place {
            if old.is_some() {
                return Err(refuse("a multicast atomic that returns the old value"));
            }
            self.atomic_pair_devices(m, (*buffer, coords), (t, &update))?;
        } else {
            let at = self.vector_address(place, 2)?;
            self.line(&format!("{t} *ap{m} = &{at};"));
            self.line(&format!(
                "{t} ao{m}[2] = {{ap{m}[0], ap{m}[1]}}; (void)ao{m};"
            ));
            self.line(&update);
            if let Some(local) = old {
                let r = self.local_ref(local);
                self.line(&format!("memcpy({r}, ao{m}, sizeof ao{m});"));
            }
        }
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// The loop of a multicast pair `Add`: the pair of each device's copy is checked, then updated.
    fn atomic_pair_devices(
        &mut self,
        m: u32,
        (buffer, coords): (u32, &[ScalarExpr]),
        (t, update): (&str, &str),
    ) -> Result<(), LowerError> {
        let info = self.peer_info(buffer, "a Place::Multicast")?;
        self.line(&format!(
            "for (long long md{m} = 0; md{m} < {}; ++md{m}) {{",
            info.devices
        ));
        self.depth += 1;
        let pd = format!("md{m}");
        let n = self.fresh;
        self.fresh += 1;
        let at = self.btab_address(buffer, &pd, (coords, n))?;
        self.line(&format!("if (o{n} % 2 != 0) return 4;"));
        let mut reach = format!("btab{buffer}_base[{pd}]");
        for d in 0..coords.len() {
            let (shape, stride) = (
                format!("btab{buffer}_shape[{pd}][{d}]"),
                format!("btab{buffer}_stride[{pd}][{d}]"),
            );
            reach.push_str(&format!(" + ({stride} > 0 ? ({shape} - 1) * {stride} : 0)"));
        }
        self.line(&format!("if (o{n} + 1 > {reach}) return 1;"));
        self.line(&format!("{t} *ap{m} = &{at}; {update}"));
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// The first element of a vector access of `lanes` at `place`, after its bounds and alignment checks.
    fn vector_address(&mut self, place: &Place, lanes: u8) -> Result<String, LowerError> {
        if let Place::Alloc { alloc, .. } = place {
            let a = &self.k.allocs[*alloc as usize];
            if a.layout.is_some() || a.dyn_layout.is_some() {
                return Err(refuse("a vector access of a laid-out allocation"));
            }
        }
        let n = self.fresh;
        let at = self.address(place)?;
        self.line(&format!("if (o{n} % {lanes} != 0) return 4;"));
        match place {
            Place::Logical { buffer, coords } => {
                let mut reach = format!("b{buffer}_base");
                for d in 0..coords.len() {
                    reach.push_str(&format!(
                        " + (b{buffer}_stride[{d}] > 0 ? (b{buffer}_shape[{d}] - 1) * b{buffer}_stride[{d}] : 0)"
                    ));
                }
                self.line(&format!("if (o{n} + {} > {reach}) return 1;", lanes - 1));
            }
            Place::Alloc { alloc, .. } => {
                let a = &self.k.allocs[*alloc as usize];
                debug_assert!(matches!(
                    a.space,
                    MemorySpace::Shared | MemorySpace::Private
                ));
                let extent = crate::dynamic::extent_expr(self.k, a)?;
                self.line(&format!("if (o{n} + {lanes} > {extent}) return 1;"));
            }
            _ => return Err(refuse("a vector access of this place")),
        }
        Ok(at)
    }

    /// Whether `place` is an element of a packed `I4`/`U4` buffer.
    fn is_subbyte_buffer(&self, place: &Place) -> bool {
        let Place::Logical { buffer, .. } = place else {
            return false;
        };
        matches!(&self.k.params[*buffer as usize].kind,
            ParamKind::Buffer { elem, .. } if types::is_subbyte_int(*elem))
    }

    /// A vector `Load` into the packed local `local`.
    pub(crate) fn vector_load(
        &mut self,
        local: u32,
        place: &Place,
        (_, lanes): (ElementKind, u8),
    ) -> Result<(), LowerError> {
        let at = self.vector_address(place, lanes)?;
        let r = self.local_ref(local);
        if self.is_subbyte_buffer(place) {
            // two elements to a byte: each lane is unpacked on its own
            let lane = self.nth_element(place, &at)?;
            self.line(&format!(
                "for (int cp_ = 0; cp_ < {lanes}; ++cp_) {r}[cp_] = {lane};"
            ));
        } else {
            self.line(&format!("memcpy({r}, &{at}, sizeof {r});"));
        }
        Ok(())
    }

    /// A vector `Store` of the packed value `value`.
    pub(crate) fn vector_store(
        &mut self,
        place: &Place,
        value: &ScalarExpr,
    ) -> Result<(), LowerError> {
        let tys: Vec<Ty> = self.k.locals.iter().map(|d| d.ty()).collect();
        let Ok(Ty::Packed(elem, lanes)) = types::infer_ty_in(value, self.k.compute, &tys) else {
            return Err(refuse("a vector store of a value that is not packed"));
        };
        let parts = self.lanes_c(value, (elem, lanes))?;
        let t = ctype(elem, "a packed lane")?;
        let at = self.vector_address(place, lanes)?;
        let n = self.fresh;
        self.fresh += 1;
        self.line(&format!(
            "{{ {t} pk{n}[{lanes}] = {{{}}}; memcpy(&{at}, pk{n}, sizeof pk{n}); }}",
            parts.join(", ")
        ));
        Ok(())
    }
}
