// SPDX-License-Identifier: MIT OR Apache-2.0
//! The half-precision atomic **max, min and multiply** helpers of the Baracuda kernels (`baracuda::atomic::max<__half>` and
//! `max<__nv_bfloat16>`, and the same for `min` and `mul`): a 32-bit compare-and-swap loop on the word containing the 16-bit
//! element, with the combine done in `f32` and a no-change early-out. As the add helper (`half_atomic.rs`), this walker
//! recognises **exactly those twelve function bodies** (comments and white space aside) and no other; a near miss is lifted as
//! written and declines where it always did.
//!
//! A call lifts to a loop on the element's own 16 bits, through a byte-offset place of the unsigned 16-bit type: read the
//! element, promote it to `f32`, combine it with the promoted operand, round once to the element type, stop if that changes
//! nothing, else `AtomicCas` it against the value read and go round again if another thread got there first. The loop is the
//! helper's, minus the address arithmetic: it retries when its own 16 bits changed, where the helper also retried when only the
//! neighbouring 16 bits did, which cannot change the result.
//!
//! **NaN and signed zero.** The combine is the helper's own: `max` and `min` are `fmaxf` and `fminf` (a NaN operand yields the
//! other operand; both NaN yields NaN), `mul` is the `f32` product. They are not the IR's float `AtomicRmw` `Max` and `Min`,
//! which keep a NaN, so the lifted statement says what the helper does and a native atomic would not. `fmaxf(-0, +0)` and
//! `fminf(-0, +0)` follow the IR's `FmaxIeee` and `FminIeee`. A result that is the bits already in memory (a NaN payload
//! included) stores nothing.
//!
//! The helper bodies are the Baracuda project's own (`baracuda_block_atomic.cuh`), kept here as the text compared against.

use super::*;
use unpopped::ir::BinaryOp;

/// The parameter list and body of `OP<__half>`, comments and white space removed, with `@C@` where the combine expression goes.
const HALF: &str = "(__half*addr,__halfval){constuintptr_taddr_int=reinterpret_cast<uintptr_t>(addr);unsignedint*aligned=reinterpret_cast<unsignedint*>(addr_int&~uintptr_t(3));constboolis_high=(addr_int&2)!=0;constfloatval_f=__half2float(val);unsignedintold=*aligned;unsignedintassumed;do{assumed=old;constunsignedshortcur_bits=is_high?static_cast<unsignedshort>((assumed>>16)&0xFFFFu):static_cast<unsignedshort>(assumed&0xFFFFu);constfloatcur_f=__half2float(__ushort_as_half(cur_bits));constunsignedshortres_bits=__half_as_ushort(__float2half(@C@));constunsignedintnew_word=is_high?((assumed&0x0000FFFFu)|(static_cast<unsignedint>(res_bits)<<16)):((assumed&0xFFFF0000u)|static_cast<unsignedint>(res_bits));if(new_word==assumed)return;old=atomicCAS(aligned,assumed,new_word);}while(assumed!=old);}";

/// The parameter list and body of `OP<__nv_bfloat16>`, comments and white space removed, with `@C@` where the combine goes.
const BF16: &str = "(__nv_bfloat16*addr,__nv_bfloat16val){constuintptr_taddr_int=reinterpret_cast<uintptr_t>(addr);unsignedint*aligned=reinterpret_cast<unsignedint*>(addr_int&~uintptr_t(3));constboolis_high=(addr_int&2)!=0;constfloatval_f=__bfloat162float(val);unsignedintold=*aligned;unsignedintassumed;do{assumed=old;constunsignedshortcur_bits=is_high?static_cast<unsignedshort>((assumed>>16)&0xFFFFu):static_cast<unsignedshort>(assumed&0xFFFFu);__nv_bfloat16cur;memcpy(&cur,&cur_bits,sizeof(cur));constfloatcur_f=__bfloat162float(cur);const__nv_bfloat16res=__float2bfloat16(@C@);unsignedshortres_bits;memcpy(&res_bits,&res,sizeof(res));constunsignedintnew_word=is_high?((assumed&0x0000FFFFu)|(static_cast<unsignedint>(res_bits)<<16)):((assumed&0xFFFF0000u)|static_cast<unsignedint>(res_bits));if(new_word==assumed)return;old=atomicCAS(aligned,assumed,new_word);}while(assumed!=old);}";

/// The combine each helper family states, in the helper's own spelling with white space removed.
const COMBINES: [(CasOp, &str); 3] = [
    (CasOp::Max, "fmaxf(cur_f,val_f)"),
    (CasOp::Min, "fminf(cur_f,val_f)"),
    (CasOp::Mul, "cur_f*val_f"),
];

/// Which of the three helpers a function is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CasOp {
    Max,
    Min,
    Mul,
}

impl<'s, 't> Walker<'s, 't> {
    /// Which half-precision atomic max, min or multiply helper `func` is, word for word, if it is one.
    pub(super) fn half_cas_op(&self, func: Node<'_>) -> Option<CasOp> {
        let (params, body) = (
            super::inline::callee_params(func)?,
            func.child_by_field_name("body")?,
        );
        let shape = super::half_atomic::squeeze(&self.src[params.start_byte()..body.end_byte()]);
        COMBINES.iter().find_map(|&(op, combine)| {
            [HALF, BF16]
                .iter()
                .any(|t| t.replace("@C@", combine) == shape)
                .then_some(op)
        })
    }

    /// A call of one of those helpers as the loop it stands for (see the module comment). `out` receives the statements.
    pub(super) fn half_cas_call(
        &mut self,
        call: Node<'_>,
        op: CasOp,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (target, operand) = self.half_cas_target(call)?;
        let val_f = self.new_local(E::F32);
        let widened = self.widened_operand(operand, target.elem)?;
        out.append(&mut self.hoisted);
        out.push(Stmt::Let {
            local: val_f,
            init: widened,
        });
        let body = self.half_cas_body(call, op, target, val_f)?;
        out.push(Stmt::While {
            cond: ScalarExpr::ConstInt(1, E::I32),
            body,
        });
        Ok(())
    }

    /// The element, its 16-bit place and scope for the helper's address argument, and the operand's node.
    fn half_cas_target<'n>(&mut self, call: Node<'n>) -> R<(Target, Node<'n>)> {
        let args = self.call_args(call);
        let [address, operand] = args[..] else {
            return self.not_yet(
                call,
                format!("an atomic helper with {} argument(s)", args.len()),
            );
        };
        // `&out[1]` on a buffer lifts as an indexed place elsewhere; the loop needs the bytes, so ask for the pointer first
        let (place, elem, scope) = match self.ptr_expr(address)? {
            Some(p) => {
                let (place, elem) = self.pointer_place(&p, None, address)?;
                (place, elem, Scope::Device)
            }
            None => self.address_of(address)?,
        };
        let Place::Raw {
            buffer,
            byte_offset,
            ..
        } = place
        else {
            return self.not_yet(
                call,
                "a half-precision atomic helper on an element that is not a buffer's",
            );
        };
        let bits = Place::Raw {
            buffer,
            byte_offset,
            elem: E::U16,
        };
        Ok((Target { elem, bits, scope }, operand))
    }

    /// The operand `arg` converted to the element type `elem` (as the helper's parameter is) and then widened to `f32`.
    fn widened_operand(&mut self, arg: Node<'_>, elem: E) -> R<ScalarExpr> {
        let (value, vt) = self.expr(arg)?;
        let value = self.convert(value, vt, elem, arg)?;
        self.convert(value, elem, E::F32, arg)
    }

    /// The body of the loop: read the element's bits, combine, stop if unchanged, compare-and-swap, stop if it took.
    fn half_cas_body(&mut self, call: Node<'_>, op: CasOp, target: Target, val_f: u32) -> R<Block> {
        let Target { elem, bits, scope } = target;
        let [cur, cur_f, res, got] = [E::U16, E::F32, E::U16, E::U16].map(|t| self.new_local(t));
        let (cur_e, val_e) = (ScalarExpr::Local(cur_f), ScalarExpr::Local(val_f));
        let combined = match op {
            CasOp::Max => ScalarExpr::Binary(BinaryOp::FmaxIeee, Box::new(cur_e), Box::new(val_e)),
            CasOp::Min => ScalarExpr::Binary(BinaryOp::FminIeee, Box::new(cur_e), Box::new(val_e)),
            CasOp::Mul => ScalarExpr::Mul(Box::new(cur_e), Box::new(val_e)),
        };
        let as_elem = ScalarExpr::Bitcast(Box::new(ScalarExpr::Local(cur)), elem);
        let rounded = self.convert(combined, E::F32, elem, call)?;
        let widened_cur = self.convert(as_elem, elem, E::F32, call)?;
        Ok(Block(vec![
            Stmt::Load {
                local: cur,
                place: bits.clone(),
            },
            Stmt::Let {
                local: cur_f,
                init: widened_cur,
            },
            Stmt::Let {
                local: res,
                init: ScalarExpr::Bitcast(Box::new(rounded), E::U16),
            },
            stop_if_same(res, cur),
            Stmt::AtomicCas {
                place: bits,
                expected: ScalarExpr::Local(cur),
                desired: ScalarExpr::Local(res),
                old: Some(got),
                order: MemoryOrder::Relaxed,
                scope,
            },
            stop_if_same(got, cur),
        ]))
    }
}

/// What the loop works on: the element type, the 16-bit place and the scope.
struct Target {
    elem: E,
    bits: Place,
    scope: Scope,
}

/// `if (a == b) break;` on two locals.
fn stop_if_same(a: u32, b: u32) -> Stmt {
    Stmt::If {
        cond: ScalarExpr::Binary(
            BinaryOp::CmpEq,
            Box::new(ScalarExpr::Local(a)),
            Box::new(ScalarExpr::Local(b)),
        ),
        then: Block(vec![Stmt::Break]),
        els: Block(vec![]),
    }
}
