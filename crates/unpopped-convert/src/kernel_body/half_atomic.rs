// SPDX-License-Identifier: MIT OR Apache-2.0
//! The half-precision atomic add helper of the Baracuda kernels (`baracuda::atomic::add<__half>` and
//! `add<__nv_bfloat16>`): a 32-bit compare-and-swap loop on the word containing the 16-bit element, reached by masking the
//! element's address. This walker recognises **exactly those two function bodies** (comments and white space aside) and lifts
//! a call to either as the one `AtomicRmw` `Add` on the `F16` or `Bf16` element that the helper stands for: the integer
//! address, the mask and the loop do not appear in the lifted kernel. Any other body, a near miss included, is lifted as
//! written (and declines where it always did). It is not a recogniser of compare-and-swap loops in general.
//!
//! The helper bodies are the Baracuda project's own (`baracuda_atomic.cuh`), kept here as the text compared against.

use super::Walker;
use super::inline::callee_params;
use tree_sitter::Node;

/// The parameter list and body of `add<__half>`, comments and white space removed.
const HALF: &str = "(__half*addr,__halfval){uintptr_taddr_int=reinterpret_cast<uintptr_t>(addr);unsignedint*aligned=reinterpret_cast<unsignedint*>(addr_int&~uintptr_t(3));boolis_high=(addr_int&2)!=0;unsignedintold=*aligned;unsignedintassumed;do{assumed=old;unsignedshorthalf_bits=is_high?static_cast<unsignedshort>((assumed>>16)&0xFFFFu):static_cast<unsignedshort>(assumed&0xFFFFu);__halfcur=__ushort_as_half(half_bits);__halfsum=__hadd(cur,val);unsignedshortsum_bits=__half_as_ushort(sum);unsignedintnew_word=is_high?((assumed&0x0000FFFFu)|(static_cast<unsignedint>(sum_bits)<<16)):((assumed&0xFFFF0000u)|static_cast<unsignedint>(sum_bits));old=atomicCAS(aligned,assumed,new_word);}while(assumed!=old);}";

/// The parameter list and body of `add<__nv_bfloat16>`, comments and white space removed.
const BF16: &str = "(__nv_bfloat16*addr,__nv_bfloat16val){uintptr_taddr_int=reinterpret_cast<uintptr_t>(addr);unsignedint*aligned=reinterpret_cast<unsignedint*>(addr_int&~uintptr_t(3));boolis_high=(addr_int&2)!=0;floatvf=__bfloat162float(val);unsignedintold=*aligned;unsignedintassumed;do{assumed=old;unsignedshortbf_bits=is_high?static_cast<unsignedshort>((assumed>>16)&0xFFFFu):static_cast<unsignedshort>(assumed&0xFFFFu);__nv_bfloat16cur;unsignedshortcur_bits_le=bf_bits;memcpy(&cur,&cur_bits_le,sizeof(cur));floatsum_f=__bfloat162float(cur)+vf;__nv_bfloat16sum=__float2bfloat16(sum_f);unsignedshortsum_bits;memcpy(&sum_bits,&sum,sizeof(sum));unsignedintnew_word=is_high?((assumed&0x0000FFFFu)|(static_cast<unsignedint>(sum_bits)<<16)):((assumed&0xFFFF0000u)|static_cast<unsignedint>(sum_bits));old=atomicCAS(aligned,assumed,new_word);}while(assumed!=old);}";

/// `s` without comments and white space.
pub(super) fn squeeze(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('/', Some('/')) => {
                for d in chars.by_ref() {
                    if d == '\n' {
                        break;
                    }
                }
            }
            ('/', Some('*')) => {
                chars.next();
                let mut prev = ' ';
                for d in chars.by_ref() {
                    if prev == '*' && d == '/' {
                        break;
                    }
                    prev = d;
                }
            }
            (c, _) if c.is_whitespace() => {}
            (c, _) => out.push(c),
        }
    }
    out
}

impl<'s, 't> Walker<'s, 't> {
    /// Whether `func` is one of the two half-precision atomic add helpers, word for word.
    pub(super) fn is_half_atomic_add(&self, func: Node<'_>) -> bool {
        let (Some(params), Some(body)) = (callee_params(func), func.child_by_field_name("body"))
        else {
            return false;
        };
        let shape = squeeze(&self.src[params.start_byte()..body.end_byte()]);
        shape == HALF || shape == BF16
    }
}
