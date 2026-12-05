// SPDX-License-Identifier: MIT OR Apache-2.0
//! The 1-bit `mma.sync.aligned` templates (ROADMAP U19): `.b1` `m8n8k128`, `m16n8k128` and `m16n8k256` with `.and.popc` or
//! `.xor.popc` lift to `Stmt::Mma` with the shipped `unpopped` atom. `.b32` register `r` holds fragment elements
//! `32r..32r+31`, low to high (PTX ISA 9.5 s9.7.16.5), so `A` and `B` are the `U32` word fragments `Stmt::Mma` takes.
//! No new statement and no `Popc` spelling.
//!
//! Patent column (`docs/PATENT-SWEEP.md`): outside as read for the b1 mma atom; the packed/vector popc statement stays
//! held; findings not advice.

use super::asm::Operand;
use super::{R, Sym, Walker, text};
use std::rc::Rc;
use tree_sitter::Node;
use unpopped::exec::{AllocDecl, Extent, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Place, Stmt};
use unpopped::mma::{BitOp, MmaAtom};
use unpopped_vocab::ElementKind as E;

/// The atom a mnemonic names, if it is one of the six 1-bit forms.
pub(super) fn b1_atom(head: &str) -> Option<MmaAtom> {
    let rest = head.strip_prefix("mma.sync.aligned.")?;
    let (shape, rest) = rest.split_once(".row.col.s32.b1.b1.s32.")?;
    let op = match rest {
        "and.popc" => BitOp::And,
        "xor.popc" => BitOp::Xor,
        _ => return None,
    };
    match shape {
        "m8n8k128" => Some(MmaAtom::nvidia_m8n8k128_b1_s32(op)),
        "m16n8k128" => Some(MmaAtom::nvidia_m16n8k128_b1_s32(op)),
        "m16n8k256" => Some(MmaAtom::nvidia_m16n8k256_b1_s32(op)),
        _ => None,
    }
}

/// The operand numbers of `d`, `a`, `b`, `c`: `%N` words, braces dropped, in the counts the atom's registers need.
fn groups(words: &[&str], counts: [usize; 4]) -> Option<[Vec<usize>; 4]> {
    let mut numbers = words.iter().map(|w| {
        w.trim_matches(['{', '}'])
            .strip_prefix('%')
            .and_then(|n| n.parse::<usize>().ok())
    });
    let mut out: [Vec<usize>; 4] = Default::default();
    for (group, count) in out.iter_mut().zip(counts) {
        for _ in 0..count {
            group.push(numbers.next()??);
        }
    }
    numbers.next().is_none().then_some(out)
}

impl Walker<'_, '_> {
    pub(super) fn asm_mma_b1(
        &mut self,
        e: Node<'_>,
        atom: MmaAtom,
        words: &[&str],
        (outs, ins): (&[Operand<'_>], &[Operand<'_>]),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let acc = atom.values(2) as usize;
        let counts = [
            acc,
            atom.values(0) as usize / 32,
            atom.values(1) as usize / 32,
            acc,
        ];
        let Some([d, a, b, c]) = groups(&words[1..], counts) else {
            return self.not_yet(e, format!("the asm template `{}`", words.join(" ")));
        };
        let input = |n: usize| n.checked_sub(outs.len()).and_then(|i| ins.get(i));
        let written = |n: &usize| {
            outs.get(*n)
                .is_some_and(|o| o.constraint == "+r" || o.constraint == "=r")
        };
        // C is read: an `"r"` input or a `"+r"` output
        let read = |n: usize| {
            outs.get(n)
                .filter(|o| o.constraint == "+r")
                .or_else(|| input(n).filter(|o| o.constraint == "r"))
        };
        let distinct = d.iter().enumerate().all(|(i, n)| !d[..i].contains(n));
        let a: Option<Vec<_>> = a
            .iter()
            .map(|&n| input(n).filter(|o| o.constraint == "r"))
            .collect();
        let b: Option<Vec<_>> = b
            .iter()
            .map(|&n| input(n).filter(|o| o.constraint == "r"))
            .collect();
        let c: Option<Vec<_>> = c.iter().map(|&n| read(n)).collect();
        let (Some(a), Some(b), Some(c), true) = (a, b, c, distinct && d.iter().all(written)) else {
            return self.not_yet(e, "an `mma` asm with operands other than `\"+r\"`/`\"=r\"` results and `\"r\"` inputs");
        };
        let tacc = atom.dtypes().2;
        let frag_a = self.asm_fragment(e, "mma_a", E::U32, atom.values(0) / 32);
        let frag_b = self.asm_fragment(e, "mma_b", E::U32, atom.values(1) / 32);
        let frag_c = self.asm_fragment(e, "mma_c", tacc, atom.values(2));
        let frag_d = self.asm_fragment(e, "mma_d", tacc, atom.values(2));
        for (alloc, regs) in [(frag_a, &a), (frag_b, &b)] {
            for (r, operand) in regs.iter().enumerate() {
                let value = self.asm_word(operand.value, E::U32)?;
                self.flush(out);
                out.push(Stmt::Store {
                    place: element(alloc, r),
                    value,
                });
            }
        }
        for (r, operand) in c.iter().enumerate() {
            let value = self.asm_word(operand.value, tacc)?;
            self.flush(out);
            out.push(Stmt::Store {
                place: element(frag_c, r),
                value,
            });
        }
        // resolve every result target before the first write, so no index reads a register already overwritten
        let mut targets = Vec::new();
        for &n in &d {
            let node = outs[n].value;
            let sym = match self.local_of_type(node, E::I32) {
                Some(s) => Some(s),
                None => self.element_of_type(node, E::I32, out)?,
            };
            match sym {
                Some(Sym::Scalar(l, _, super::Fixed::No)) => targets.push(Ok(l)),
                Some(Sym::Element(place, _)) => targets.push(Err(place)),
                _ => {
                    return self.not_yet(
                        node,
                        "an `mma` result that is not an `int` local or memory element",
                    );
                }
            }
        }
        out.push(Stmt::Mma {
            atom,
            a: frag_a,
            b: frag_b,
            c: frag_c,
            d: frag_d,
            extra: Vec::new(),
        });
        for (r, target) in targets.into_iter().enumerate() {
            let place = element(frag_d, r);
            match target {
                Ok(local) => {
                    let fresh = self.new_local(E::I32);
                    out.push(Stmt::Load {
                        local: fresh,
                        place,
                    });
                    out.push(Stmt::Assign {
                        local,
                        value: ScalarExpr::Local(fresh),
                    });
                }
                Err(to) => {
                    let fresh = self.new_local(E::I32);
                    out.push(Stmt::Load {
                        local: fresh,
                        place,
                    });
                    out.push(Stmt::Store {
                        place: Rc::unwrap_or_clone(to),
                        value: ScalarExpr::Local(fresh),
                    });
                }
            }
        }
        Ok(())
    }

    /// A new `Private` fragment array.
    fn asm_fragment(&mut self, e: Node<'_>, stem: &str, ty: E, len: u32) -> u32 {
        let name = format!("{stem}{}_{}", self.allocs.len(), Self::line(e));
        self.allocs.push(AllocDecl::new(
            name,
            MemorySpace::Private,
            ty,
            Extent::Static(len),
        ));
        u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX)
    }

    /// A register operand as a 32-bit word: a C expression of a 32-bit integer type.
    fn asm_word(&mut self, n: Node<'_>, word: E) -> R<ScalarExpr> {
        let (v, vt) = self.expr(n)?;
        if !matches!(vt, E::I32 | E::U32) {
            return self.not_yet(
                n,
                format!(
                    "an `mma` register operand `{}` that is not a 32-bit integer",
                    text(n, self.src)
                ),
            );
        }
        self.convert(v, vt, word, n)
    }
}

/// Element `r` of the array `alloc`.
fn element(alloc: u32, r: usize) -> Place {
    Place::Alloc {
        alloc,
        index: ScalarExpr::ConstInt(r as i128, E::U32),
    }
}
