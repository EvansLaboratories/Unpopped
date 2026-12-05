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

/// The C expressions of an `mma` asm: the `A`, `B` and `C` registers read and the `D` registers written.
struct Registers<'n> {
    a: Vec<Node<'n>>,
    b: Vec<Node<'n>>,
    c: Vec<Node<'n>>,
    d: Vec<Node<'n>>,
}

/// The registers the template's `%N` words name, if each has the constraint its role needs: a result is a distinct `"+r"` or
/// `"=r"` output, `A` and `B` are `"r"` inputs, `C` is a `"r"` input or a `"+r"` output.
fn registers<'n>(
    atom: &MmaAtom,
    words: &[&str],
    (outs, ins): (&[Operand<'n>], &[Operand<'n>]),
) -> Option<Registers<'n>> {
    let acc = atom.values(2) as usize;
    let counts = [
        acc,
        atom.values(0) as usize / 32,
        atom.values(1) as usize / 32,
        acc,
    ];
    let [d, a, b, c] = groups(words, counts)?;
    let input = |n: usize| {
        let i = n.checked_sub(outs.len())?;
        ins.get(i).filter(|o| o.constraint == "r").map(|o| o.value)
    };
    let read = |n: usize| match outs.get(n) {
        Some(o) => (o.constraint == "+r").then_some(o.value),
        None => input(n),
    };
    let written = |n: usize| {
        outs.get(n)
            .filter(|o| o.constraint == "+r" || o.constraint == "=r")
            .map(|o| o.value)
    };
    if d.iter().enumerate().any(|(i, n)| d[..i].contains(n)) {
        return None;
    }
    Some(Registers {
        a: a.into_iter().map(input).collect::<Option<_>>()?,
        b: b.into_iter().map(input).collect::<Option<_>>()?,
        c: c.into_iter().map(read).collect::<Option<_>>()?,
        d: d.into_iter().map(written).collect::<Option<_>>()?,
    })
}

/// Where a result register lands: a scalar local, or a memory element.
enum Target {
    Local(u32),
    Element(Rc<Place>),
}

impl Walker<'_, '_> {
    pub(super) fn asm_mma_b1(
        &mut self,
        e: Node<'_>,
        atom: MmaAtom,
        words: &[&str],
        operands: (&[Operand<'_>], &[Operand<'_>]),
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let Some(regs) = registers(&atom, &words[1..], operands) else {
            return self.not_yet(
                e,
                format!("the asm template `{}` with these operands", words.join(" ")),
            );
        };
        let tacc = atom.dtypes().2;
        let a = self.asm_fragment(e, "mma_a", E::U32, atom.values(0) / 32);
        let b = self.asm_fragment(e, "mma_b", E::U32, atom.values(1) / 32);
        let c = self.asm_fragment(e, "mma_c", tacc, atom.values(2));
        let d = self.asm_fragment(e, "mma_d", tacc, atom.values(2));
        self.asm_fill(a, E::U32, &regs.a, out)?;
        self.asm_fill(b, E::U32, &regs.b, out)?;
        self.asm_fill(c, tacc, &regs.c, out)?;
        // resolve every result target before the first write, so no index reads a register already overwritten
        let targets = regs
            .d
            .iter()
            .map(|&n| self.asm_target(n, out))
            .collect::<R<Vec<_>>>()?;
        out.push(Stmt::Mma {
            atom,
            a,
            b,
            c,
            d,
            extra: Vec::new(),
        });
        for (r, target) in targets.into_iter().enumerate() {
            self.asm_write(element(d, r), target, out);
        }
        Ok(())
    }

    /// Store each register of one operand into its fragment.
    fn asm_fill(&mut self, alloc: u32, word: E, regs: &[Node<'_>], out: &mut Vec<Stmt>) -> R<()> {
        for (r, &n) in regs.iter().enumerate() {
            let value = self.asm_word(n, word)?;
            self.flush(out);
            out.push(Stmt::Store {
                place: element(alloc, r),
                value,
            });
        }
        Ok(())
    }

    /// The `int` local or memory element a result register names, its index evaluated now.
    fn asm_target(&mut self, n: Node<'_>, out: &mut Vec<Stmt>) -> R<Target> {
        let sym = match self.local_of_type(n, E::I32) {
            Some(s) => Some(s),
            None => self.element_of_type(n, E::I32, out)?,
        };
        match sym {
            Some(Sym::Scalar(l, _, super::Fixed::No)) => Ok(Target::Local(l)),
            Some(Sym::Element(place, _)) => Ok(Target::Element(place)),
            _ => self.not_yet(
                n,
                "an `mma` result that is not an `int` local or memory element",
            ),
        }
    }

    /// Move the `D` fragment element at `from` to its target.
    fn asm_write(&mut self, from: Place, to: Target, out: &mut Vec<Stmt>) {
        let local = self.new_local(E::I32);
        out.push(Stmt::Load { local, place: from });
        let value = ScalarExpr::Local(local);
        out.push(match to {
            Target::Local(local) => Stmt::Assign { local, value },
            Target::Element(place) => Stmt::Store {
                place: Rc::unwrap_or_clone(place),
                value,
            },
        });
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
