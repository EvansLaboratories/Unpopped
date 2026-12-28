// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `Stmt::Mma` as serial C (ROADMAP U7 S2; `docs/options-u7-mma-atoms.md`): a **block-level** construct between two
//! thread loops, like a collective. The thread loop before it has stored every lane's A, B and C fragments in the
//! `Private` arrays (`sh<alloc>[t * n + v]`); the construct then walks the consecutive subgroups of the atom's lane
//! count, gathers each one's fragments into the logical column-major matrices through id tables **baked from the atom**
//! (`MmaAtom::id`, so the C and the oracle read the same layout data), forms `D = A.B + C`, and scatters each lane's D
//! fragment back. The arithmetic is the oracle's (`oracle/kernel_mma.rs`): floats are summed from `C` in ascending `k`
//! order in `double` and rounded once when stored to the accumulator element; integers are exact in `long long` and
//! wrap when stored. An atom with **block scales** is spelled too: they multiply the factors of each `k` block; the
//! extras' id tables come from the atom like the rest, and lanes that hold one element of a broadcast scale must
//! agree (the oracle traps on a disagreement; the C takes the last, so that is a precondition of the program). A 2:4
//! sparse atom is refused by name: only an NVIDIA emitter lowers it. A fragment element type this emitter cannot
//! spell is refused with a typed error naming it. `F16` and `Bf16` fragments are bit patterns: an operand is decoded
//! when gathered, and a narrow accumulator sums in `double` and is rounded once when stored. A blocked atom
//! (`MmaAtom::blocks`, the AMD ones) takes each block's own columns of `A`.

use unpopped::backend::LowerError;
use unpopped::kernel::Stmt;
use unpopped::mma::{ExtraRole, MmaAtom};
use unpopped_vocab::ElementKind;

use crate::base::{Emitter, ctype, refuse};

/// `static const int <name>[] = {...};` of the logical id of every (lane, value) slot of operand `which`.
fn id_table(atom: &MmaAtom, which: usize, name: &str) -> Result<String, LowerError> {
    let mut ids = Vec::new();
    for lane in 0..atom.lanes() {
        for v in 0..atom.values(which) {
            let id = atom
                .id(which, lane, v)
                .ok_or_else(|| refuse("an MMA fragment slot outside the atom"))?;
            ids.push(id.to_string());
        }
    }
    Ok(format!(
        "static const int {name}[] = {{{}}};",
        ids.join(", ")
    ))
}

/// The C type of an MMA fragment element: a narrow float is its bit pattern. The product and the sum run on `double`, so
/// the gather decodes a narrow operand (ROADMAP U26). A narrow accumulator is encoded from the `double`
/// sum ([`crate::narrow::exact_store_fn`]).
fn fragment_ctype(t: ElementKind, what: &str) -> Result<&'static str, LowerError> {
    ctype(t, what)
}

/// `value` read from a fragment element of type `t` as the `wide` value the product works on.
fn read_element(t: ElementKind, wide: &str, value: &str) -> String {
    match crate::narrow::load_fn(t) {
        Some(dec) => format!("({wide}){dec}({value})"),
        None => format!("({wide}){value}"),
    }
}

fn is_float(t: ElementKind) -> bool {
    matches!(
        t,
        ElementKind::F32 | ElementKind::F32Strict | ElementKind::F64
    )
}

/// The block length and the extra-operand slots of the two scales of a block-scaled atom, or `None` for any other.
fn scale_block(atom: &MmaAtom) -> Option<(usize, usize, usize)> {
    match (
        atom.block(),
        atom.extra_which(ExtraRole::ScaleA),
        atom.extra_which(ExtraRole::ScaleB),
    ) {
        (Some(bk), Some(wa), Some(wb)) => Some((bk as usize, wa, wb)),
        _ => None,
    }
}

/// What an emitter cannot spell of an MMA over a block of `nt` threads with `extras` extra operands, refused before any text is
/// written; otherwise the atom's extra-operand roles and the C type of its accumulator fragment.
fn admit_mma(
    atom: &MmaAtom,
    extras: usize,
    nt: u32,
) -> Result<(Vec<(ExtraRole, ElementKind)>, &'static str), LowerError> {
    if atom.groups() != 1 {
        return Err(refuse(
            "an MMA atom that runs independent groups of lanes in one subgroup (no emitter spells it yet)",
        ));
    }
    let roles: Vec<(ExtraRole, ElementKind)> = atom.extras().collect();
    if extras != roles.len() {
        return Err(refuse("an MMA whose extra operands are not the atom's"));
    }
    if atom.extra_which(ExtraRole::Metadata).is_some() {
        return Err(refuse(
            "a 2:4 sparse matrix multiply (MmaAtom::with_sparse_24) is lowered by an NVIDIA emitter only",
        ));
    }
    if nt % atom.lanes() != 0 {
        return Err(refuse(
            "a block that is not a whole number of the atom's subgroups",
        ));
    }
    let (ta, tb, tacc) = atom.dtypes();
    for (t, what) in [(ta, "an MMA A fragment"), (tb, "an MMA B fragment")] {
        fragment_ctype(t, what)?;
    }
    for (_, t) in &roles {
        fragment_ctype(*t, "an MMA extra fragment")?;
    }
    let td = fragment_ctype(tacc, "an MMA accumulator fragment")?;
    Ok((roles, td))
}

impl Emitter<'_> {
    /// Spell a `Stmt::Mma` at block level (the caller is between two thread loops).
    pub(crate) fn mma(&mut self, st: &Stmt) -> Result<(), LowerError> {
        let Stmt::Mma {
            atom,
            a,
            b,
            c,
            d,
            extra,
        } = st
        else {
            unreachable!("mma is called for an Mma");
        };
        let info = self.launch.expect("a launched emitter");
        let nt = info.threads();
        let lanes = atom.lanes();
        let (ta, tb, tacc) = atom.dtypes();
        let (roles, td) = admit_mma(atom, extra.len(), nt)?;
        // a narrow float accumulator sums in `double` and is rounded once when stored
        let wide = if is_float(tacc) || crate::narrow::is_narrow(tacc) {
            "double"
        } else {
            "long long"
        };
        let id = self.fresh;
        self.fresh += 1;
        self.mma_open(atom, (id, roles.len()), (nt, lanes))?;
        let mut allocs = vec![*a, *b, *c];
        allocs.extend(extra.iter().copied());
        let mut dtypes = vec![ta, tb, tacc];
        dtypes.extend(roles.iter().map(|(_, t)| *t));
        self.mma_gather(atom, &allocs, &dtypes, id, wide);
        let a_name = "ma";
        if atom.tf32_inputs() {
            // the tf32 atoms round A and B to tf32 (ties away from zero, `cvt.rna.tf32.f32`) before the products
            let ((ar, ac), (br, bc)) = (atom.dims(0), atom.dims(1));
            self.mma_round_tf32(a_name, (ar * ac) as usize);
            self.mma_round_tf32("mb", (br * bc) as usize);
        }
        self.mma_product(atom, wide, a_name, scale_block(atom));
        let vd = atom.values(2);
        let element = format!("md[mi{id}o2[l * {vd} + v]]");
        let stored = match crate::narrow::exact_store_fn(tacc) {
            Some(encode) => format!("{encode}({element})"),
            None => format!("({td}){element}"),
        };
        self.line(&format!(
            "for (int l = 0; l < {lanes}; ++l) for (int v = 0; v < {vd}; ++v) sh{d}[(long long)(g + l) * {vd} + v] = {stored};"
        ));
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// Open the block of one MMA: the lane-to-element table of every operand, then the loop over the block's subgroups.
    fn mma_open(
        &mut self,
        atom: &MmaAtom,
        (id, n_extra): (u32, usize),
        (nt, lanes): (u32, u32),
    ) -> Result<(), LowerError> {
        self.line("{");
        self.depth += 1;
        for w in 0..3 + n_extra {
            let table = id_table(atom, w, &format!("mi{id}o{w}"))?;
            self.line(&table);
        }
        self.line(&format!(
            "for (int g = 0; g < {nt}; g += {lanes}) {{ /* {} */",
            atom.name()
        ));
        self.depth += 1;
        Ok(())
    }

    /// Declare the logical matrices of one subgroup and fill every operand from the lanes' fragments.
    fn mma_gather(
        &mut self,
        atom: &MmaAtom,
        allocs: &[u32],
        dtypes: &[ElementKind],
        id: u32,
        wide: &str,
    ) {
        let (m, n) = atom.dims(2);
        let lanes = atom.lanes();
        self.line(&format!("{wide} md[{}];", m * n));
        for (w, alloc) in allocs.iter().enumerate() {
            let (rows, cols) = atom.dims(w);
            let vals = atom.values(w);
            let ty = wide;
            let nm = ["ma", "mb", "mc"]
                .get(w)
                .map_or_else(|| format!("me{w}"), |s| (*s).to_string());
            self.line(&format!("{ty} {nm}[{}];", rows * cols));
            let read = read_element(
                dtypes[w],
                ty,
                &format!("sh{alloc}[(long long)(g + l) * {vals} + v]"),
            );
            self.line(&format!(
                "for (int l = 0; l < {lanes}; ++l) for (int v = 0; v < {vals}; ++v) {nm}[mi{id}o{w}[l * {vals} + v]] = {read};"
            ));
        }
    }

    /// Round the `count` logical values of `name` to tf32: the `f32` bits plus `0x1000`, the low 13 mantissa bits cleared
    /// (a carry into the exponent is the overflow to infinity; a non-finite value is left as it is).
    fn mma_round_tf32(&mut self, name: &str, count: usize) {
        self.line(&format!(
            "for (int i = 0; i < {count}; ++i) {{ union {{ float f; unsigned int u; }} t; t.f = (float){name}[i];              if ((t.u & 0x7f800000u) != 0x7f800000u) t.u = (t.u + 0x1000u) & 0xFFFFE000u; {name}[i] = t.f; }}"
        ));
    }

    /// `D = A.B + C` over the logical matrices: from `C`, ascending `k`; `(block, sfa, sfb)` scales each factor.
    fn mma_product(
        &mut self,
        atom: &MmaAtom,
        wide: &str,
        a: &str,
        scales: Option<(usize, usize, usize)>,
    ) {
        let (m, n, k) = atom.mnk();
        let blocks = atom.blocks();
        let cols = n * blocks;
        // block `b` of a blocked atom takes columns `b*k..` of `A`
        let a_col = if blocks == 1 {
            String::from("i")
        } else {
            format!("({k} * (col / {n}) + i)")
        };
        self.line(&format!(
            "for (int col = 0; col < {cols}; ++col) for (int row = 0; row < {m}; ++row) {{"
        ));
        self.depth += 1;
        self.line(&format!("{wide} s = mc[row + {m} * col];"));
        let term = match scales {
            Some((bk, wa, wb)) => format!(
                "({a}[row + {m} * i] * me{wa}[row + {m} * (i / {bk})]) * (mb[i + {k} * col] * me{wb}[i / {bk} + {} * col])",
                k as usize / bk
            ),
            None => format!("{a}[row + {m} * {a_col}] * mb[i + {k} * col]"),
        };
        self.line(&format!("for (int i = 0; i < {k}; ++i) s += {term};"));
        self.line(&format!("md[row + {m} * col] = s;"));
        self.depth -= 1;
        self.line("}");
    }
}
