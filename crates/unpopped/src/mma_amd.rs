// SPDX-License-Identifier: MIT OR Apache-2.0
//! **AMD matrix atoms** (ROADMAP U114): the dense `v_mfma_*` (CDNA 1-3, 64 lanes) and `v_wmma_*` (RDNA 3/4, wave 32
//! and 64) instructions as [`MmaAtom`]s. The thread-value layouts are generated from AMD's matrix instruction
//! calculator (MIT, Copyright (c) 2022-2025 Advanced Micro Devices, Inc.; the notice is in `mma_amd_table.rs`, the
//! generator is `tools/gen_amd_mma_tables.py`).
//!
//! The interpreter and `unpopped-cpu-c` run these atoms. No emitter in this repository prints an AMD instruction; an
//! emitter that does not print one must refuse it by name (atom names start with `amd.`).
//!
//! Fragment values of a lane are in register order (VGPR number, then the bit position inside the register), block by
//! block where the atom has [blocks](MmaAtom::blocks).
//!
//! Not built, and refused by name ([`MmaAtomError::NoAtom`]): the sparse `v_smfmac_*` / `v_swmmac_*`, the `xf32` and
//! CDNA 3 `fp8`/`bf8` `v_mfma_*`, and `v_wmma_i32_16x16x16_iu4` at wave 64.

use unpopped_vocab::ElementKind;

use crate::exec::Scope;
use crate::mma::{AtomSpec, MmaAtom, MmaAtomError, flat};

#[path = "mma_amd_table.rs"]
mod table;

/// An AMD GPU architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AmdArch {
    /// CDNA 1 (`gfx908`).
    Cdna1,
    /// CDNA 2 (`gfx90a`).
    Cdna2,
    /// CDNA 3 (`gfx940`-`gfx942`).
    Cdna3,
    /// RDNA 3 (`gfx11xx`).
    Rdna3,
    /// RDNA 4 (`gfx12xx`).
    Rdna4,
}

/// An operand type of a table row; `Iu8` and `Iu4` take their signedness from the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    F16,
    Bf16,
    F32,
    F64,
    I8,
    I32,
    Fp8E4M3FN,
    Fp8E5M2,
    Iu8,
    Iu4,
}

impl Ty {
    const fn elem(self, signed: bool) -> ElementKind {
        match self {
            Ty::F16 => ElementKind::F16,
            Ty::Bf16 => ElementKind::Bf16,
            Ty::F32 => ElementKind::F32,
            Ty::F64 => ElementKind::F64,
            Ty::I8 => ElementKind::I8,
            Ty::I32 => ElementKind::I32,
            Ty::Fp8E4M3FN => ElementKind::Fp8E4M3FN,
            Ty::Fp8E5M2 => ElementKind::Fp8E5M2,
            Ty::Iu8 if signed => ElementKind::I8,
            Ty::Iu8 => ElementKind::U8,
            Ty::Iu4 if signed => ElementKind::I4,
            Ty::Iu4 => ElementKind::U4,
        }
    }

    const fn takes_signedness(self) -> bool {
        matches!(self, Ty::Iu8 | Ty::Iu4)
    }
}

/// One generated table row.
struct Row {
    arch: AmdArch,
    name: &'static str,
    wave: u32,
    mnk: (u32, u32, u32),
    blocks: u32,
    ty: (Ty, Ty, Ty),
    a: &'static [(i64, i64)],
    b: &'static [(i64, i64)],
    c: &'static [(i64, i64)],
}

/// Every built atom as `(architecture, instruction, wave size)`.
pub fn amd_instructions() -> impl Iterator<Item = (AmdArch, &'static str, u32)> {
    table::ROWS.iter().map(|r| (r.arch, r.name, r.wave))
}

impl MmaAtom {
    /// The atom of an AMD instruction at a wave size (64 for CDNA; 32 or 64 for RDNA). The integer `iu8`/`iu4`
    /// instructions need [`amd_int`](Self::amd_int).
    ///
    /// # Errors
    /// [`MmaAtomError::NoAtom`] for an instruction, wave size or architecture with no atom;
    /// [`MmaAtomError::Signedness`] for an `iu8`/`iu4` instruction.
    pub fn amd(arch: AmdArch, instruction: &str, wave: u32) -> Result<Self, MmaAtomError> {
        build(arch, instruction, wave, None)
    }

    /// The atom of an AMD `iu8`/`iu4` instruction, saying whether `A` and `B` are signed.
    ///
    /// # Errors
    /// [`MmaAtomError::NoAtom`] as [`amd`](Self::amd); [`MmaAtomError::Signedness`] for any other instruction.
    pub fn amd_int(
        arch: AmdArch,
        instruction: &str,
        wave: u32,
        a_signed: bool,
        b_signed: bool,
    ) -> Result<Self, MmaAtomError> {
        build(arch, instruction, wave, Some((a_signed, b_signed)))
    }
}

fn build(
    arch: AmdArch,
    instruction: &str,
    wave: u32,
    signed: Option<(bool, bool)>,
) -> Result<MmaAtom, MmaAtomError> {
    let named = format!("{arch:?} {instruction} (wave {wave})");
    let Some(row) = table::ROWS
        .iter()
        .find(|r| r.arch == arch && r.name == instruction && r.wave == wave)
    else {
        return Err(MmaAtomError::NoAtom(named));
    };
    let (ta, tb, tacc) = row.ty;
    if signed.is_some() != ta.takes_signedness() {
        return Err(MmaAtomError::Signedness(named));
    }
    let (sa, sb) = signed.unwrap_or_default();
    let arch_name = format!("{arch:?}").to_lowercase();
    let mut name = format!("amd.{arch_name}.{instruction}");
    if arch_name.starts_with("rdna") {
        name.push_str(&format!(".wave{wave}"));
    }
    if signed.is_some() {
        let tag = |s: bool| if s { 'i' } else { 'u' };
        name.push_str(&format!(".{}{}", tag(sa), tag(sb)));
    }
    MmaAtom::blocked(
        AtomSpec {
            name: &name,
            mnk: row.mnk,
            dtypes: (ta.elem(sa), tb.elem(sb), tacc.elem(true)),
            scope: Scope::Subgroup,
            lanes: row.wave,
        },
        row.blocks,
        [&flat(row.a), &flat(row.b), &flat(row.c)],
    )
}
