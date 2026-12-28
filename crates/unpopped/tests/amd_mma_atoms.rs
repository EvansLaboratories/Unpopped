// SPDX-License-Identifier: MIT OR Apache-2.0
//! The AMD matrix atoms (ROADMAP U114) against AMD's calculator: `data/amd_mma_hashes.txt` holds one hash per atom of
//! the full (operand, lane, value) -> element table as the calculator answers it (see
//! `tools/gen_amd_mma_tables.py`; the file carries the calculator's MIT notice).

use unpopped::mma::{MmaAtom, MmaAtomError};
use unpopped::mma_amd::{AmdArch, amd_instructions};

fn arch(name: &str) -> AmdArch {
    match name {
        "Cdna1" => AmdArch::Cdna1,
        "Cdna2" => AmdArch::Cdna2,
        "Cdna3" => AmdArch::Cdna3,
        "Rdna3" => AmdArch::Rdna3,
        "Rdna4" => AmdArch::Rdna4,
        other => panic!("unknown architecture {other}"),
    }
}

fn fnv1a(data: &[u8], mut h: u64) -> u64 {
    for byte in data {
        h = (h ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn digest(atom: &MmaAtom) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325;
    for which in 0..3 {
        let len = atom.lanes() * atom.values(which);
        h = fnv1a(&len.to_le_bytes(), h);
        for value in 0..atom.values(which) {
            for lane in 0..atom.lanes() {
                let id = atom.id(which, lane, value).expect("a slot in range");
                h = fnv1a(&id.to_le_bytes(), h);
            }
        }
    }
    h
}

fn build(arch: AmdArch, name: &str, wave: u32) -> MmaAtom {
    match MmaAtom::amd(arch, name, wave) {
        Err(MmaAtomError::Signedness(_)) => MmaAtom::amd_int(arch, name, wave, true, false),
        other => other,
    }
    .unwrap_or_else(|e| panic!("{arch:?} {name} wave {wave}: {e:?}"))
}

#[test]
fn every_atom_holds_what_the_calculator_says() {
    let mut expected: Vec<(AmdArch, String, u32, u64)> = include_str!("data/amd_mma_hashes.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            (
                arch(f[0]),
                f[1].to_owned(),
                f[2].parse().unwrap(),
                u64::from_str_radix(f[3], 16).unwrap(),
            )
        })
        .collect();
    assert_eq!(expected.len(), amd_instructions().count());
    assert!(expected.len() > 90);
    for (a, name, wave) in amd_instructions() {
        let i = expected
            .iter()
            .position(|e| e.0 == a && e.1 == name && e.2 == wave)
            .unwrap_or_else(|| panic!("{a:?} {name} wave {wave} has no expected table"));
        let want = expected.swap_remove(i).3;
        assert_eq!(
            digest(&build(a, name, wave)),
            want,
            "{a:?} {name} wave {wave}"
        );
    }
}

#[test]
fn shapes_blocks_and_replicated_inputs() {
    let blocked = build(AmdArch::Cdna3, "v_mfma_f32_4x4x4_16b_f16", 64);
    assert_eq!(blocked.blocks(), 16);
    assert_eq!(blocked.dims(0), (4, 64));
    assert_eq!(blocked.dims(1), (4, 64));
    assert_eq!(blocked.dims(2), (4, 64));
    assert_eq!(blocked.input_copies(0), 1);
    let wave32 = build(AmdArch::Rdna3, "v_wmma_f32_16x16x16_f16", 32);
    let wave64 = build(AmdArch::Rdna3, "v_wmma_f32_16x16x16_f16", 64);
    assert_eq!((wave32.input_copies(0), wave32.input_copies(1)), (2, 2));
    assert_eq!((wave64.input_copies(0), wave64.input_copies(1)), (4, 4));
    assert_eq!(wave64.values(0), 16);
    assert_eq!(wave32.name(), "amd.rdna3.v_wmma_f32_16x16x16_f16.wave32");
    // every NVIDIA atom stays one block with one copy of each input
    let pt = MmaAtom::nvidia_m16n8k16_f16_f32();
    assert_eq!(
        (pt.blocks(), pt.input_copies(0), pt.input_copies(1)),
        (1, 1, 1)
    );
}

#[test]
fn instructions_without_an_atom_are_refused_by_name() {
    for (a, name, wave) in [
        (AmdArch::Cdna3, "v_mfma_f32_16x16x8_xf32", 64),
        (AmdArch::Cdna3, "v_mfma_f32_16x16x32_fp8_fp8", 64),
        (AmdArch::Cdna3, "v_smfmac_f32_16x16x32_f16", 64),
        (AmdArch::Rdna4, "v_swmmac_f32_16x16x32_f16", 32),
        (AmdArch::Cdna1, "v_mfma_f32_32x32x2f32", 32),
    ] {
        let got = MmaAtom::amd(a, name, wave);
        assert!(
            matches!(&got, Err(MmaAtomError::NoAtom(s)) if s.contains(name)),
            "{name}: {got:?}"
        );
    }
    let iu4 = "v_wmma_i32_16x16x16_iu4";
    let half = MmaAtom::amd_int(AmdArch::Rdna4, iu4, 64, true, true);
    assert!(matches!(half, Err(MmaAtomError::NoAtom(_))), "{half:?}");
    assert!(MmaAtom::amd_int(AmdArch::Rdna4, iu4, 32, true, true).is_ok());
    // signedness is asked for exactly where the instruction has it
    let got = MmaAtom::amd(AmdArch::Rdna4, iu4, 32);
    assert!(matches!(got, Err(MmaAtomError::Signedness(_))), "{got:?}");
    let got = MmaAtom::amd_int(AmdArch::Rdna4, "v_wmma_f32_16x16x16_f16", 32, true, true);
    assert!(matches!(got, Err(MmaAtomError::Signedness(_))), "{got:?}");
}
