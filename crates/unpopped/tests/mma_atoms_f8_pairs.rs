// SPDX-License-Identifier: MIT OR Apache-2.0
//! The `kind::f8f6f4` type pairings and the `f16` accumulator (ROADMAP U7 theme 3): `m16n8k32` takes any of the five
//! 8/6/4-bit float types for `A` and for `B`, and `m16n8k16` either fp8 type for each, into `f16` or `f32` (PTX ISA 9.5
//! section 9.7.16.5.14 syntax). The placement is the one table of sections 9.7.16.5.9 and .10 for every type.

#[path = "support/mma_run.rs"]
mod mma_run;

use mma_run::{Table, agrees, fragments, logical, places, ran, reference, run};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind::{
    self, F4E2M1, F6E2M3, F6E3M2, F16, F32, Fp8E4M3FN as E4, Fp8E5M2 as E5,
};

const FIVE: [ElementKind; 5] = [E4, E5, F6E3M2, F6E2M3, F4E2M1];

fn k32(which: usize, lane: u32, i: u32) -> (u32, u32) {
    let (gid, tig) = (lane >> 2, lane % 4);
    match which {
        0 => (gid + 8 * ((i / 4) % 2), 4 * tig + i % 4 + 16 * (i / 8)),
        1 => (4 * tig + i % 4 + 16 * (i / 4), gid),
        _ => (gid + 8 * (i / 2), 2 * tig + i % 2),
    }
}

fn k16(which: usize, lane: u32, i: u32) -> (u32, u32) {
    let (gid, tig) = (lane >> 2, lane % 4);
    match which {
        0 => (gid + 8 * ((i / 4) % 2), 4 * tig + i % 4),
        1 => (4 * tig + i % 4 + 8 * (i / 4), gid),
        _ => (gid + 8 * (i / 2), 2 * tig + i % 2),
    }
}

/// Run `atom` and compare with the triple loop; for an `f16` accumulator `C` goes in as `f16` and the sum is rounded once.
fn runs(atom: &MmaAtom, table: Table) {
    if atom.dtypes().2 == F32 {
        agrees(atom, table);
        return;
    }
    let half = |x: &f64| half::f16::from_f64(*x).to_f64();
    let mut l = logical(atom);
    l.c = l.c.iter().map(half).collect();
    let mut d = reference(atom, &l, |x| x);
    d = d.iter().map(half).collect();
    let want = fragments(table, 2, atom.mnk().0, atom.values(2), &d);
    let got = run(atom, table, &l).unwrap_or_else(|e| panic!("{}: {e:?}", atom.name()));
    assert_eq!(got, want, "{}", atom.name());
}

#[test]
fn every_f8f6f4_pairing_places_and_runs_into_either_accumulator() {
    let mut names = Vec::new();
    for a in FIVE {
        for b in FIVE {
            for acc in [F16, F32] {
                let atom = MmaAtom::nvidia_m16n8k32_f8f6f4(a, b, acc);
                places(&atom, k32, (16, 8, 32), (a, b, acc));
                runs(&atom, k32);
                names.push(atom.name().to_owned());
                if acc == F32 {
                    assert!(ran(atom.name()));
                }
            }
        }
    }
    names.sort();
    names.dedup();
    assert_eq!(names.len(), 50, "each atom has its own name");
}

#[test]
fn the_m16n8k16_fp8_atoms_accumulate_in_f16_too() {
    for a in [E4, E5] {
        for b in [E4, E5] {
            for acc in [F16, F32] {
                let atom = MmaAtom::nvidia_m16n8k16_fp8(a, b, acc);
                places(&atom, k16, (16, 8, 16), (a, b, acc));
                runs(&atom, k16);
            }
        }
    }
}

#[test]
fn the_general_constructors_give_the_named_atoms() {
    assert_eq!(
        MmaAtom::nvidia_m16n8k32_f8f6f4(E4, E5, F32),
        MmaAtom::nvidia_m16n8k32_e4m3_e5m2_f32()
    );
    assert_eq!(
        MmaAtom::nvidia_m16n8k32_f8f6f4(F4E2M1, F4E2M1, F32),
        MmaAtom::nvidia_m16n8k32_e2m1_f32()
    );
    assert_eq!(
        MmaAtom::nvidia_m16n8k16_fp8(E5, E5, F32),
        MmaAtom::nvidia_m16n8k16_e5m2_f32()
    );
}

#[test]
#[should_panic(expected = "e4m3 or e5m2")]
fn m16n8k16_has_no_6_bit_form() {
    let _ = MmaAtom::nvidia_m16n8k16_fp8(F6E3M2, E4, F32);
}
