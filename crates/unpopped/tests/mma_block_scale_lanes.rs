// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Which lane holds which scale** in the block-scaled `mma.sync` atoms, against the figures of PTX ISA 9.5 section
//! 9.7.16.3 (selectors 0): the threads with `%laneid % 4` of 0 and 1 in quad `q` supply rows `q` and `q + 8` of `SF_A`,
//! a thread of quad `q` supplies column `q` of `SF_B`, and the bytes of the register run in the order of the `k` blocks.
//! The atoms ask threads 2 and 3 to hand over the same `SF_A` as threads 0 and 1.

use unpopped::mma::{ExtraRole, MmaAtom};
use unpopped_vocab::ElementKind::{F8E8M0, F8UE4M3, Fp8E4M3FN};

fn check(atom: &MmaAtom, blocks: u32) {
    let sfa = atom.extra_which(ExtraRole::ScaleA).expect("scaled");
    let sfb = atom.extra_which(ExtraRole::ScaleB).expect("scaled");
    assert_eq!((atom.values(sfa), atom.values(sfb)), (blocks, blocks));
    for lane in 0..32 {
        let (quad, thread) = (lane / 4, lane % 4);
        for byte in 0..blocks {
            let row = quad + 8 * (thread % 2);
            assert_eq!(
                atom.id(sfa, lane, byte),
                Some(row + 16 * byte),
                "{} SF_A lane {lane} byte {byte}",
                atom.name()
            );
            assert_eq!(
                atom.id(sfb, lane, byte),
                Some(byte + blocks * quad),
                "{} SF_B lane {lane} byte {byte}",
                atom.name()
            );
        }
    }
}

#[test]
fn the_scale_lanes_are_those_of_the_ptx_figures() {
    check(
        &MmaAtom::nvidia_m16n8k32_mxf8f6f4_f32(Fp8E4M3FN, Fp8E4M3FN),
        1,
    );
    check(&MmaAtom::nvidia_m16n8k64_mxf4nvf4_f32(F8E8M0, 32), 2);
    check(&MmaAtom::nvidia_m16n8k64_mxf4nvf4_f32(F8E8M0, 16), 4);
    check(&MmaAtom::nvidia_m16n8k64_mxf4nvf4_f32(F8UE4M3, 16), 4);
}
