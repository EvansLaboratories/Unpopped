// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::MatrixLoad` in the launch interpreter** (ROADMAP U8b, `docs/options-u8-copy-atoms.md` S2): `ldmatrix`'s lane
//! distribution of 1, 2 or 4 8 x 8 tiles of 16-bit elements, plain and transposed, written in the test as `(row, col)`
//! formulas from the PTX ISA's description, independent of the oracle's. The checker's refusals and the race a missing
//! barrier makes each have a program that raises them and a control that does not.

use unpopped::exec::{AllocDecl, Extent, LaunchShape, MemorySpace};
use unpopped::kernel::{KernelError, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;

#[path = "support/matrix_load.rs"]
mod matrix_load;
use matrix_load::{
    H8, H16, matrix_b8_expected, matrix_b8_input, matrix_expected, matrix_input,
    matrix_load_b8_kernel, matrix_load_kernel, matrix_load_s4_kernel, matrix_s4_expected,
    matrix_s4_input,
};

fn buf(v: &[u16]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(
        H16,
        vec![v.len() as i64],
        vec![1],
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    ))
}

fn run(count: u32, trans: bool, barrier: bool) -> Result<Vec<u16>, KernelTrap> {
    let k = matrix_load_kernel(count, trans, barrier);
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = [buf(&matrix_input(count)), buf(&[0; 32 * 8])];
    run_launch(&k, &mut args)?;
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!("a buffer")
    };
    Ok(b.bytes
        .chunks(2)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

#[test]
fn every_lane_receives_the_element_ptx_says() {
    for count in [1, 2, 4] {
        for trans in [false, true] {
            assert_eq!(
                run(count, trans, true).expect("the oracle runs it"),
                matrix_expected(count, trans),
                "count {count}, trans {trans}"
            );
        }
    }
}

#[test]
fn the_transpose_is_not_the_identity() {
    // otherwise a `trans` that does nothing would pass
    assert_ne!(matrix_expected(4, true), matrix_expected(4, false));
}

#[test]
fn lanes_that_supply_no_row_are_not_read() {
    // count 1 allocates 64 elements; lanes 8..32 name addresses 64.. which are out of bounds and must not be evaluated
    let k = matrix_load_kernel(1, false, true);
    assert_eq!(k.allocs[0].extent, Extent::Static(64));
    assert!(run(1, false, true).is_ok());
}

#[test]
fn reading_a_row_another_lane_has_not_synchronized_is_a_data_race() {
    assert!(matches!(
        run(4, false, false),
        Err(KernelTrap::DataRace | KernelTrap::UninitializedShared { .. })
    ));
}

#[test]
fn the_checker_refuses_what_a_warp_load_cannot_be() {
    let refused = |k| {
        matches!(
            check_kernel(&k),
            Err(KernelError::MatrixLoadUnsupported { .. })
        )
    };
    let mut subgroup16 = matrix_load_kernel(4, false, true);
    subgroup16.launch = Some(LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(16, 16));
    let mut bad_dst = matrix_load_kernel(4, false, true);
    bad_dst.allocs[1] = AllocDecl::new("frag", MemorySpace::Private, H16, Extent::Static(7));
    let mut shared_dst = matrix_load_kernel(4, false, true);
    shared_dst.allocs[1] = AllocDecl::new("frag", MemorySpace::Shared, H16, Extent::Static(8));
    let mut wide = matrix_load_kernel(4, false, true);
    wide.allocs[0] = AllocDecl::new(
        "tiles",
        MemorySpace::Shared,
        unpopped_vocab::ElementKind::U32,
        Extent::Static(256),
    );
    for (what, k) in [
        ("subgroup", subgroup16),
        ("dst length", bad_dst),
        ("dst space", shared_dst),
    ] {
        assert!(refused(k), "{what}");
    }
    // the control
    assert_eq!(check_kernel(&matrix_load_kernel(4, true, true)), Ok(()));
    // a wider element is a type error elsewhere (the staging store) or a refusal here; it must not check
    assert!(check_kernel(&wide).is_err());
}

fn buf8(v: &[u8]) -> KernelArg {
    KernelArg::Buffer(TypedBuffer::new(
        H8,
        vec![v.len() as i64],
        vec![1],
        v.to_vec(),
    ))
}

#[test]
fn every_8_bit_cell_is_where_the_ptx_figure_puts_it() {
    for count in [1, 2] {
        let k = matrix_load_b8_kernel(count);
        assert_eq!(check_kernel(&k), Ok(()));
        let mut args = [buf8(&matrix_b8_input(count)), buf8(&vec![0; 32 * 16])];
        run_launch(&k, &mut args).expect("the oracle runs it");
        let KernelArg::Buffer(b) = &args[1] else {
            unreachable!("a buffer")
        };
        assert_eq!(b.bytes, matrix_b8_expected(count), "count {count}");
    }
}

#[test]
fn an_8_bit_matrix_without_trans_is_refused() {
    let mut k = matrix_load_b8_kernel(1);
    let Stmt::MatrixLoad { trans, .. } = &mut k.body.0[2] else {
        panic!("the matrix statement")
    };
    *trans = false;
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::MatrixLoadUnsupported { what }) if what.contains("without trans")
    ));
    let mut four = matrix_load_b8_kernel(2);
    let Stmt::MatrixLoad { count, .. } = &mut four.body.0[2] else {
        panic!("the load")
    };
    *count = 4;
    assert!(matches!(
        check_kernel(&four),
        Err(KernelError::MatrixLoadUnsupported { what }) if what.contains("4 tiles")
    ));
}

fn s4_args(count: u32) -> Vec<KernelArg> {
    let data = matrix_s4_input(count);
    vec![
        KernelArg::Buffer(TypedBuffer::from_sub_byte(
            unpopped_vocab::ElementKind::I4,
            &[data.len() as i64],
            &data,
        )),
        KernelArg::Buffer(TypedBuffer::new(
            unpopped_vocab::ElementKind::I8,
            vec![32 * 16],
            vec![1],
            vec![0; 32 * 16],
        )),
    ]
}

#[test]
fn s4_elements_arrive_sign_extended_where_the_ptx_figure_puts_them() {
    for count in [1, 2, 4] {
        let k = matrix_load_s4_kernel(count);
        check_kernel(&k).expect("the s8.s4 form is well formed");
        let mut args = s4_args(count);
        run_launch(&k, &mut args).expect("runs");
        let KernelArg::Buffer(b) = &args[1] else {
            panic!("a buffer");
        };
        assert_eq!(b.bytes, matrix_s4_expected(count), "count {count}");
    }
}

#[test]
fn the_s4_form_takes_no_trans_and_an_i8_fragment_of_four_per_tile() {
    let refused = |k: &unpopped::kernel::KernelFn| match check_kernel(k) {
        Err(KernelError::MatrixLoadUnsupported { what }) => what,
        other => panic!("not refused: {other:?}"),
    };
    let mut trans = matrix_load_s4_kernel(1);
    for s in &mut trans.body.0 {
        if let Stmt::MatrixLoad { trans, .. } = s {
            *trans = true;
        }
    }
    assert!(refused(&trans).contains("4-bit matrix with trans"));
    let mut long = matrix_load_s4_kernel(1);
    long.allocs[1].extent = Extent::Static(8);
    assert!(refused(&long).contains("length"));
    let mut unsigned = matrix_load_s4_kernel(1);
    unsigned.allocs[1].elem = unpopped_vocab::ElementKind::U8;
    assert!(refused(&unsigned).contains("element type"));
}
