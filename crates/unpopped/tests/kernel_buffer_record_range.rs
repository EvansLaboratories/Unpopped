// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A buffer access clamped to a record count** (Mojo 11, the buffer-resource part): a load past the count gives zero
//! and a store past it is dropped, with no trap, and the count is a value the kernel holds (it may be smaller than the
//! buffer). That is already `Stmt::MaskedLoad` with a zero fill and `Stmt::MaskedStore`, under the mask
//! `index < records`; no new statement is needed. These tests pin the claim, each with a control that shows it could
//! fail: the same access with no mask traps past the buffer, and the elements between the count and the buffer's end
//! are not read although they exist.

use unpopped::ir::{BinaryOp, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, Unroll, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap, run_kernel};
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;
const LEN: i64 = 8;
const RECORDS: i64 = 5;

fn ci(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), I32)
}

fn local(l: u32) -> ScalarExpr {
    ScalarExpr::Local(l)
}

fn at(buffer: u32, i: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![i],
    }
}

fn in_range() -> ScalarExpr {
    ScalarExpr::Binary(BinaryOp::CmpLt, Box::new(local(0)), Box::new(local(1)))
}

fn ints(v: &[i32]) -> KernelArg {
    let bytes = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    KernelArg::Buffer(TypedBuffer::new(I32, vec![v.len() as i64], vec![1], bytes))
}

fn read(a: &KernelArg) -> Vec<i32> {
    let KernelArg::Buffer(b) = a else {
        unreachable!("a buffer")
    };
    b.bytes
        .chunks(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Locals: 0 the index, 1 the record count, 2 the value. `out[i] = load(in, i)` for every `i` of the buffer, the load
/// made by `access`.
fn copy_through(access: impl Fn() -> Vec<Stmt>) -> KernelFn {
    let mut body = access();
    body.push(Stmt::Store {
        place: at(1, local(0)),
        value: local(2),
    });
    KernelFn::new(
        "records",
        I32,
        vec![
            Param::buffer("in", I32, BufferRole::Read, Some(1)),
            Param::buffer("out", I32, BufferRole::ReadWrite, Some(1)),
        ],
        vec![
            LocalDecl::scalar(I32),
            LocalDecl::scalar(I32),
            LocalDecl::scalar(I32),
        ],
        Block(vec![
            Stmt::Let {
                local: 1,
                init: ci(RECORDS),
            },
            Stmt::For {
                unroll: Unroll::None,
                local: 0,
                start: ci(0),
                end: ci(LEN),
                step: ci(1),
                body: Block(body),
            },
        ]),
    )
}

fn run(k: &KernelFn, input: &[i32], out: &[i32]) -> Result<Vec<i32>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "well formed");
    let mut args = [ints(input), ints(out)];
    run_kernel(k, &mut args)?;
    Ok(read(&args[1]))
}

#[test]
fn a_load_past_the_record_count_gives_zero_not_the_element() {
    let k = copy_through(|| {
        vec![Stmt::MaskedLoad {
            local: 2,
            place: at(0, local(0)),
            mask: in_range(),
            fill: ci(0),
        }]
    });
    let input: Vec<i32> = (1..=LEN as i32).collect();
    // elements 5..8 exist and are nonzero, yet read as zero: the count, not the buffer, is the limit
    assert_eq!(
        run(&k, &input, &[-1; LEN as usize]),
        Ok(vec![1, 2, 3, 4, 5, 0, 0, 0])
    );
    // control: an unmasked load of the same elements returns them
    let plain = copy_through(|| {
        vec![Stmt::Load {
            local: 2,
            place: at(0, local(0)),
        }]
    });
    assert_eq!(run(&plain, &input, &[-1; LEN as usize]), Ok(input.clone()));
}

#[test]
fn a_store_past_the_record_count_is_dropped() {
    let k = KernelFn::new(
        "records_store",
        I32,
        vec![Param::buffer("out", I32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(I32), LocalDecl::scalar(I32)],
        Block(vec![
            Stmt::Let {
                local: 1,
                init: ci(RECORDS),
            },
            Stmt::For {
                unroll: Unroll::None,
                local: 0,
                start: ci(0),
                end: ci(LEN),
                step: ci(1),
                body: Block(vec![Stmt::MaskedStore {
                    place: at(0, local(0)),
                    value: ci(9),
                    mask: in_range(),
                }]),
            },
        ]),
    );
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = [ints(&[0; LEN as usize])];
    run_kernel(&k, &mut args).expect("runs");
    assert_eq!(read(&args[0]), vec![9, 9, 9, 9, 9, 0, 0, 0]);
}

#[test]
fn a_load_past_the_buffer_itself_traps_without_the_mask() {
    // the control for "no trap": index 8 of an 8-element buffer is outside it
    let k = KernelFn::new(
        "past_the_end",
        I32,
        vec![Param::buffer("in", I32, BufferRole::Read, Some(1))],
        vec![LocalDecl::scalar(I32)],
        Block(vec![Stmt::Load {
            local: 0,
            place: at(0, ci(LEN)),
        }]),
    );
    assert_eq!(check_kernel(&k), Ok(()));
    let mut args = [ints(&[0; LEN as usize])];
    assert!(matches!(
        run_kernel(&k, &mut args),
        Err(KernelTrap::OutOfBounds { .. })
    ));
}
