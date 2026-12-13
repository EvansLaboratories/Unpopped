// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`Stmt::AtomicRmw` `Add` and `Exchange` on `F16` and `Bf16`** (ROADMAP U12b): the checker admits them (and
//! `Max`/`Min`, but no bitwise op), and the launch interpreter rounds each add once to the element, so `2048 + 1` stays `2048` in `F16`
//! (a tie at spacing 2 goes to the even mantissa) and twelve such adds leave 2048.

use unpopped::exec::{LaunchShape, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    AtomicOp, Block, BufferRole, KernelFn, LocalDecl, MemoryOrder, Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::{run_launch, run_launch_devices};
use unpopped_vocab::ElementKind;

const I32: ElementKind = ElementKind::I32;

fn cell(buffer: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(0, I32)],
    }
}

/// Every thread of 4 x 3 loads `inp[0]` and applies `op` of it to `acc[0]`.
fn kernel(t: ElementKind, op: AtomicOp) -> KernelFn {
    let body = vec![
        Stmt::Load {
            local: 0,
            place: cell(0),
        },
        Stmt::AtomicRmw {
            op,
            place: cell(1),
            value: ScalarExpr::Local(0),
            old: None,
            order: MemoryOrder::Relaxed,
            scope: Scope::Device,
        },
    ];
    let params = vec![
        Param::buffer("inp", t, BufferRole::Read, Some(1)),
        Param::buffer("acc", t, BufferRole::ReadWrite, Some(1)),
    ];
    KernelFn::new(
        "half_atomic",
        ElementKind::F32,
        params,
        vec![LocalDecl::scalar(t)],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [3, 1, 1]))
}

fn run(t: ElementKind, op: AtomicOp, inp: u16, acc: u16) -> u16 {
    let k = kernel(t, op);
    assert_eq!(check_kernel(&k), Ok(()), "{t:?} {op:?}");
    let one = |bits: u16| {
        KernelArg::Buffer(TypedBuffer::new(
            t,
            vec![1],
            vec![1],
            bits.to_le_bytes().to_vec(),
        ))
    };
    let mut args = vec![one(inp), one(acc)];
    run_launch(&k, &mut args).unwrap();
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!()
    };
    u16::from_le_bytes(b.bytes[..2].try_into().unwrap())
}

#[test]
fn twelve_adds_of_one_to_a_tie_each_round_to_even_and_leave_it() {
    // F16: 2048 is 0x6800, 1.0 is 0x3C00; Bf16: 256 is 0x4380, 1.0 is 0x3F80
    assert_eq!(run(ElementKind::F16, AtomicOp::Add, 0x3C00, 0x6800), 0x6800);
    assert_eq!(
        run(ElementKind::Bf16, AtomicOp::Add, 0x3F80, 0x4380),
        0x4380
    );
}

#[test]
fn twelve_exact_adds_sum_and_an_exchange_takes_the_operand() {
    // 12 * 0.5 = 6.0 (F16 0x4600, Bf16 0x40C0); the exchange leaves the operand's bits, a NaN payload included
    assert_eq!(run(ElementKind::F16, AtomicOp::Add, 0x3800, 0), 0x4600);
    assert_eq!(run(ElementKind::Bf16, AtomicOp::Add, 0x3F00, 0), 0x40C0);
    assert_eq!(
        run(ElementKind::F16, AtomicOp::Exchange, 0x7E55, 0x3C00),
        0x7E55
    );
    assert_eq!(
        run(ElementKind::Bf16, AtomicOp::Exchange, 0x7FC5, 0x3F80),
        0x7FC5
    );
}

#[test]
fn max_and_min_on_a_16_bit_float_compare_values_and_keep_a_nan() {
    // operand against start: 1.0 beats 0, 0.5 is below 1.0, and a NaN operand is kept with its payload
    let f16 = ElementKind::F16;
    assert_eq!(run(f16, AtomicOp::Max, 0x3C00, 0), 0x3C00);
    assert_eq!(run(f16, AtomicOp::Min, 0x3800, 0x3C00), 0x3800);
    assert_eq!(run(f16, AtomicOp::Max, 0x7E55, 0x3C00), 0x7E55);
    // -1.0 is below +1.0 although its pattern is the larger integer
    assert_eq!(
        run(ElementKind::Bf16, AtomicOp::Max, 0xBF80, 0x3F80),
        0x3F80
    );
    for t in [f16, ElementKind::Bf16] {
        assert!(check_kernel(&kernel(t, AtomicOp::And)).is_err(), "{t:?}");
    }
}

/// The two-lane `Add` (ROADMAP U12b): every thread adds `(inp[0], inp[1])` to the pair at `acc[at]` and, if `keep`, stores
/// the old pair to `acc[2..4]`.
fn pair_kernel(t: ElementKind, op: AtomicOp, at: i64, keep: bool) -> KernelFn {
    let place = |buffer, i| Place::Logical {
        buffer,
        coords: vec![ScalarExpr::ConstInt(i, I32)],
    };
    let mut body = vec![
        Stmt::Load {
            local: 0,
            place: place(0, 0),
        },
        Stmt::AtomicRmw {
            op,
            place: place(1, i128::from(at)),
            value: ScalarExpr::Local(0),
            old: keep.then_some(1),
            order: MemoryOrder::Relaxed,
            scope: Scope::Device,
        },
    ];
    if keep {
        body.push(Stmt::Store {
            place: place(1, 2),
            value: ScalarExpr::Local(1),
        });
    }
    let params = vec![
        Param::buffer("inp", t, BufferRole::Read, Some(1)),
        Param::buffer("acc", t, BufferRole::ReadWrite, Some(1)),
    ];
    KernelFn::new(
        "half_pair_atomic",
        ElementKind::F32,
        params,
        vec![LocalDecl::packed(t, 2), LocalDecl::packed(t, 2)],
        Block(body),
    )
}

fn run_pair(
    k: &KernelFn,
    t: ElementKind,
    inp: [u16; 2],
    acc: [u16; 4],
) -> Result<[u16; 4], KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()), "{t:?}");
    let bytes = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let buf =
        |v: &[u16]| KernelArg::Buffer(TypedBuffer::new(t, vec![v.len() as i64], vec![1], bytes(v)));
    let mut args = vec![buf(&inp), buf(&acc)];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(b) = &args[1] else {
        unreachable!()
    };
    Ok(std::array::from_fn(|i| {
        u16::from_le_bytes(b.bytes[2 * i..2 * i + 2].try_into().unwrap())
    }))
}

#[test]
fn a_two_lane_add_rounds_each_lane_alone_and_returns_the_old_pair() {
    // one thread: lane 0 is 2048 + 1 (stays 2048, a tie to even), lane 1 is 0 + 0.5
    let t = ElementKind::F16;
    let k =
        pair_kernel(t, AtomicOp::Add, 0, true).with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert_eq!(
        run_pair(&k, t, [0x3C00, 0x3800], [0x6800, 0, 7, 7]),
        Ok([0x6800, 0x3800, 0x6800, 0]),
    );
    // twelve threads: lane 1 sums to 6.0 exactly, lane 0 stays at the tie; Bf16 likewise (256, 1.0, 0.5, 6.0)
    for (t, one, half, big, six) in [
        (ElementKind::F16, 0x3C00, 0x3800, 0x6800, 0x4600),
        (ElementKind::Bf16, 0x3F80, 0x3F00, 0x4380, 0x40C0),
    ] {
        let k = pair_kernel(t, AtomicOp::Add, 0, false)
            .with_launch(LaunchShape::new([4, 1, 1], [3, 1, 1]));
        assert_eq!(
            run_pair(&k, t, [one, half], [big, 0, 0, 0]),
            Ok([big, six, 0, 0]),
            "{t:?}"
        );
    }
}

#[test]
fn a_two_lane_add_is_aligned_to_its_pair_and_stays_inside_the_buffer() {
    let t = ElementKind::F16;
    let at = |i| {
        let k = pair_kernel(t, AtomicOp::Add, i, false)
            .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        run_pair(&k, t, [0x3C00, 0x3C00], [0; 4])
    };
    assert_eq!(at(2), Ok([0, 0, 0x3C00, 0x3C00]), "the control");
    assert_eq!(at(1), Err(KernelTrap::UnalignedVectorAccess { lanes: 2 }));
    assert!(matches!(at(4), Err(KernelTrap::OutOfBounds { .. })));
}

#[test]
fn a_two_lane_atomic_is_an_add_only() {
    for op in [AtomicOp::Exchange, AtomicOp::Max] {
        let k = pair_kernel(ElementKind::F16, op, 0, false)
            .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]));
        assert!(check_kernel(&k).is_err(), "{op:?}");
    }
}

/// `multimem.red` of a pair (ROADMAP U12b): one thread on each of two devices adds its own `inp` pair into the pair at
/// `acc[at]` of every device.
fn red_pair(t: ElementKind, at: i64, inp: [[u16; 2]; 2]) -> Result<Vec<[u16; 4]>, KernelTrap> {
    let mut k = pair_kernel(t, AtomicOp::Add, at, false)
        .with_launch(LaunchShape::new([1, 1, 1], [1, 1, 1]).with_devices(2));
    let Stmt::AtomicRmw {
        place,
        order,
        scope,
        ..
    } = &mut k.body.0[1]
    else {
        unreachable!("the pair kernel's atomic")
    };
    let Place::Logical { buffer, coords } = place.clone() else {
        unreachable!("a buffer element")
    };
    *place = Place::Multicast { buffer, coords };
    (*order, *scope) = (MemoryOrder::Release, Scope::System);
    assert_eq!(check_kernel(&k), Ok(()), "{t:?}");
    let bytes = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let buf =
        |v: &[u16]| KernelArg::Buffer(TypedBuffer::new(t, vec![v.len() as i64], vec![1], bytes(v)));
    let mut devices: Vec<_> = inp.iter().map(|i| vec![buf(i), buf(&[0; 4])]).collect();
    run_launch_devices(&k, &mut devices)?;
    Ok(devices
        .iter()
        .map(|d| {
            let KernelArg::Buffer(b) = &d[1] else {
                unreachable!("a buffer")
            };
            std::array::from_fn(|i| u16::from_le_bytes([b.bytes[2 * i], b.bytes[2 * i + 1]]))
        })
        .collect())
}

#[test]
fn a_multicast_two_lane_add_combines_each_lane_into_every_device() {
    // lane 0: 1.0 + 2.0 = 3.0; lane 1: 0.5 + 0.5 = 1.0; the pair at acc[2..4], acc[0..2] untouched
    for (t, one, two, three, half) in [
        (ElementKind::F16, 0x3C00, 0x4000, 0x4200, 0x3800),
        (ElementKind::Bf16, 0x3F80, 0x4000, 0x4040, 0x3F00),
    ] {
        let want = [0, 0, three, one];
        assert_eq!(
            red_pair(t, 2, [[one, half], [two, half]]),
            Ok(vec![want; 2]),
            "{t:?}"
        );
    }
}

#[test]
fn a_multicast_two_lane_add_is_aligned_to_its_pair_and_stays_inside_the_buffer() {
    let t = ElementKind::F16;
    let one = [[0x3C00; 2]; 2];
    assert_eq!(
        red_pair(t, 1, one),
        Err(KernelTrap::UnalignedVectorAccess { lanes: 2 })
    );
    assert!(matches!(
        red_pair(t, 4, one),
        Err(KernelTrap::OutOfBounds { .. })
    ));
}
