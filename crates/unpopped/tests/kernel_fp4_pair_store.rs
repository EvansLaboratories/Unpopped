// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Storing a packed FP4 pair from a kernel** (Triton union row 36): two values are cast to `F4E2M1`, packed, reinterpreted
//! as one `U8` and stored whole, so no byte is shared between threads and the sub-byte `Store` refusal (ROADMAP U9b) does
//! not apply. Run over all 256 pairs of codes. A second kernel reads the bytes back as an `F4E2M1` buffer, so the lane
//! order the pair was written in is the order the IR reads. The expected codes come from the OCP MX values written here.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_vocab::ElementKind::{self, F4E2M1, F32, U8, U32};

const PAIRS: u32 = 256;

/// The value of an `e2m1` code: sign, two exponent bits (bias 1), one mantissa bit.
fn e2m1(code: u32) -> f32 {
    let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(code & 7) as usize];
    if code & 8 == 0 { magnitude } else { -magnitude }
}

fn index(scale: u32, plus: u32) -> ScalarExpr {
    let c = |v: u32| ScalarExpr::ConstInt(i128::from(v), U32);
    let tid = ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let scaled = ScalarExpr::Mul(Box::new(tid), Box::new(c(scale)));
    ScalarExpr::Add(Box::new(scaled), Box::new(c(plus)))
}

fn at(buffer: u32, scale: u32, plus: u32) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index(scale, plus)],
    }
}

fn cast(local: u32, to: ElementKind) -> ScalarExpr {
    let spec = CastSpec {
        to,
        round: RoundMode::NearestEven,
        sat: Saturation::ClampFinite,
    };
    ScalarExpr::Cast(Box::new(ScalarExpr::Local(local)), spec)
}

fn kernel(name: &str, input: ElementKind, output: ElementKind, body: Vec<Stmt>) -> KernelFn {
    let params = vec![
        Param::buffer("in", input, BufferRole::Read, Some(1)),
        Param::buffer("out", output, BufferRole::Write, Some(1)),
    ];
    let locals = vec![LocalDecl::scalar(input), LocalDecl::scalar(input)];
    KernelFn::new(name, F32, params, locals, Block(body))
        .with_launch(LaunchShape::new([PAIRS, 1, 1], [1, 1, 1]))
}

fn load(local: u32, scale: u32, plus: u32) -> Stmt {
    Stmt::Load {
        local,
        place: at(0, scale, plus),
    }
}

/// `out[t] = bitcast<u8>(pack(fp4(in[2t + first]), fp4(in[2t + 1 - first])))`.
fn pack_kernel(first: u32) -> KernelFn {
    let pair = ScalarExpr::Pack(vec![cast(0, F4E2M1), cast(1, F4E2M1)]);
    let store = Stmt::Store {
        place: at(1, 1, 0),
        value: ScalarExpr::Bitcast(Box::new(pair), U8),
    };
    let body = vec![load(0, 2, first), load(1, 2, 1 - first), store];
    kernel("fp4_pack", F32, U8, body)
}

/// `out[2t + j] = f32(in[2t + j])` for an `F4E2M1` input.
fn unpack_kernel() -> KernelFn {
    let store = |j| Stmt::Store {
        place: at(1, 2, j),
        value: cast(j, F32),
    };
    let body = vec![load(0, 2, 0), load(1, 2, 1), store(0), store(1)];
    kernel("fp4_unpack", F4E2M1, F32, body)
}

fn run(k: &KernelFn, input: TypedBuffer, output: TypedBuffer) -> Vec<u8> {
    assert_eq!(check_kernel(k), Ok(()), "{}", k.name);
    let mut args = vec![KernelArg::Buffer(input), KernelArg::Buffer(output)];
    run_launch(k, &mut args).expect("the oracle runs it");
    let KernelArg::Buffer(out) = &args[1] else {
        unreachable!("a buffer")
    };
    out.bytes.clone()
}

/// Element `2p` is code `p & 15` and element `2p + 1` is code `p >> 4`: every pair of codes once.
fn values() -> Vec<f32> {
    (0..PAIRS)
        .flat_map(|p| [e2m1(p & 15), e2m1(p >> 4)])
        .collect()
}

fn packed(first: u32) -> Vec<u8> {
    let input = TypedBuffer::from_f32(&[i64::from(2 * PAIRS)], &values());
    let zeros = vec![0; PAIRS as usize];
    let output = TypedBuffer::new(U8, vec![i64::from(PAIRS)], vec![1], zeros);
    run(&pack_kernel(first), input, output)
}

#[test]
fn every_pair_of_codes_is_stored_as_one_byte_first_element_low() {
    let want: Vec<u8> = (0..=255).collect();
    assert_eq!(packed(0), want);
}

#[test]
fn the_stored_bytes_read_back_as_an_fp4_buffer() {
    let n = i64::from(2 * PAIRS);
    let input = TypedBuffer::new(F4E2M1, vec![n], vec![1], packed(0));
    let output = TypedBuffer::from_f32(&[n], &vec![9.0; 2 * PAIRS as usize]);
    let bytes = run(&unpack_kernel(), input, output);
    let got: Vec<u32> = bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // compared by bits so negative zero stays distinct from zero
    let want: Vec<u32> = values().iter().map(|v| v.to_bits()).collect();
    assert_eq!(got, want);
}

#[test]
fn swapping_the_lanes_gives_different_bytes() {
    let swapped: Vec<u8> = (0..=255u8).map(|b| b.rotate_left(4)).collect();
    assert_eq!(packed(1), swapped);
}

#[test]
fn only_a_pair_into_u8_is_admitted() {
    for (lanes, to) in [(2, ElementKind::I8), (4, ElementKind::U16)] {
        let pack = ScalarExpr::Pack(vec![cast(0, F4E2M1); lanes]);
        let store = Stmt::Store {
            place: at(1, 1, 0),
            value: ScalarExpr::Bitcast(Box::new(pack), to),
        };
        let k = kernel("fp4_other", F32, to, vec![load(0, 1, 0), store]);
        assert!(check_kernel(&k).is_err(), "{lanes} lanes into {to:?}");
    }
}
