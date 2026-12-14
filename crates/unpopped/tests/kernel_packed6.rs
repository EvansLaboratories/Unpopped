// SPDX-License-Identifier: MIT OR Apache-2.0
//! **The packed 6-bit buffer layout** (CUDA 61): element `i` is bits `6 i .. 6 i + 6` of the byte stream. The expected
//! bits are placed one at a time here; a kernel then takes the codes out of the stream and packs them back.

use unpopped::exec::{ExecId, LaunchShape};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{Block, BufferRole, KernelFn, LocalDecl, Param, Place, Stmt, check_kernel};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::packed6;
use unpopped_vocab::ElementKind::{U8, U32};

const GROUPS: usize = 16;

/// All 64 codes, in an order where neighbours differ in both halves.
fn codes() -> Vec<u8> {
    (0..64u32).map(|i| ((i * 37 + 11) % 64) as u8).collect()
}

/// The stream built bit by bit, least significant first.
fn by_bits(codes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; (codes.len() * 6).div_ceil(8)];
    for (i, &code) in codes.iter().enumerate() {
        for b in 0..6 {
            let at = i * 6 + b;
            out[at / 8] |= ((code >> b) & 1) << (at % 8);
        }
    }
    out
}

#[test]
fn the_stream_is_elements_end_to_end_least_significant_bit_first() {
    let all = codes();
    for n in [0, 1, 2, 3, 4, 5, 17, 64] {
        let stream = packed6::pack(&all[..n]);
        assert_eq!(stream, by_bits(&all[..n]), "{n}");
        assert_eq!(stream.len(), packed6::packed_len(n));
        assert_eq!(packed6::unpack(&stream, n).as_deref(), Some(&all[..n]));
    }
    assert_eq!(packed6::unpack(&[0, 0], 3), None);
    // the two bits above a code are not part of it
    assert_eq!(packed6::pack(&[0xC1]), vec![1]);
}

fn cu(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(v.into(), U32)
}

fn group_of_thread() -> ScalarExpr {
    ScalarExpr::Cast(
        Box::new(ScalarExpr::Exec(ExecId::ThreadIdx(0))),
        CastSpec {
            to: U32,
            round: RoundMode::NearestEven,
            sat: Saturation::Wrap,
        },
    )
}

/// `buffer[group * width + k]` for the thread's group.
fn at(buffer: u32, width: u32, k: u32) -> Place {
    let base = ScalarExpr::Mul(Box::new(group_of_thread()), Box::new(cu(width)));
    Place::Logical {
        buffer,
        coords: vec![ScalarExpr::Add(Box::new(base), Box::new(cu(k)))],
    }
}

/// Load the group, store its four codes, then store the three bytes packed from them again.
fn body() -> Vec<Stmt> {
    let mut body: Vec<Stmt> = (0..3)
        .map(|k| Stmt::Load {
            local: k,
            place: at(0, 3, k),
        })
        .collect();
    body.push(Stmt::Let {
        local: 3,
        init: packed6::group([0, 1, 2].map(ScalarExpr::Local)),
    });
    let code = |k| packed6::element(ScalarExpr::Local(3), cu(k));
    for k in 0..4 {
        let byte = ScalarExpr::Cast(
            Box::new(code(k)),
            CastSpec {
                to: U8,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        );
        body.push(Stmt::Store {
            place: at(1, 4, k),
            value: byte,
        });
    }
    let word = packed6::word([0, 1, 2, 3].map(code));
    for j in 0..3 {
        body.push(Stmt::Store {
            place: at(2, 3, j),
            value: packed6::byte(word.clone(), j),
        });
    }
    body
}

/// Thread `g` owns group `g`: three bytes in, four codes and three re-packed bytes out.
fn kernel() -> KernelFn {
    let body = body();
    let mut locals = vec![LocalDecl::scalar(U8); 3];
    locals.push(LocalDecl::scalar(U32));
    KernelFn::new(
        "packed6",
        U32,
        vec![
            Param::buffer("stream", U8, BufferRole::Read, Some(1)),
            Param::buffer("codes", U8, BufferRole::Write, Some(1)),
            Param::buffer("again", U8, BufferRole::Write, Some(1)),
        ],
        locals,
        Block(body),
    )
    .with_launch(LaunchShape::new([GROUPS as u32, 1, 1], [1, 1, 1]))
}

#[test]
fn a_kernel_reads_the_codes_out_of_the_stream_and_packs_them_back() {
    let k = kernel();
    check_kernel(&k).expect("legal");
    let all = codes();
    let stream = by_bits(&all);
    let bytes = |v: Vec<u8>, n: usize| TypedBuffer::new(U8, vec![n as i64], vec![1], v);
    let mut args = [
        KernelArg::Buffer(bytes(stream.clone(), GROUPS * 3)),
        KernelArg::Buffer(bytes(vec![0; GROUPS * 4], GROUPS * 4)),
        KernelArg::Buffer(bytes(vec![0; GROUPS * 3], GROUPS * 3)),
    ];
    run_launch(&k, &mut args).expect("runs");
    let got = |i: usize| match &args[i] {
        KernelArg::Buffer(b) => b.raw_bytes().to_vec(),
        _ => unreachable!("a buffer"),
    };
    assert_eq!(got(1), all);
    assert_eq!(got(2), stream);
}
