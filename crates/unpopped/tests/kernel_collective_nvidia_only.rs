// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`match_all` and the wide ballot** (union rows Slang 21 and the vote part of CUDA 29, CuTe 50, Mojo 22):
//! `CollectiveKind::MatchAll` and `VoteKind::BallotWord`. Only an NVIDIA emitter lowers them, so these tests pin the
//! two things `unpopped` itself owes: the checker's shape rules, and the reference interpreter refusing them by name.
//! The forms the interpreter does run (`MatchAny`, `Ballot`) are the controls in the same kernel shape.

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    Block, BufferRole, CollectiveKind, KernelError, KernelFn, LocalDecl, Param, Place, Stmt,
    VoteKind, check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch_with_subgroup;
use unpopped_vocab::ElementKind;

const U32: ElementKind = ElementKind::U32;
const N: u32 = 8;

/// `r = <kind>(ThreadIdx.x); out[ThreadIdx.x] = r` over an 8-thread block.
fn kernel(kind: CollectiveKind, scope: Scope, value_ty: ElementKind) -> KernelFn {
    let tid = || ScalarExpr::Exec(ExecId::ThreadIdx(0));
    let init = match value_ty {
        ElementKind::F16 => ScalarExpr::Cast(
            Box::new(tid()),
            CastSpec {
                to: ElementKind::F16,
                round: RoundMode::NearestEven,
                sat: Saturation::Wrap,
            },
        ),
        _ => tid(),
    };
    let body = vec![
        Stmt::Let { local: 0, init },
        Stmt::Collective {
            kind,
            value: ScalarExpr::Local(0),
            result: 1,
            scope,
        },
        Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![tid()],
            },
            value: ScalarExpr::Local(1),
        },
    ];
    KernelFn::new(
        "nv",
        U32,
        vec![Param::buffer("out", U32, BufferRole::ReadWrite, Some(1))],
        vec![LocalDecl::scalar(value_ty), LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([N, 1, 1], [1, 1, 1]).with_subgroup(1, 32))
}

fn run(k: &KernelFn) -> Result<(), KernelTrap> {
    let buf = TypedBuffer::new(U32, vec![i64::from(N)], vec![1], vec![0u8; 4 * N as usize]);
    run_launch_with_subgroup(k, &mut [KernelArg::Buffer(buf)], Some(4))
}

fn new_forms() -> [(CollectiveKind, &'static str); 3] {
    [
        (CollectiveKind::MatchAll, "CollectiveKind::MatchAll"),
        (
            CollectiveKind::Vote(VoteKind::BallotWord(0)),
            "VoteKind::BallotWord",
        ),
        (
            CollectiveKind::Vote(VoteKind::BallotWord(3)),
            "VoteKind::BallotWord",
        ),
    ]
}

#[test]
fn the_new_forms_check_over_a_subgroup_and_not_over_a_block() {
    for (kind, name) in new_forms() {
        let ok = kernel(kind.clone(), Scope::Subgroup, U32);
        assert_eq!(check_kernel(&ok), Ok(()), "{name}");
        let block = kernel(kind, Scope::Block, U32);
        assert!(
            matches!(
                check_kernel(&block),
                Err(KernelError::CollectiveUnsupported { .. })
            ),
            "{name} over a Block"
        );
    }
}

#[test]
fn a_wide_ballot_has_four_words() {
    let k = kernel(
        CollectiveKind::Vote(VoteKind::BallotWord(4)),
        Scope::Subgroup,
        U32,
    );
    assert!(matches!(
        check_kernel(&k),
        Err(KernelError::CollectiveUnsupported { what }) if what.contains("four words")
    ));
}

#[test]
fn the_new_forms_take_no_half_value() {
    for (kind, name) in new_forms() {
        let k = kernel(kind, Scope::Subgroup, ElementKind::F16);
        assert!(
            matches!(
                check_kernel(&k),
                Err(KernelError::CollectiveUnsupported { what }) if what.contains("half-precision")
            ),
            "{name}"
        );
    }
}

#[test]
fn the_reference_interpreter_refuses_them_by_name() {
    for (kind, name) in new_forms() {
        let refused = run(&kernel(kind, Scope::Subgroup, U32));
        assert!(
            matches!(refused, Err(KernelTrap::Unsupported(what)) if what.contains(name)),
            "{name}: {refused:?}"
        );
    }
    // controls: the same kernel with the narrow forms runs
    for kind in [
        CollectiveKind::MatchAny,
        CollectiveKind::Vote(VoteKind::Ballot),
    ] {
        assert_eq!(run(&kernel(kind, Scope::Subgroup, U32)), Ok(()));
    }
}
