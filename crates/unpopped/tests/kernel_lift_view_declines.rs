// SPDX-License-Identifier: MIT OR Apache-2.0
//! A lift declines an input view that logical coordinates cannot say: a strided layout, a change of rank.

use unpopped::ir::{OpDef, View, input};
use unpopped::kernel_lift::{LiftDecline, lift_elementwise_opdef};
use unpopped_vocab::ElementKind::F32;

#[test]
fn a_strided_layout_or_rank_changing_reshape_view_is_declined() {
    let lift = |view| {
        let op = OpDef::elementwise("copy", 1, &[F32, F32], input(0)).with_views(vec![view]);
        lift_elementwise_opdef(&op, F32, 1)
    };
    for view in [
        View::Layout {
            shape: vec![4],
            stride: vec![2],
        },
        View::Reshape { producer_rank: 2 },
    ] {
        assert!(
            matches!(lift(view.clone()), Err(LiftDecline::UnsupportedForm(_))),
            "{view:?}"
        );
    }
    lift(View::Reshape { producer_rank: 1 }).expect("a same-rank reshape reads as identity");
}
