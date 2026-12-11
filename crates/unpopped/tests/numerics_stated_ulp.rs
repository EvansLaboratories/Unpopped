// SPDX-License-Identifier: MIT OR Apache-2.0
//! A stated accuracy bound on a node (ROADMAP U91, `Numerics::max_ulp`): stored on the node and round-tripped, never summed
//! into `ulp_bound`, and declined by lowering unless the operation meets it by definition.

use core::num::NonZeroU32;

use unpopped::backend::{Lowering, Spelling, lower_expr};
use unpopped::contract::{AccuracyKey, ulp_bound};
use unpopped::ir::{Numerics, QualOp, ScalarExpr, UnaryOp, input};
use unpopped_vocab::ArchSku;

fn stated(approx: bool) -> Numerics {
    Numerics {
        approx,
        max_ulp: NonZeroU32::new(4),
        ..Numerics::default()
    }
}

fn exp2(n: Numerics) -> ScalarExpr {
    let inner = ScalarExpr::Unary(UnaryOp::Exp2, Box::new(input(0).0));
    ScalarExpr::Qualified(Box::new(inner), n)
}

fn sum(n: Numerics) -> ScalarExpr {
    ScalarExpr::Qualified(Box::new((input(0) + input(1)).0), n)
}

fn lowered(e: &ScalarExpr) -> Spelling {
    let leaf = |_: u8| Ok(Spelling::Spelled("x".to_string()));
    let un = |_o, x: String| Ok(Spelling::Spelled(x));
    let bin = |_o, a: String, b: String| Ok(Spelling::Spelled(format!("{a}{b}")));
    let q = |_: QualOp, _: Vec<String>, _: Numerics| Ok(Spelling::Spelled("q".to_string()));
    let lo = Lowering::builder(&leaf, &un, &bin).qualified(&q).build();
    lower_expr(e, &lo).unwrap()
}

#[test]
fn the_bound_round_trips_and_a_document_without_it_loads_with_none() {
    let n = stated(false);
    let text = serde_json::to_string(&n).unwrap();
    assert_eq!(serde_json::from_str::<Numerics>(&text).unwrap(), n);
    let plain = serde_json::to_value(Numerics::default()).unwrap();
    assert!(plain.get("max_ulp").is_none(), "{plain}");
    let old = serde_json::json!({"round": "NearestEven", "ftz": false, "approx": false});
    assert_eq!(
        serde_json::from_value::<Numerics>(old).unwrap(),
        Numerics::default()
    );
}

#[test]
fn a_body_holding_a_stated_bound_has_no_summed_bound() {
    let key = AccuracyKey::for_target(ArchSku::Sm89.into());
    assert!(ulp_bound(&exp2(stated(false)), &key).is_infinite());
    let nested = ScalarExpr::Add(Box::new(input(0).0), Box::new(sum(stated(false))));
    assert!(ulp_bound(&nested, &key).is_infinite());
    // control: the same nodes without the bound are rated
    assert!(ulp_bound(&exp2(Numerics::default()), &key).is_finite());
}

#[test]
fn lowering_declines_a_bound_it_is_not_known_to_meet() {
    for e in [exp2(stated(false)), exp2(stated(true)), sum(stated(true))] {
        let got = lowered(&e);
        assert!(
            format!("{got:?}").contains("accuracy bound"),
            "{e:?}: {got:?}"
        );
    }
    // controls: a correctly rounded operation meets it, and the unbounded node reaches the seam
    for e in [sum(stated(false)), exp2(Numerics::default())] {
        assert!(matches!(lowered(&e), Spelling::Spelled(_)), "{e:?}");
    }
}
