// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `U64` literal above `i64::MAX` survives serde (ROADMAP U1).

use unpopped::ir::ScalarExpr;
use unpopped_vocab::ElementKind::U64;

#[test]
fn serde_keeps_the_largest_u64_literal() {
    let e = ScalarExpr::ConstInt(i128::from(u64::MAX), U64);
    let text = serde_json::to_string(&e).expect("serializes");
    assert!(text.contains("18446744073709551615"), "{text}");
    assert_eq!(
        serde_json::from_str::<ScalarExpr>(&text).expect("parses"),
        e
    );
}
