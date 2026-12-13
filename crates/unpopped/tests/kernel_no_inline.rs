// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`KernelFn::no_inline`**: a code-generation hint carried in the function's text.

use unpopped::kernel::{Block, KernelFn, check_kernel};
use unpopped_vocab::ElementKind::F32;

#[test]
fn the_hint_round_trips_and_is_absent_when_unset() {
    let plain = KernelFn::new("f", F32, vec![], vec![], Block(vec![]));
    let text = serde_json::to_string(&plain).expect("serializes");
    assert!(!text.contains("no_inline"), "{text}");
    let hinted = plain.with_no_inline();
    check_kernel(&hinted).expect("the hint is admitted");
    let text = serde_json::to_string(&hinted).expect("serializes");
    let back: KernelFn = serde_json::from_str(&text).expect("parses");
    assert!(back.no_inline, "{text}");
}
