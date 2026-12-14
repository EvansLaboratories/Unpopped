// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U111**: the feature facts of the `cuda:` targets, as Baracuda lists them.

use unpopped::artifact::FeatureToken;
use unpopped::capset::{CapKey, CapSource, CapValue, CapabilitySet, cuda_target_features};
use unpopped_vocab::TargetId;

fn set(token: &str) -> Option<CapabilitySet> {
    cuda_target_features(TargetId::parse(token).expect("a well-formed token"))
}

fn names(token: &str) -> Vec<String> {
    set(token)
        .expect("a listed target")
        .entries
        .iter()
        .map(|c| {
            assert_eq!(
                (&c.value, c.source),
                (&CapValue::Bool(true), CapSource::Declared),
                "{token}"
            );
            match &c.key {
                CapKey::Feature(t) => t.0.clone(),
                other => panic!("{token}: {other:?}"),
            }
        })
        .collect()
}

#[test]
fn each_listed_target_has_its_listed_features() {
    let sm80 = ["dp4a", "cp-async", "mbarrier", "mma-sync"];
    let sm90 = [&sm80[..], &["tensormap-copy"]].concat();
    let sm100 = [&sm90[..], &["tile-gather4", "tensormap-swizzle-atomicity"]].concat();
    assert_eq!(names("cuda:sm61"), ["dp4a"]);
    assert_eq!(names("cuda:sm80"), sm80);
    assert_eq!(names("cuda:sm89"), sm80);
    assert_eq!(names("cuda:sm90"), sm90);
    assert_eq!(names("cuda:sm90a"), [&sm90[..], &["wgmma"]].concat());
    assert_eq!(names("cuda:sm100"), sm100);
    assert_eq!(
        names("cuda:sm100a"),
        [&sm100[..], &["tile-scatter4", "tcgen05"]].concat()
    );
}

#[test]
fn an_unlisted_feature_is_unknown_and_an_unlisted_target_has_no_set() {
    let sm100 = set("cuda:sm100").expect("listed");
    assert_eq!(
        sm100.value(&CapKey::Feature(FeatureToken("wgmma".to_string()))),
        CapValue::Unknown
    );
    for token in ["cuda:sm70", "cuda:sm120", "rocm:gfx942"] {
        assert!(set(token).is_none(), "{token}");
    }
}
