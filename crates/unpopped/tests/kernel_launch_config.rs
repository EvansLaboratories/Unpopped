// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Launch configuration** (union row CuTe 62): a fallback cluster shape and the dependent-launch opt-in on
//! `LaunchShape`.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{Block, KernelError, KernelFn, check_kernel};
use unpopped_vocab::ElementKind::U32;

fn check(shape: LaunchShape) -> Result<(), KernelError> {
    check_kernel(&KernelFn::new("main", U32, vec![], vec![], Block(vec![])).with_launch(shape))
}

/// Eight by four blocks in clusters of four by two.
fn clustered() -> LaunchShape {
    LaunchShape::new([4, 1, 1], [8, 4, 1]).with_cluster([4, 2, 1])
}

#[test]
fn a_smaller_fallback_cluster_that_tiles_the_grid_checks() {
    for f in [[2, 2, 1], [4, 1, 1], [1, 1, 1]] {
        assert_eq!(check(clustered().with_fallback_cluster(f)), Ok(()), "{f:?}");
    }
}

#[test]
fn a_fallback_cluster_that_cannot_stand_in_is_refused() {
    // the same shape, a larger axis, an axis that does not tile the grid, a zero
    for f in [[4, 2, 1], [8, 1, 1], [3, 1, 1], [0, 1, 1]] {
        let got = check(clustered().with_fallback_cluster(f));
        assert_eq!(got, Err(KernelError::BadLaunch), "{f:?}");
    }
    // nothing to fall back from
    let got = check(LaunchShape::new([4, 1, 1], [8, 4, 1]).with_fallback_cluster([2, 2, 1]));
    assert_eq!(got, Err(KernelError::BadLaunch));
}

#[test]
fn the_dependent_launch_opt_in_is_off_unless_asked_for() {
    assert!(!clustered().dependent_launch);
    let opted = clustered().with_dependent_launch();
    assert!(opted.dependent_launch);
    assert_eq!(check(opted), Ok(()));
}
