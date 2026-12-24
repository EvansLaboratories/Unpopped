// SPDX-License-Identifier: MIT OR Apache-2.0
//! In a 2-D or 3-D dispatch an elementwise lift accepts the store index only when it is seen to be the work-item's linear position:
//! the linear id, `id0 * extent1 + id1` with the range's own second extent, or the whole id. Each refusal sits beside an accepted
//! control.

use unpopped::lift::LiftError;
use unpopped_convert::{Frontend, lift_elementwise};
use unpopped_vocab::ElementKind;

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const SYCL: Frontend = Frontend::new("sycl", "parallel_for", &[], "out", "in", parse);

fn lift(src: &str) -> Result<(), LiftError> {
    lift_elementwise(&SYCL, src, "k", &[ElementKind::F32]).map(|_| ())
}

fn kernel(range: &str, param: &str, body: &str) -> String {
    format!("q.parallel_for({range}, [=]({param}) {{ {body} }});")
}

fn two_d(body: &str) -> String {
    kernel("sycl::range<2>(R, C)", "sycl::id<2> id", body)
}

fn assert_lifts(src: &str) {
    assert_eq!(lift(src), Ok(()), "{src}");
}

fn assert_declines(src: &str, by: &str) {
    let r = lift(src);
    assert!(
        matches!(&r, Err(LiftError::Unrecognized(m)) if m.contains(by)),
        "{src}: {r:?}"
    );
}

const NOT_LINEAR: &str = "linear position";

#[test]
fn the_row_major_index_with_the_ranges_own_extent_lifts() {
    for body in [
        "size_t i = id[0] * C + id[1]; out[i] = in0[i];",
        "size_t i = id[1] + C * id[0]; out[i] = in0[i];",
        "size_t i = id.get(0) * C + id.get(1); out[i] = in0[i];",
        "size_t y = id[0]; size_t x = id[1]; out[y * C + x] = in0[y * C + x];",
        "size_t w = C; size_t i = id[0] * w + id[1]; out[i] = in0[i];",
        "size_t i = id[0] * id.get_range(1) + id[1]; out[i] = in0[i];",
    ] {
        assert_lifts(&two_d(body));
    }
    assert_lifts(&kernel(
        "r",
        "auto id",
        "size_t i = id[0] * r[1] + id[1]; out[i] = in0[i];",
    ));
    let declared = format!(
        "sycl::range<2> r{{R, C}}; {}",
        kernel(
            "r",
            "auto id",
            "size_t i = id[0] * C + id[1]; out[i] = in0[i];"
        )
    );
    assert_lifts(&declared);
    assert_lifts(&kernel(
        "sycl::nd_range<2>(sycl::range<2>(R, C), sycl::range<2>(8, W))",
        "sycl::nd_item<2> it",
        "size_t i = it.get_global_id(0) * C + it.get_global_id(1); out[i] = in0[i];",
    ));
}

#[test]
fn the_linear_id_and_the_whole_id_lift() {
    assert_lifts(&kernel(
        "sycl::range<2>(R, C)",
        "sycl::item<2> it",
        "size_t i = it.get_linear_id(); out[i] = in0[i];",
    ));
    assert_lifts(&kernel(
        "sycl::range<3>(A, B, C)",
        "sycl::item<3> it",
        "out[it.get_linear_id()] = 1.0f; size_t i = it.get_linear_id(); out[i] = in0[i];",
    ));
    assert_lifts(&two_d("out[id] = in0[id];"));
}

#[test]
fn any_other_index_of_a_2d_or_3d_dispatch_declines() {
    for body in [
        "size_t i = id[0]; out[i] = in0[i];",
        "size_t i = id[1]; out[i] = in0[i];",
        "size_t i = id.get(0); out[i] = in0[i];",
        "size_t i = id[0] * c + id[1]; out[i] = in0[i];",
        "size_t i = id[0] * R + id[1]; out[i] = in0[i];",
        "size_t i = id[1] * C + id[0]; out[i] = in0[i];",
        "size_t i = id[0] * C + id[0]; out[i] = in0[i];",
        "size_t i = id[0] + id[1]; out[i] = in0[i];",
        "size_t C = 7; size_t i = id[0] * C + id[1]; out[i] = in0[i];",
        "size_t i = id[0]; i += 1; out[i] = in0[i];",
        "out[n] = in0[n];",
    ] {
        assert_declines(&two_d(body), NOT_LINEAR);
    }
    // no id type is written: the range alone says the dispatch is 2-D
    for range in [
        "sycl::range<2>(R, C)",
        "sycl::range(R, C)",
        "sycl::range{R, C}",
    ] {
        assert_declines(
            &kernel(range, "auto id", "size_t i = id[0]; out[i] = in0[i];"),
            NOT_LINEAR,
        );
    }
    // the local range of an nd_range is not the extent of the dispatch
    assert_declines(
        &kernel(
            "sycl::nd_range<2>(sycl::range<2>(R, C), sycl::range<2>(8, W))",
            "sycl::nd_item<2> it",
            "size_t i = it.get_global_id(0) * W + it.get_global_id(1); out[i] = in0[i];",
        ),
        NOT_LINEAR,
    );
}

#[test]
fn a_1d_dispatch_is_not_judged_by_these_rules() {
    assert_lifts(&kernel(
        "sycl::range<1>(n)",
        "sycl::id<1> id",
        "size_t i = id[0]; out[i] = in0[i];",
    ));
}

#[test]
fn an_index_bound_from_a_local_id_through_another_name_declines() {
    let nd = "sycl::nd_range<1>(sycl::range<1>(n), sycl::range<1>(64))";
    for body in [
        "size_t l = it.get_local_id(0); size_t i = l; out[i] = in0[i];",
        "size_t l = it.get_local_id(0); size_t m = l * 2; size_t i = m + 1; out[i] = in0[i];",
    ] {
        assert_declines(
            &kernel(nd, "sycl::nd_item<1> it", body),
            "work-group-local id",
        );
    }
    assert_lifts(&kernel(
        nd,
        "sycl::nd_item<1> it",
        "size_t g = it.get_group_id(0); size_t l = it.get_local_id(0); size_t i = g * 64 + l; out[i] = in0[i];",
    ));
}
