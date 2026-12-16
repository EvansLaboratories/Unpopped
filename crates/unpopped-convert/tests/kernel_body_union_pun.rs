// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Census wall: a value read through a union** (`reinterpret_as_uint` / `reinterpret_as_fp`, the Ozaki splitter's bit helpers). The
//! temporary form `U<A, B>{ .a = v }.b` over a union of scalars of one size is the bits of `v` read as `b`, a `Bitcast`. The oracle's
//! values are compared with Rust's `to_bits` / `from_bits`. Everything outside that shape declines by name, each with the accepted
//! control beside it.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, LiftContext, lift_kernel_in};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

const HDR: &str = r#"
template <class FpT, class BsT> union medium { FpT fp; BsT bs; };
template <class T> struct same_size_uint { using type = unsigned int; };
template <> struct same_size_uint<float> { using type = unsigned int; };
template <> struct same_size_uint<double> { using type = unsigned long long; };
template <class T> struct same_size_fp { using type = float; };
template <> struct same_size_fp<unsigned int> { using type = float; };
template <> struct same_size_fp<unsigned long long> { using type = double; };
template <class T> inline typename same_size_uint<T>::type reinterpret_as_uint(const T fp) {
    return medium<T, typename same_size_uint<T>::type>{ .fp = fp }.bs;
}
template <class T> inline typename same_size_fp<T>::type reinterpret_as_fp(const T bs) {
    return medium<typename same_size_fp<T>::type, T>{ .bs = bs }.fp;
}
"#;

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_in(
        &C,
        src,
        "k",
        &LiftContext::new(LaunchShape::new([1, 1, 1], [1, 1, 1])),
    )
}

fn run_f64(k: &KernelFn, input: f64, outs: usize) -> Vec<f64> {
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f64(&[outs as i64], &vec![0.0; outs])),
        KernelArg::Buffer(TypedBuffer::from_f64(&[1], &[input])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    o.to_f64_vec()
}

fn declines(src: &str, needle: &str) {
    match lift(src) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(needle), "`{construct}` lacks `{needle}`");
        }
        other => panic!("expected a decline naming `{needle}`, got {other:?}"),
    }
}

#[test]
fn the_bits_of_a_double_are_its_ieee_pattern_deduced_and_explicit() {
    for call in [
        "reinterpret_as_uint(in[0])",
        "reinterpret_as_uint<double>(in[0])",
    ] {
        let src = format!(
            "{HDR} void k(double* out, const double* in) {{ unsigned long long b = {call}; \
             out[0] = (double)(b & 0xFFFFFFFFull); out[1] = (double)(b >> 32); }}"
        );
        let k = lift(&src).unwrap_or_else(|e| panic!("{call}: {e:?}"));
        for x in [1.5f64, -0.1, 6.02e23, f64::MIN_POSITIVE, 0.0] {
            let r = run_f64(&k, x, 2);
            let bits = x.to_bits();
            assert_eq!(
                r,
                vec![(bits & 0xFFFF_FFFF) as f64, (bits >> 32) as f64],
                "{call} of {x}"
            );
        }
    }
}

#[test]
fn bits_back_to_a_double_round_trip() {
    let k = lift(&format!(
        "{HDR} void k(double* out, const double* in) {{ unsigned long long b = reinterpret_as_uint(in[0]); \
         out[0] = reinterpret_as_fp(b); }}"
    ))
    .expect("lifts");
    for x in [1.5f64, -0.1, 6.02e23, 123456.789] {
        assert_eq!(run_f64(&k, x, 1), vec![x], "{x}");
    }
}

#[test]
fn a_float_is_the_32_bit_pattern() {
    let k = lift(&format!(
        "{HDR} void k(double* out, const double* in) {{ float f = (float)in[0]; unsigned int b = reinterpret_as_uint(f); \
         out[0] = (double)b; }}"
    ))
    .expect("lifts");
    for x in [1.5f32, -0.1, 3.25, 1.0e-3] {
        assert_eq!(
            run_f64(&k, f64::from(x), 1),
            vec![f64::from(x.to_bits())],
            "{x}"
        );
    }
}

#[test]
fn what_is_not_the_temporary_form_of_equal_size_scalars_declines_by_name() {
    // accepted control: the shape this file lifts everywhere above
    assert!(lift(&format!("{HDR} void k(double* out, const double* in) {{ out[0] = (double)reinterpret_as_uint(in[0]); }}")).is_ok());
    // members of different sizes: a `double` and an `unsigned int`
    declines(
        "template <class A, class B> union m { A a; B b; };\n\
         void k(double* out, const double* in) { out[0] = (double)(m<double, unsigned int>{ .a = in[0] }.b); }",
        "not scalars of one size",
    );
    // a non-scalar member
    declines(
        "struct P { float x; float y; };\ntemplate <class A, class B> union m { A a; B b; };\n\
         void k(double* out, const double* in) { out[0] = (double)(m<double, P>{ .a = in[0] }.a); }",
        "non-scalar type",
    );
    // a union VARIABLE keeps its old decline
    declines(
        "template <class A, class B> union m { A a; B b; };\n\
         void k(double* out, const double* in) { m<double, unsigned long long> u; u.a = in[0]; out[0] = (double)u.b; }",
        "the type `m<double, unsigned long long>`",
    );
}

/// The read is usable directly as an operand of the member's own type: the bits shift as an unsigned integer, and the double
/// read back adds as a double. (The type the walker reports for the read does not reach a value here: binding it to a typed
/// local does the conversion, so a wrong report is not observable, and no test claims to pin it.)
#[test]
fn the_expression_has_the_type_of_the_member_read() {
    let k = lift(&format!(
        "{HDR} void k(double* out, const double* in) {{ out[0] = (double)(reinterpret_as_uint(in[0]) >> 52); }}"
    ))
    .expect("an unsigned operand shifts");
    for x in [1.5f64, -0.1, 6.02e23, 0.0] {
        assert_eq!(run_f64(&k, x, 1), vec![(x.to_bits() >> 52) as f64], "{x}");
    }
    let k = lift(&format!(
        "{HDR} void k(double* out, const double* in) {{ unsigned long long b = reinterpret_as_uint(in[0]); \
         out[0] = reinterpret_as_fp(b) + 0.5; }}"
    ))
    .expect("a double operand adds");
    for x in [1.5f64, -0.1, 123456.789] {
        assert_eq!(run_f64(&k, x, 1), vec![x + 0.5], "{x}");
    }
}

/// The member written is written with a value of its own type, and with one member only; each has the accepted control beside it.
#[test]
fn a_member_written_with_another_type_or_two_members_decline_by_name() {
    let union = "template <class A, class B> union m { A a; B b; };\n";
    let with = |init: &str| {
        format!(
            "{union}void k(double* out, const double* in) {{ out[0] = (double)(m<double, unsigned long long>{{ {init} }}.b); }}"
        )
    };
    assert!(
        lift(&with(".a = in[0]")).is_ok(),
        "the control: a double into the double member"
    );
    declines(&with(".a = (float)in[0]"), "another type");
    declines(&with(".a = in[0], .b = 0ull"), "exactly one member");
}
