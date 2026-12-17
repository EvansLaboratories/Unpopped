// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19: the warp matrix fragment API for one tile, 16x16x16 of `half` inputs with a `float` accumulator.** The lifted kernel
//! (declare, `load_matrix_sync`, `fill_fragment`, `mma_sync`, `store_matrix_sync`) runs on the oracle and is compared with the
//! same product computed on the CPU, with each matrix inside a larger buffer (a leading dimension past the tile and an origin
//! past the start) so the stride, the origin and the layout are all part of the result, and a sentinel border that must
//! survive. The inputs are small integers (exact in 16 bits, so the f32 sums are exact). Every other shape, type or use declines
//! by name.

use unpopped::exec::LaunchShape;
use unpopped::kernel::{KernelFn, Stmt};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, KernelLiftError, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

fn lift(src: &str) -> Result<KernelFn, KernelLiftError> {
    lift_kernel_launched(
        &C,
        src,
        "k",
        LaunchShape::new([32, 1, 1], [1, 1, 1]).with_subgroup(32, 32),
    )
}

/// The binary16 bits of a small integer (`|v| <= 64`).
fn half(v: i32) -> u16 {
    if v == 0 {
        return 0;
    }
    let m = v.unsigned_abs();
    let e = 31 - m.leading_zeros();
    let mant = (m << (10 - e)) & 0x3FF;
    (u16::from(v < 0) << 15)
        | (u16::try_from(e + 15).expect("small") << 10)
        | u16::try_from(mant).expect("ten bits")
}

const SENTINEL: f32 = -777.0;
const LEN: usize = 640;

/// One matrix inside a buffer: where element (row, col) lives.
#[derive(Clone, Copy)]
struct Place {
    origin: usize,
    ld: usize,
    col_major: bool,
}

impl Place {
    fn at(self, r: usize, c: usize) -> usize {
        self.origin
            + if self.col_major {
                c * self.ld + r
            } else {
                r * self.ld + c
            }
    }
}

fn ints(seed: i32) -> Vec<i32> {
    (0..LEN as i32)
        .map(|i| ((i * 7 + seed * 5) % 9) - 4)
        .collect()
}

struct Case {
    a: Place,
    b: Place,
    c: Place,
    d: Place,
    /// C source of the layouts: `(a layout, b layout, c layout, d layout)`.
    src: String,
}

fn case(a: Place, b: Place, c: Place, d: Place) -> Case {
    let lay = |p: Place| {
        if p.col_major {
            "wmma::col_major"
        } else {
            "wmma::row_major"
        }
    };
    let mem = |p: Place| {
        if p.col_major {
            "wmma::mem_col_major"
        } else {
            "wmma::mem_row_major"
        }
    };
    let src = format!(
        "void k(const __half* a, const __half* b, const float* c, float* d) {{ \
           using namespace nvcuda; \
           wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, {la}> fa; \
           wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, {lb}> fb; \
           wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc; \
           wmma::fragment<wmma::accumulator, 16, 16, 16, float> fd; \
           wmma::load_matrix_sync(fa, a + {oa}, {lda}); \
           wmma::load_matrix_sync(fb, b + {ob}, {ldb}); \
           wmma::load_matrix_sync(fc, c + {oc}, {ldc}, {mc}); \
           wmma::mma_sync(fd, fa, fb, fc); \
           wmma::store_matrix_sync(d + {od}, fd, {ldd}, {md}); }}",
        la = lay(a),
        lb = lay(b),
        oa = a.origin,
        ob = b.origin,
        oc = c.origin,
        od = d.origin,
        lda = a.ld,
        ldb = b.ld,
        ldc = c.ld,
        ldd = d.ld,
        mc = mem(c),
        md = mem(d),
    );
    Case { a, b, c, d, src }
}

fn run_case(k: &KernelFn, cs: &Case) -> (Vec<f64>, Vec<f64>) {
    let (av, bv, cv) = (ints(1), ints(2), ints(3));
    let bits = |v: &[i32]| v.iter().map(|&x| half(x)).collect::<Vec<_>>();
    let cf: Vec<f32> = cv.iter().map(|&x| x as f32).collect();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f16_bits(&[LEN as i64], &bits(&av))),
        KernelArg::Buffer(TypedBuffer::from_f16_bits(&[LEN as i64], &bits(&bv))),
        KernelArg::Buffer(TypedBuffer::from_f32(&[LEN as i64], &cf)),
        KernelArg::Buffer(TypedBuffer::from_f32(&[LEN as i64], &[SENTINEL; LEN])),
    ];
    run_launch(k, &mut args).expect("runs");
    let KernelArg::Buffer(out) = &args[3] else {
        panic!("a buffer")
    };
    let mut expected = vec![f64::from(SENTINEL); LEN];
    for r in 0..16 {
        for n in 0..16 {
            let mut s = f64::from(cv[cs.c.at(r, n)]);
            for kk in 0..16 {
                s += f64::from(av[cs.a.at(r, kk)]) * f64::from(bv[cs.b.at(kk, n)]);
            }
            expected[cs.d.at(r, n)] = s;
        }
    }
    (out.to_f64_vec(), expected)
}

fn check(cs: &Case) {
    let k = lift(&cs.src).expect("lifts");
    let (got, want) = run_case(&k, cs);
    assert_eq!(got, want, "{}", cs.src);
}

fn p(origin: usize, ld: usize, col_major: bool) -> Place {
    Place {
        origin,
        ld,
        col_major,
    }
}

#[test]
fn the_tile_matches_the_cpu_product_in_row_major_layouts() {
    check(&case(
        p(2, 20, false),
        p(3, 18, false),
        p(1, 24, false),
        p(5, 22, false),
    ));
}

#[test]
fn the_tile_matches_the_cpu_product_in_column_major_layouts() {
    check(&case(
        p(1, 19, true),
        p(4, 21, true),
        p(2, 17, true),
        p(3, 23, true),
    ));
}

#[test]
fn mixed_layouts_and_a_tight_leading_dimension_match() {
    check(&case(
        p(0, 16, true),
        p(0, 16, false),
        p(0, 16, true),
        p(0, 16, false),
    ));
}

#[test]
fn a_multiply_accumulate_is_two_separate_atom_statements() {
    let k = lift(
        &case(
            p(0, 16, false),
            p(0, 16, false),
            p(0, 16, false),
            p(0, 16, false),
        )
        .src,
    )
    .expect("lifts");
    let mut mma = 0;
    count(&k.body.0, &mut mma);
    assert_eq!(mma, 2);
}

fn count(b: &[Stmt], n: &mut usize) {
    for s in b {
        if matches!(s, Stmt::Mma { .. }) {
            *n += 1;
        }
    }
}

fn declines(src: &str, what: &str) {
    match lift(src) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains(what), "{src}: {construct}");
        }
        other => panic!("{src}: expected a decline naming `{what}`, got {other:?}"),
    }
}

#[test]
fn every_other_shape_type_or_use_declines_by_name() {
    let head = "void k(const __half* a, float* d) { using namespace nvcuda; ";
    declines(
        &format!("{head}wmma::fragment<wmma::matrix_a, 32, 8, 16, __half, wmma::row_major> f; }}"),
        "only 16x16x16",
    );
    declines(
        &format!("{head}wmma::fragment<wmma::matrix_a, 16, 16, 8, __half, wmma::row_major> f; }}"),
        "only 16x16x16",
    );
    declines(
        &format!(
            "{head}wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> f; }}"
        ),
        "only 16x16x16",
    );
    declines(
        &format!("{head}wmma::fragment<wmma::accumulator, 16, 16, 16, __half> f; }}"),
        "only 16x16x16",
    );
    declines(
        &format!(
            "{head}wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::mem_row_major> f; }}"
        ),
        "layout",
    );
    // a load into an accumulator without a stated memory layout
    declines(
        &format!(
            "{head}wmma::fragment<wmma::accumulator, 16, 16, 16, float> f; wmma::load_matrix_sync(f, d, 16); }}"
        ),
        "without a stated layout",
    );
}
