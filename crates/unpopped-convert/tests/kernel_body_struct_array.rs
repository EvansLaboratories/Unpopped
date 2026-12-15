// SPDX-License-Identifier: MIT OR Apache-2.0
//! **U19 census wall: a local array of structs** (`PadBwAxis axes[MAX_RANK]`). Each field is its own private allocation, and a
//! helper's `S&` parameter may be bound to one element. Oracle runs against C's values.

use unpopped::exec::LaunchShape;
use unpopped::kernel::KernelFn;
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

const PRE: &str = "struct Axis { int start[3]; float w; int n; };
void fill(int j, Axis& a) { for (int p = 0; p < 3; ++p) { a.start[p] = j + p; } a.w = j * 0.5f; a.n = j; }
int last(const Axis& a) { return a.start[2] + a.n; }
void addr(Axis& a) { int* p = &a.n; *p = 1; }
void whole(Axis& a) { Axis* p = &a; p->n = 1; }
void byval(Axis a) { a.n = 1; }";

fn lift(body: &str) -> Result<KernelFn, KernelLiftError> {
    let src = format!("{PRE}\nvoid k(float* out, const int* in) {{ {body} }}");
    lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
}

#[test]
fn elements_are_read_written_and_bound_to_references() {
    let k = lift(
        "Axis a[4];
         for (int d = 0; d < 4; ++d) { fill(in[d], a[d]); }
         a[1].n += 10; a[1].n++; a[2].start[in[0]] = 40; a[3].w *= 2.0f;
         out[0] = a[1].w; out[1] = (float)a[1].n; out[2] = (float)a[2].start[1]; out[3] = (float)a[2].start[2];
         out[4] = a[3].w; out[5] = (float)last(a[0]);",
    )
    .expect("lifts (was a decline)");
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[6], &[0.0; 6])),
        KernelArg::Buffer(TypedBuffer::from_i32(&[4], &[1, 5, 7, 9])),
    ];
    run_launch(&k, &mut args).expect("runs");
    let KernelArg::Buffer(o) = &args[0] else {
        panic!()
    };
    // a[1] = {5,6,7}, w 2.5, n 5 -> 16; a[2].start[1] = 40, start[2] = 9; a[3].w = 4.5 * 2; last(a[0]) = 3 + 1
    assert_eq!(o.to_f64_vec(), [2.5, 16.0, 40.0, 9.0, 9.0, 4.0]);
    let names: Vec<_> = k.allocs.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["a.start", "a.w", "a.n"]);
}

#[test]
fn any_other_use_of_an_element_declines() {
    for body in [
        "Axis a[2]; Axis* p = &a[0];",
        "Axis a[2]; Axis& r = a[0];",
        "Axis a[2]; Axis s = a[0];",
        "Axis a[2]; a[0] = a[1];",
        "Axis a[2]; int* p = &a[0].n;",
        "Axis a[2]; int* p = a[0].start;",
        "Axis a[2]; int i = 0; a[i++].n = 1;",
        "Axis a[2]; fill(1, in[0] > 0 ? a[0] : a[1]);",
        "Axis a[2][2];",
        "Axis a[2]; addr(a[0]);",
        "Axis a[2]; whole(a[0]);",
        "Axis a[2]; byval(a[0]);",
        "Axis a[2]; int* p = (int*)a;",
    ] {
        match lift(body) {
            Err(KernelLiftError::NotYetLifted { .. }) => {}
            other => panic!("{body}: expected a decline, got {other:?}"),
        }
    }
    // the C front end has no `__shared__`, so it is a syntax error there: still refused
    assert!(lift("__shared__ Axis a[2];").is_err());
    let src = "struct P { float* q; }; void k(float* out) { P a[2]; }";
    let r = lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]));
    assert!(
        matches!(r, Err(KernelLiftError::NotYetLifted { .. })),
        "{r:?}"
    );
}
