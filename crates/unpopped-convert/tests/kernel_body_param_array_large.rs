// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A large array field of a struct parameter** (`unpopped_convert`): a struct parameter's array field flattens up to 320
//! elements (the multi-tensor launch metadata of the optimiser kernels has 320-element block tables). A runtime index selects
//! through a ladder as for a small array; one past the bound still declines by name.

use std::time::Instant;
use unpopped::exec::LaunchShape;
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

fn src(n: usize) -> String {
    format!(
        "struct T {{ int v[{n}]; }};\nvoid k(float* out, const T t, int i) {{ out[0] = (float)t.v[i]; }}"
    )
}

#[test]
fn a_320_element_array_flattens_and_a_runtime_index_selects_the_element() {
    let t = Instant::now();
    let k = lift_kernel_launched(&C, &src(320), "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .expect("lifts");
    let lift_time = t.elapsed();
    for i in [0i128, 1, 159, 319] {
        let vals: Vec<KernelArg> = (0..320).map(|j| KernelArg::Int(1000 + j)).collect();
        let mut args = vec![
            KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0])),
            KernelArg::Struct(vals),
            KernelArg::Int(i),
        ];
        let t = Instant::now();
        run_launch(&k, &mut args).expect("runs");
        eprintln!("n=320 i={i}: lift {lift_time:?}, run {:?}", t.elapsed());
        let KernelArg::Buffer(o) = &args[0] else {
            panic!()
        };
        assert_eq!(o.to_f64_vec()[0], 1000.0 + i as f64);
    }
}

#[test]
fn an_array_past_the_bound_declines_by_name() {
    match lift_kernel_launched(&C, &src(321), "k", LaunchShape::new([1, 1, 1], [1, 1, 1])) {
        Err(KernelLiftError::NotYetLifted { construct, .. }) => {
            assert!(construct.contains("at most 320"), "{construct}");
        }
        other => panic!("expected a decline, got {other:?}"),
    }
}
