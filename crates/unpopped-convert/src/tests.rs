// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tests for the shared walkers and the caller-defined frontend (split out of `lib.rs`, ROADMAP U39).

use super::*;

/// The Slang front end, defined here: the core carries no grammar. `tree-sitter-slang` is a
/// dev-dependency, and `Frontend::new` is the entry point a per-target crate uses.
const SLANG_RESIDUE: &[&str] = &[
    "groupshared",
    "GroupMemoryBarrier",
    "DeviceMemoryBarrier",
    "AllMemoryBarrier",
    "InterlockedAdd",
    "InterlockedCompareExchange",
    "RWByteAddressBuffer",
];

fn parse_slang(src: &str) -> Option<tree_sitter::Tree> {
    let mut parser = tree_sitter::Parser::new();
    parser
        .set_language(&tree_sitter_slang::LANGUAGE_SLANG.into())
        .ok()?;
    parser.parse(src, None)
}

/// Slang: `numthreads` compute kernels, `output`/`input{K}` buffers (`out` and `in` are HLSL keywords).
#[path = "../tests/support/cuda_math.rs"]
mod cuda_math;

/// Carries CUDA's math spellings (the control for the test that a frontend's own tables are read): `Frontend::new` names none.
const SLANG: Frontend = Frontend::new(
    "slang",
    "numthreads",
    SLANG_RESIDUE,
    "output",
    "input",
    parse_slang,
)
.with_intrinsics(cuda_math::cuda_unary, cuda_math::cuda_binary);

const F32: &[ElementKind] = &[ElementKind::F32];

/// A [`Frontend`] this module does not know about lifts through the same
/// walkers — which is the whole claim.
///
/// Every other test here uses [`SLANG`], so all of them would
/// still pass if the walkers secretly hardcoded `"out"`/`"in"` and ignored
/// the descriptor. This one supplies different values for **every** field
/// and checks the lift still works, so the descriptor is proven to be read
/// rather than decorative.
///
/// It is also the shape a per-target crate will use once the grammar
/// bindings move out: hand in a `Frontend`, get the neutral walk.
#[test]
fn a_caller_defined_frontend_lifts_through_the_shared_walkers() {
    fn toy_unary(name: &str) -> Option<UnaryOp> {
        (name == "root").then_some(UnaryOp::Sqrt)
    }
    fn toy_binary(name: &str) -> Option<BinaryOp> {
        (name == "peak").then_some(BinaryOp::FmaxIeee)
    }
    const MINE: Frontend = Frontend {
        name: "toy",
        kernel_marker: "TOY_KERNEL",
        residue: &["forbidden_thing"],
        out_name: "dst",
        in_prefix: "src",
        // Reuses the Slang grammar because the CST shapes are C-family; the
        // point under test is the descriptor, not the grammar.
        parse: parse_slang,
        unary_fn: toy_unary,
        binary_fn: toy_binary,
        entry_model: None,
        hint_target: None,
    };
    let src = "TOY_KERNEL void k(float* dst, const float* src0, const float* src1) {\
                   int i = 0; dst[i] = src0[i] + src1[i]; }";
    let lifted = lift_elementwise(&MINE, src, "toy", F32).expect("caller's frontend lifts");
    assert_eq!(
        lifted.op.body,
        ScalarExpr::Add(
            Box::new(ScalarExpr::Input(0)),
            Box::new(ScalarExpr::Input(1))
        ),
        "the walk must honour dst/src naming, not out/in"
    );

    // The marker gates entry: the same body without it is not a kernel.
    assert!(matches!(
        lift_elementwise(&MINE, &src.replace("TOY_KERNEL ", ""), "toy", F32),
        Err(LiftError::NotAKernel)
    ));
    // And the caller's residue list is the one enforced — `groupshared` is
    // Slang's residue, not this frontend's, so it must NOT be refused here.
    let with_slang_residue = src.replace("int i = 0;", "groupshared float s; int i = 0;");
    assert!(
        lift_elementwise(&MINE, &with_slang_residue, "toy", F32).is_ok(),
        "Slang's residue list must not leak into a frontend that did not declare it"
    );
    let with_own_residue = src.replace("int i = 0;", "forbidden_thing(); int i = 0;");
    assert!(matches!(
        lift_elementwise(&MINE, &with_own_residue, "toy", F32),
        Err(LiftError::Inexpressible(_))
    ));
}

/// A frontend's own math-call tables are the ones the walk consults: its names lift, and
/// CUDA's default spellings do not leak in. `SLANG` (default tables) is the control.
#[test]
fn a_frontends_math_call_tables_are_read_not_cudas() {
    fn mine_unary(name: &str) -> Option<UnaryOp> {
        (name == "root").then_some(UnaryOp::Sqrt)
    }
    fn mine_binary(name: &str) -> Option<BinaryOp> {
        (name == "peak").then_some(BinaryOp::FmaxIeee)
    }
    let mine = SLANG.with_intrinsics(mine_unary, mine_binary);
    let wrap = |body: &str| {
        format!(
            "StructuredBuffer<float> input0;\nStructuredBuffer<float> input1;\n\
                 RWStructuredBuffer<float> output;\n[numthreads(256, 1, 1)]\n\
                 void k(uint3 tid : SV_DispatchThreadID) {{ uint i = tid.x; output[i] = {body}; }}"
        )
    };
    let root = wrap("root(input0[i])");
    let peak = wrap("peak(input0[i], input1[i])");
    let cuda = wrap("sqrtf(input0[i])");
    assert_eq!(
        lift_elementwise(&mine, &root, "k", F32).unwrap().op.body,
        ScalarExpr::Unary(UnaryOp::Sqrt, Box::new(ScalarExpr::Input(0)))
    );
    assert_eq!(
        lift_elementwise(&mine, &peak, "k", F32).unwrap().op.body,
        ScalarExpr::Binary(
            BinaryOp::FmaxIeee,
            Box::new(ScalarExpr::Input(0)),
            Box::new(ScalarExpr::Input(1))
        )
    );
    // The override replaces CUDA's table: `sqrtf` is no longer recognized here...
    assert!(matches!(
        lift_elementwise(&mine, &cuda, "k", F32),
        Err(LiftError::Unrecognized(_))
    ));
    // ...while the default frontend still recognizes it and refuses `root`.
    assert!(lift_elementwise(&SLANG, &cuda, "k", F32).is_ok());
    assert!(matches!(
        lift_elementwise(&SLANG, &root, "k", F32),
        Err(LiftError::Unrecognized(_))
    ));
}

const SLANG_MUL: &str = "StructuredBuffer<float> input0;\n\
        StructuredBuffer<float> input1;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256, 1, 1)]\n\
        void mul(uint3 tid : SV_DispatchThreadID) {\n\
            uint i = tid.x;\n\
            output[i] = input0[i] * input1[i];\n\
        }";

fn reduce_op(l: &Lifted) -> Option<ReduceOp> {
    if let unpopped::ir::Access::Reduction { op, .. } = &l.op.access {
        Some(*op)
    } else {
        None
    }
}

fn scan_info(l: &Lifted) -> Option<(ReduceOp, &ScalarExpr, bool, bool)> {
    if let unpopped::ir::Access::Scan {
        op,
        pre,
        reverse,
        exclusive,
        ..
    } = &l.op.access
    {
        Some((*op, pre, *reverse, *exclusive))
    } else {
        None
    }
}

#[test]
fn grammars_load_and_parse() {
    assert!(parse_slang("float4 f(float x) { return x; }").is_some());
}

#[test]
fn slang_lifts_multiply() {
    let lifted = lift_elementwise(&SLANG, SLANG_MUL, "slang_mul", F32).unwrap();
    assert_eq!(lifted.n_inputs, 2);
    assert_eq!(
        lifted.op.body,
        ScalarExpr::Mul(
            Box::new(ScalarExpr::Input(0)),
            Box::new(ScalarExpr::Input(1)),
        )
    );
}

/// Slang's `groupshared` is the same inexpressible-residue class as CUDA's
/// `__shared__` (`baracuda-cuda-parse` tests that side), and must be reported as such
/// — the two source languages spell it differently but the neutral answer
/// is identical, which is what makes the refusal category portable.
#[test]
fn slang_refuses_groupshared() {
    let src = "groupshared float s[256];\n\
            [numthreads(256,1,1)]\n\
            void k(uint3 tid : SV_DispatchThreadID) { output[tid.x] = s[0]; }";
    assert!(
        matches!(
            lift_elementwise(&SLANG, src, "x", F32),
            Err(LiftError::Inexpressible(ref w)) if w == "groupshared"
        ),
        "got {:?}",
        lift_elementwise(&SLANG, src, "x", F32)
    );
}

#[test]
fn slang_lifts_sum_reduction() {
    let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void rsum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++) acc += input0[i]; output[0] = acc; }";
    let lifted = lift_reduction(&SLANG, src, "rsum", F32).unwrap();
    assert_eq!(lifted.op.body, ScalarExpr::Input(0));
    assert_eq!(reduce_op(&lifted), Some(ReduceOp::Sum));
}

#[test]
fn slang_lifts_cumsum() {
    let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void csum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++){ acc += input0[i]; output[i] = acc; } }";
    let lifted = lift_scan(&SLANG, src, "csum", F32).unwrap();
    assert_eq!(scan_info(&lifted).unwrap().0, ReduceOp::Sum);
}

const SLANG_COPY: &str = "StructuredBuffer<float> input0;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256, 1, 1)]\n\
        void k(uint3 tid : SV_DispatchThreadID) { uint i = tid.x; output[i] = input0[i]; }";
const SLANG_SUM: &str = "StructuredBuffer<float> input0;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256,1,1)]\n\
        void rsum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++) acc += input0[i]; output[0] = acc; }";
const SLANG_CSUM: &str = "StructuredBuffer<float> input0;\n\
        RWStructuredBuffer<float> output;\n\
        [numthreads(256,1,1)]\n\
        void csum(uint3 tid : SV_DispatchThreadID){ float acc = 0.0f; for (uint i=0;i<256;i++){ acc += input0[i]; output[i] = acc; } }";

// The walker-behaviour tests below were CUDA-source tests until the CUDA front
// end moved to `baracuda-cuda-parse`. The walkers are shared (both grammars give
// the same C-family node shapes), so they are re-expressed on Slang here and keep
// their coverage in the neutral core.

#[test]
fn elementwise_and_reduction_lifters_dont_cross() {
    // The elementwise lifter refuses a reduction (scalar store), and vice versa.
    assert!(lift_elementwise(&SLANG, SLANG_SUM, "x", F32).is_err());
    assert!(lift_reduction(&SLANG, SLANG_COPY, "x", F32).is_err());
    // The unified entry point handles either class.
    assert!(lift(&SLANG, SLANG_SUM, "x", F32).is_ok());
    assert!(lift(&SLANG, SLANG_COPY, "x", F32).is_ok());
}

#[test]
fn scan_reduction_elementwise_are_disjoint() {
    // out[i]=acc (running) -> scan; out[0]=acc -> reduction; out[i]=expr -> elementwise.
    assert!(lift_scan(&SLANG, SLANG_CSUM, "x", F32).is_ok());
    assert!(lift_reduction(&SLANG, SLANG_CSUM, "x", F32).is_err());
    assert!(lift_elementwise(&SLANG, SLANG_CSUM, "x", F32).is_err());
    assert!(matches!(
        lift(&SLANG, SLANG_CSUM, "x", F32).unwrap().op.access,
        unpopped::ir::Access::Scan { .. }
    ));
}

#[test]
fn a_single_assignment_local_is_resolved_before_the_store() {
    // The shape a real Fuel kernel uses (cast_f32_to_f16.slang): declare,
    // assign once, read once at the store. Before local-variable
    // resolution this refused as `Unrecognized("identifier 'x'")`.
    let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void cast(uint3 tid : SV_DispatchThreadID){\n\
                uint i = tid.x;\n\
                float x = input0[i];\n\
                output[i] = x + 1.0f;\n\
            }";
    let lifted = lift_elementwise(&SLANG, src, "cast", F32)
        .expect("a single-assignment local must resolve, not refuse as an unknown identifier");
    assert_eq!(
        lifted.op.body,
        ScalarExpr::Add(
            Box::new(ScalarExpr::Input(0)),
            Box::new(ScalarExpr::Const(1.0)),
        )
    );
}

#[test]
fn a_reassigned_local_is_not_resolved() {
    // `x` is assigned twice (declaration, then a plain `=` reassignment) with no
    // branch involved at all — the simplest case a single-assignment resolver
    // must still decline, because picking either value would be a guess.
    // Distinct from `scan_reduction_elementwise_are_disjoint`, which covers the
    // COMPOUND-assignment (`+=`) shape of the same hazard.
    let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void two(uint3 tid : SV_DispatchThreadID){\n\
                uint i = tid.x;\n\
                float x = input0[i];\n\
                x = x + 1.0f;\n\
                output[i] = x;\n\
            }";
    assert!(
        lift_elementwise(&SLANG, src, "two", F32).is_err(),
        "a name assigned twice must not be silently resolved to either value"
    );
}

#[test]
fn a_ternary_lifts_to_select() {
    let src = "StructuredBuffer<float> input0;\n\
            RWStructuredBuffer<float> output;\n\
            [numthreads(256,1,1)]\n\
            void relu(uint3 tid : SV_DispatchThreadID){\n\
                uint i = tid.x;\n\
                output[i] = input0[i] > 0.0f ? input0[i] : 0.0f;\n\
            }";
    let lifted = lift_elementwise(&SLANG, src, "relu", F32)
        .expect("a ternary must lift to Select, not refuse as an unknown node");
    assert_eq!(
        lifted.op.body,
        ScalarExpr::Select(
            Box::new(ScalarExpr::Binary(
                unpopped::ir::BinaryOp::CmpGt,
                Box::new(ScalarExpr::Input(0)),
                Box::new(ScalarExpr::Const(0.0)),
            )),
            Box::new(ScalarExpr::Input(0)),
            Box::new(ScalarExpr::Const(0.0)),
        )
    );
}
