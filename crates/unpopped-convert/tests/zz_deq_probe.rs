//! scratch
use unpopped::exec::LaunchShape;
use unpopped_convert::{Frontend, LiftContext, lift_kernel_in};
fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut s = src.to_string();
    for q in ["__host__", "__device__", "__forceinline__", "__global__", "__restrict__", "__shared__"] {
        s = s.replace(q, &" ".repeat(q.len()));
    }
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(s, None)
}
const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);
#[test]
fn probe() {
    let d = "C:/Users/cires/AppData/Local/Temp/claude/s/352242808248/scratchpad/corpus/cuda/crates/baracuda-kernels-sys/kernels/";
    let hdr = std::fs::read_to_string(format!("{d}include/baracuda_gguf.cuh")).unwrap();
    let src = std::fs::read_to_string(format!("{d}gguf/dequantize.cu")).unwrap();
    let ctx = LiftContext::new(LaunchShape::new([64, 1, 1], [1, 1, 1])).with_include("../include/baracuda_gguf.cuh", &hdr);
    let r = lift_kernel_in(&C, &src, "baracuda_gguf_dequantize_q4_0_f32_kernel", &ctx);
    println!("RESULT: {:?}", r.as_ref().map(|_| ()).map_err(|e| e.to_string()));
}
