// SPDX-License-Identifier: MIT OR Apache-2.0
//! **`KernelFn::program_model`** (ROADMAP U65, `docs/options-u65-block-spmd.md` option A): a kernel states the program model it
//! is written in. The one value is `ThreadSpmd`; it is the default and is not serialized, so no kernel's text changes.

use unpopped::kernel::{Block, KernelFn, ProgramModel, check_kernel};
use unpopped_vocab::ElementKind;

fn kernel() -> KernelFn {
    KernelFn::new("k", ElementKind::F32, vec![], vec![], Block(vec![]))
}

#[test]
fn a_kernel_is_thread_spmd_by_default_and_checks() {
    let k = kernel();
    assert_eq!(k.program_model, ProgramModel::ThreadSpmd);
    assert_eq!(ProgramModel::default(), ProgramModel::ThreadSpmd);
    assert_eq!(check_kernel(&k), Ok(()));
    assert_eq!(
        k.clone().with_program_model(ProgramModel::ThreadSpmd),
        k,
        "stating the default changes nothing"
    );
}

#[test]
fn the_default_is_not_serialized_and_a_kernel_round_trips() {
    let k = kernel();
    let text = serde_json::to_string(&k).expect("serialises");
    assert!(
        !text.contains("program_model"),
        "the default model is omitted, so a kernel keeps its text"
    );
    let back: KernelFn = serde_json::from_str(&text).expect("parses");
    assert_eq!(back, k);
    // a text that does state it parses to the same kernel
    let stated = text.replacen('{', "{\"program_model\":\"ThreadSpmd\",", 1);
    let back: KernelFn = serde_json::from_str(&stated).expect("parses");
    assert_eq!(back, k);
}
