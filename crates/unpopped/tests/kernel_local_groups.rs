// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Local groups** (ROADMAP U52, shape A2, `docs/options-u52-aggregate-locals.md`): `KernelFn::groups` names sets of scalar
//! locals that form a struct, an optional or a tagged enum, and `CallArg::Group` passes one to a callee's struct parameter. Each
//! rule has a program that breaks it and a control that does not; the oracle runs groups (the locals are scalars).

use unpopped::exec::{ExecId, LaunchShape, Scope};
use unpopped::ir::{CastSpec, RoundMode, Saturation, ScalarExpr};
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, CallArg, GroupKind, KernelError, KernelFn, LocalDecl,
    LocalGroup, Module, Param, Place, Stmt, StructField, check_kernel, check_module,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::run_module;
use unpopped_vocab::ElementKind::{self, F32, U8, U32};

fn f(v: f64) -> ScalarExpr {
    ScalarExpr::Const(v)
}

fn rw() -> Param {
    Param::buffer("x", F32, BufferRole::ReadWrite, Some(1))
}

fn let_(local: u32, v: f64) -> Stmt {
    Stmt::Let { local, init: f(v) }
}

/// `put(x, cfg { a, b })`: `x[0] = a * 10 + b`, so the member ORDER is visible in the answer.
fn put() -> KernelFn {
    let l = |i| Box::new(ScalarExpr::Local(i));
    let v = ScalarExpr::Add(Box::new(ScalarExpr::Mul(l(0), Box::new(f(10.0)))), l(1));
    let cfg = Param::structure(
        "cfg",
        vec![StructField::new("a", F32, 0), StructField::new("b", F32, 1)],
    );
    let at0 = Place::Logical {
        buffer: 0,
        coords: vec![ScalarExpr::ConstInt(0, U32)],
    };
    KernelFn::new(
        "put",
        F32,
        vec![rw(), cfg],
        vec![LocalDecl::scalar(F32), LocalDecl::scalar(F32)],
        Block(vec![Stmt::Store {
            place: at0,
            value: v,
        }]),
    )
}

fn pair(locals: Vec<u32>) -> LocalGroup {
    let names = vec!["a".to_string(), "b".to_string()];
    LocalGroup::new("pair", GroupKind::Struct { field_names: names }, locals)
}

/// The caller: locals 0 and 1 are `F32` (2.0 and 3.0), local 2 a `U32`; `pre` runs before the call, then `put(x, arg)`.
fn caller(body: Vec<Stmt>, groups: Vec<LocalGroup>, arg: CallArg) -> Module {
    let call = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Buffer(0), arg],
        result: None,
    };
    let mut stmts = body;
    stmts.push(call);
    let locals = vec![
        LocalDecl::scalar(F32),
        LocalDecl::scalar(F32),
        LocalDecl::scalar(U32),
    ];
    let mut main = KernelFn::new("main", F32, vec![rw()], locals, Block(stmts));
    main.groups = groups;
    Module::new(vec![main, put()])
}

fn lets() -> Vec<Stmt> {
    vec![let_(0, 2.0), let_(1, 3.0)]
}

fn run(m: &Module) -> f32 {
    let mut args = vec![KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[0.0]))];
    run_module(m, 0, &mut args).expect("runs");
    let KernelArg::Buffer(b) = &args[0] else {
        unreachable!("a buffer")
    };
    f32::from_le_bytes(b.bytes[..4].try_into().unwrap())
}

#[test]
fn the_oracle_binds_each_member_to_its_field_in_order() {
    let m = caller(lets(), vec![pair(vec![0, 1])], CallArg::Group(0));
    assert_eq!(check_module(&m, 0), Ok(()));
    assert_eq!(run(&m), 23.0, "a = 2, b = 3: a * 10 + b");
    // the control that makes order observable: the same two locals the other way round
    let m = caller(lets(), vec![pair(vec![1, 0])], CallArg::Group(0));
    assert_eq!(check_module(&m, 0), Ok(()));
    assert_eq!(run(&m), 32.0, "a = 3, b = 2");
}

fn why_of(k: &KernelFn) -> Option<&'static str> {
    match check_kernel(k) {
        Err(KernelError::LocalGroup { why, .. }) => Some(why),
        _ => None,
    }
}

/// A kernel with `types` as its locals and `groups`, over an empty body.
fn with_groups(types: &[ElementKind], groups: Vec<LocalGroup>) -> KernelFn {
    let locals = types.iter().map(|t| LocalDecl::scalar(*t)).collect();
    let mut k = KernelFn::new("g", F32, vec![rw()], locals, Block(vec![]));
    k.groups = groups;
    k
}

#[test]
fn rule_1_a_local_is_in_at_most_one_group() {
    let two = vec![pair(vec![0, 1]), pair(vec![1, 2])];
    assert!(why_of(&with_groups(&[F32, F32, F32], two)).is_some_and(|w| w.contains("two groups")));
    assert!(why_of(&with_groups(&[F32, F32], vec![pair(vec![0, 0])])).is_some());
    let disjoint = vec![pair(vec![0, 1]), pair(vec![2, 3])];
    assert_eq!(check_kernel(&with_groups(&[F32; 4], disjoint)), Ok(()));
    let unknown = with_groups(&[F32, F32], vec![pair(vec![0, 7])]);
    assert!(why_of(&unknown).is_some_and(|w| w.contains("does not declare")));
}

fn kinds(kind: GroupKind, types: &[ElementKind]) -> Option<&'static str> {
    let n = types.len() as u32;
    let g = LocalGroup::new("g", kind, (0..n).collect());
    why_of(&with_groups(types, vec![g]))
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}

#[test]
fn rule_2_optional_is_a_u8_flag_then_the_value() {
    assert_eq!(kinds(GroupKind::Optional, &[U8, F32]), None, "the control");
    assert!(kinds(GroupKind::Optional, &[U8, F32, F32]).is_some_and(|w| w.contains("two locals")));
    assert!(kinds(GroupKind::Optional, &[U8]).is_some());
    assert!(kinds(GroupKind::Optional, &[U32, F32]).is_some_and(|w| w.contains("U8")));
}

#[test]
fn rule_2_enum_is_a_u32_tag_then_payload_slots() {
    let e = |v: &[&str]| GroupKind::Enum {
        variant_names: names(v),
    };
    assert_eq!(kinds(e(&["a", "b"]), &[U32, F32, U32]), None, "the control");
    assert!(kinds(e(&["a"]), &[U8, F32]).is_some_and(|w| w.contains("U32")));
    assert!(kinds(e(&["a"]), &[U32]).is_some_and(|w| w.contains("payload slot")));
    assert!(kinds(e(&[]), &[U32, F32]).is_some_and(|w| w.contains("no variant")));
    assert!(kinds(e(&["a", "a"]), &[U32, F32]).is_some_and(|w| w.contains("repeated")));
    assert!(kinds(e(&["a", ""]), &[U32, F32]).is_some());
}

#[test]
fn rule_2_struct_names_one_field_per_local() {
    let s = |v: &[&str]| GroupKind::Struct {
        field_names: names(v),
    };
    assert_eq!(kinds(s(&["a", "b"]), &[F32, U32]), None, "the control");
    assert!(kinds(s(&["a"]), &[F32, U32]).is_some_and(|w| w.contains("different number")));
    assert!(kinds(s(&["a", "a"]), &[F32, U32]).is_some_and(|w| w.contains("repeated")));
    assert!(kinds(s(&[]), &[]).is_some_and(|w| w.contains("no fields")));
}

#[test]
fn rule_2_a_group_has_a_name_and_only_scalar_members() {
    let g = LocalGroup::new("", GroupKind::Optional, vec![0, 1]);
    assert!(why_of(&with_groups(&[U8, F32], vec![g])).is_some_and(|w| w.contains("empty name")));
    let mut k = with_groups(&[U8, F32], vec![]);
    k.locals[1] = LocalDecl::packed(F32, 4);
    k.groups = vec![LocalGroup::new("o", GroupKind::Optional, vec![0, 1])];
    assert!(why_of(&k).is_some_and(|w| w.contains("packed")));
}

fn mismatch(m: &Module) -> Option<&'static str> {
    match check_module(m, 0) {
        Err(KernelError::CallArgMismatch { arg: 1, what }) => Some(what),
        _ => None,
    }
}

#[test]
fn rule_3_a_group_argument_matches_the_parameter_field_for_field() {
    let ok = caller(lets(), vec![pair(vec![0, 1])], CallArg::Group(0));
    assert_eq!(check_module(&ok, 0), Ok(()), "the control");
    let one = LocalGroup::new(
        "one",
        GroupKind::Struct {
            field_names: names(&["a"]),
        },
        vec![0],
    );
    let short = caller(lets(), vec![one], CallArg::Group(0));
    assert!(mismatch(&short).is_some_and(|w| w.contains("number of locals")));
    let mut with_u32 = lets();
    with_u32.push(Stmt::Let {
        local: 2,
        init: ScalarExpr::ConstInt(1, U32),
    });
    let typed = caller(with_u32, vec![pair(vec![0, 2])], CallArg::Group(0));
    assert!(mismatch(&typed).is_some_and(|w| w.contains("different type")));
    let absent = caller(lets(), vec![pair(vec![0, 1])], CallArg::Group(3));
    assert!(mismatch(&absent).is_some_and(|w| w.contains("does not declare")));
}

#[test]
fn rule_4_a_group_is_never_a_buffer_argument() {
    let m = |arg| {
        let call = Stmt::Call {
            callee: 1,
            args: vec![arg, CallArg::Struct(vec![f(1.0), f(2.0)])],
            result: None,
        };
        let mut main = KernelFn::new("main", F32, vec![rw()], vec![], Block(vec![call]));
        main.groups = vec![];
        Module::new(vec![main, put()])
    };
    assert_eq!(
        check_module(&m(CallArg::Buffer(0)), 0),
        Ok(()),
        "the control"
    );
    let got = check_module(&m(CallArg::Group(0)), 0);
    let Err(KernelError::CallArgMismatch { arg: 0, what }) = got else {
        panic!("expected a refusal, got {got:?}");
    };
    assert!(what.contains("never stored to memory"), "{what}");
}

#[test]
fn rule_5_every_member_is_in_scope_at_the_call() {
    let ok = caller(lets(), vec![pair(vec![0, 1])], CallArg::Group(0));
    assert_eq!(check_module(&ok, 0), Ok(()), "the control");
    let early = caller(
        vec![let_(0, 2.0)],
        vec![pair(vec![0, 1])],
        CallArg::Group(0),
    );
    assert_eq!(
        check_module(&early, 0),
        Err(KernelError::UseBeforeLet { local: 1 })
    );
}

#[test]
fn a_kernel_without_groups_keeps_its_text_and_a_group_round_trips() {
    let plain = caller(lets(), vec![], CallArg::Struct(vec![f(2.0), f(3.0)]));
    let text = serde_json::to_string(&plain.fns[0]).expect("serialises");
    assert!(!text.contains("groups"), "an empty list is not serialized");
    let grouped = caller(lets(), vec![pair(vec![0, 1])], CallArg::Group(0));
    let text = serde_json::to_string(&grouped.fns[0]).expect("serialises");
    assert!(text.contains("groups"));
    let back: KernelFn = serde_json::from_str(&text).expect("parses");
    assert_eq!(back, grouped.fns[0]);
}

/// `gate(x, cfg { k })`: a block barrier only when `k > 0`, so `k` must be uniform at the call.
fn gate() -> KernelFn {
    let k = |i| Box::new(ScalarExpr::ConstInt(i, U32));
    let cond = ScalarExpr::Binary(
        unpopped::ir::BinaryOp::CmpGt,
        Box::new(ScalarExpr::Local(0)),
        k(0),
    );
    let barrier = Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    };
    let body = Stmt::If {
        cond,
        then: Block(vec![barrier]),
        els: Block(vec![]),
    };
    let cfg = Param::structure("cfg", vec![StructField::new("k", U32, 0)]);
    KernelFn::new(
        "gate",
        F32,
        vec![rw(), cfg],
        vec![LocalDecl::scalar(U32)],
        Block(vec![body]),
    )
}

fn gated(value: ScalarExpr) -> Module {
    let call = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Buffer(0), CallArg::Group(0)],
        result: None,
    };
    let body = vec![
        Stmt::Let {
            local: 0,
            init: value,
        },
        call,
    ];
    let mut main = KernelFn::new(
        "main",
        F32,
        vec![rw()],
        vec![LocalDecl::scalar(U32)],
        Block(body),
    )
    .with_launch(LaunchShape::new([4, 1, 1], [1, 1, 1]));
    let one = GroupKind::Struct {
        field_names: names(&["k"]),
    };
    main.groups = vec![LocalGroup::new("cfg", one, vec![0])];
    Module::new(vec![main, gate()])
}

#[test]
fn a_barrier_callee_needs_a_uniform_group() {
    let uniform = gated(ScalarExpr::ConstInt(1, U32));
    assert_eq!(check_module(&uniform, 0), Ok(()), "the control");
    let per_thread = gated(ScalarExpr::Exec(ExecId::ThreadIdx(0)));
    assert_eq!(
        check_module(&per_thread, 0),
        Err(KernelError::BarrierDivergent)
    );
}

#[test]
fn an_optional_and_an_enum_pass_as_the_struct_their_members_form() {
    // flag (U8) then value (F32) match a callee struct { U8, F32 } field for field
    let cfg = Param::structure(
        "cfg",
        vec![
            StructField::new("some", U8, 0),
            StructField::new("v", F32, 1),
        ],
    );
    let callee = KernelFn::new(
        "take",
        F32,
        vec![rw(), cfg],
        vec![LocalDecl::scalar(U8), LocalDecl::scalar(F32)],
        Block(vec![]),
    );
    let call = Stmt::Call {
        callee: 1,
        args: vec![CallArg::Buffer(0), CallArg::Group(0)],
        result: None,
    };
    let body = vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::Cast(
                Box::new(ScalarExpr::ConstInt(1, U32)),
                CastSpec {
                    to: U8,
                    round: RoundMode::NearestEven,
                    sat: Saturation::Wrap,
                },
            ),
        },
        let_(1, 4.0),
        call,
    ];
    let locals = vec![LocalDecl::scalar(U8), LocalDecl::scalar(F32)];
    let mut main = KernelFn::new("main", F32, vec![rw()], locals, Block(body));
    main.groups = vec![LocalGroup::new("o", GroupKind::Optional, vec![0, 1])];
    let m = Module::new(vec![main, callee]);
    assert_eq!(check_module(&m, 0), Ok(()));
    let _ = run(&m);
}
