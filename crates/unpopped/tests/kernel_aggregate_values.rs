// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP U52, shape A1: aggregate-valued expressions (`ScalarExpr::Aggregate`, `ScalarExpr::Field`).

use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    Block, BufferRole, GroupField, GroupKind, KernelError, KernelFn, LocalDecl, LocalGroup, Module,
    Param, Place, Stmt, check_kernel,
};
use unpopped::oracle::kernel_eval::{KernelArg, run_kernel};
use unpopped::oracle::{TypedBuffer, run_module};
use unpopped_vocab::ElementKind;

fn int(v: i128) -> E {
    E::ConstInt(v, ElementKind::I32)
}

fn agg(xs: Vec<E>) -> E {
    E::Aggregate(xs)
}

fn field(x: E, i: u32) -> E {
    E::Field(Box::new(x), i)
}

fn select(c: i128, a: E, b: E) -> E {
    E::Select(Box::new(int(c)), Box::new(a), Box::new(b))
}

/// A kernel that stores `values[i]` to element `i` of its one `I32` buffer.
fn storing(values: Vec<E>) -> KernelFn {
    let stores = values
        .into_iter()
        .enumerate()
        .map(|(i, value)| Stmt::Store {
            place: Place::Logical {
                buffer: 0,
                coords: vec![int(i as i128)],
            },
            value,
        })
        .collect();
    KernelFn::new(
        "aggregates",
        ElementKind::I32,
        vec![Param::buffer(
            "out",
            ElementKind::I32,
            BufferRole::Write,
            Some(1),
        )],
        vec![],
        Block(stores),
    )
}

fn run(k: &KernelFn, n: usize) -> Vec<f64> {
    let out = TypedBuffer::from_i32(&[n as i64], &vec![0; n]);
    let mut args = [KernelArg::Buffer(out)];
    run_kernel(k, &mut args).expect("the kernel runs");
    let KernelArg::Buffer(out) = &args[0] else {
        panic!("the argument stays a buffer");
    };
    out.to_f64_vec()
}

#[test]
fn a_field_of_a_selected_nested_aggregate_is_computed() {
    let a = agg(vec![int(1), agg(vec![int(2), int(3)])]);
    let b = agg(vec![int(10), agg(vec![int(20), int(30)])]);
    let read = |c| {
        let s = select(c, a.clone(), b.clone());
        [field(s.clone(), 0), field(field(s, 1), 1)]
    };
    let k = storing(read(1).into_iter().chain(read(0)).collect());
    assert_eq!(check_kernel(&k), Ok(()));
    assert_eq!(run(&k, 4), vec![1.0, 3.0, 10.0, 30.0]);
}

#[test]
fn an_unresolved_aggregate_is_refused() {
    let two = || agg(vec![int(1), int(2)]);
    for (what, value) in [
        ("a bare aggregate", two()),
        ("a field past the end", field(two(), 2)),
        ("a field of a scalar", field(int(1), 0)),
        (
            "one arm of a select a scalar",
            field(select(1, two(), int(0)), 0),
        ),
    ] {
        let refused = check_kernel(&storing(vec![value]));
        assert!(
            matches!(refused, Err(KernelError::Type(_))),
            "{what}: {refused:?}"
        );
    }
}

#[test]
fn a_group_reads_as_a_nested_aggregate() {
    let nested = GroupKind::Nested {
        fields: vec![
            GroupField::scalar("a"),
            GroupField::aggregate(
                "pair",
                GroupKind::Struct {
                    field_names: vec!["x".into(), "y".into()],
                },
                2,
            ),
        ],
    };
    let mut k = storing(vec![]);
    k.locals = vec![LocalDecl::scalar(ElementKind::I32); 3];
    let k = k.with_group(LocalGroup::new("g", nested, vec![0, 1, 2]));
    let local = E::Local;
    assert_eq!(
        k.group_value(0),
        Some(agg(vec![local(0), agg(vec![local(1), local(2)])]))
    );
    assert_eq!(k.group_value(1), None);
}

#[test]
fn a_module_entry_resolves_fields_too() {
    let k = storing(vec![field(agg(vec![int(7), int(8)]), 1)]);
    let out = TypedBuffer::from_i32(&[1], &[0]);
    let mut args = [KernelArg::Buffer(out)];
    run_module(&Module::new(vec![k]), 0, &mut args).expect("the module runs");
    let KernelArg::Buffer(out) = &args[0] else {
        panic!("the argument stays a buffer");
    };
    assert_eq!(out.to_f64_vec(), vec![8.0]);
}
