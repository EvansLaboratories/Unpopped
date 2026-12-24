// SPDX-License-Identifier: MIT OR Apache-2.0
//! How a struct parameter reaches the C function (ROADMAP U23). The kernel body always reads each field as a local bound from
//! one flat C argument per field; this module only adds an exported entry point whose parameter is the struct itself, by value
//! or by address (a CUDA `__grid_constant__` struct is the by-address case), and forwards its fields to that flat function.

use std::fmt::Write as _;

use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::kernel::{KernelFn, ParamKind};
use unpopped::kernel_interface::{KernelInterface, ParamsBlock};

use crate::base::{ctype, ident, refuse};

/// How a struct-typed scalar parameter is passed to the generated C function.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum StructAbi {
    /// One C argument per field, `p<i>_<j>`, in declaration order. What [`crate::CpuC`] emits through `lower_kernel`.
    #[default]
    Flattened,
    /// One C `struct` argument `p<i>`, passed by value; its fields are `f<j>`, in declaration order.
    ByValue,
    /// One `const` pointer to that C `struct`, `p<i>`, as a `__grid_constant__` parameter is passed by address.
    ByAddress,
}

/// The `typedef struct { .. } <name>_p<i>;` of each struct parameter, one per line.
fn typedefs(k: &KernelFn, name: &str) -> Result<String, LowerError> {
    let mut out = String::new();
    for (i, p) in k.params.iter().enumerate() {
        if let ParamKind::Struct { fields } = &p.kind {
            let members = fields
                .iter()
                .enumerate()
                .map(|(j, f)| Ok(format!("{} f{j};", ctype(f.ty, "a struct field")?)))
                .collect::<Result<Vec<_>, LowerError>>()?;
            let _ = writeln!(
                out,
                "typedef struct {{ {} }} {name}_p{i};",
                members.join(" ")
            );
        }
    }
    Ok(out)
}

/// The exported function: the flat signature with each struct parameter as one argument, forwarding to `flat`.
fn entry(k: &KernelFn, (name, flat): (&str, &str), abi: StructAbi) -> Result<String, LowerError> {
    let (mut formals, mut actuals) = (Vec::new(), Vec::new());
    for (i, p) in k.params.iter().enumerate() {
        match &p.kind {
            ParamKind::Buffer { elem, role, .. } => {
                formals.push(format!(
                    "{}* b{i}",
                    crate::base::buffer_ptr_base(*elem, *role)?
                ));
                formals.push(format!("const long long* b{i}_shape"));
                formals.push(format!("const long long* b{i}_stride"));
                formals.push(format!("long long b{i}_base"));
                actuals.extend([
                    format!("b{i}"),
                    format!("b{i}_shape"),
                    format!("b{i}_stride"),
                    format!("b{i}_base"),
                ]);
            }
            ParamKind::Scalar { ty, .. } => {
                formals.push(format!("{} p{i}", ctype(*ty, "a scalar")?));
                actuals.push(format!("p{i}"));
            }
            ParamKind::Struct { fields } => {
                let (formal, member) = match abi {
                    StructAbi::ByAddress => (format!("const {name}_p{i}* p{i}"), "->"),
                    _ => (format!("{name}_p{i} p{i}"), "."),
                };
                formals.push(formal);
                actuals.extend((0..fields.len()).map(|j| format!("p{i}{member}f{j}")));
            }
            _ => return Err(refuse("a parameter kind this emitter has not been taught")),
        }
    }
    Ok(format!(
        "int {name}(\n    {}) {{\n    return {flat}(\n        {});\n}}\n",
        formals.join(",\n    "),
        actuals.join(",\n        ")
    ))
}

/// The interface of `k`, with the parameter block of its one struct parameter when there is exactly one.
fn interface(k: &KernelFn, abi: StructAbi) -> Result<KernelInterface, LowerError> {
    let interface = KernelInterface::of(k);
    let mut structs = k
        .params
        .iter()
        .filter(|p| matches!(p.kind, ParamKind::Struct { .. }));
    match (structs.next(), structs.next()) {
        (Some(p), None) => {
            let block = ParamsBlock::of_struct(p)
                .map_err(|e| refuse(format!("the struct parameter has no layout: {e:?}")))?;
            let block = if abi == StructAbi::ByAddress {
                block.passed_by_address()
            } else {
                block
            };
            Ok(interface.with_params_block(block))
        }
        _ => Ok(interface),
    }
}

/// Lower `k` with its struct parameters passed as `abi` says. `Flattened`, or a kernel with no struct parameter, is
/// [`crate::kernel::lower_kernel`] unchanged.
pub(crate) fn lower_kernel_abi(
    k: &KernelFn,
    abi: StructAbi,
) -> Result<GeneratedKernel, LowerError> {
    let has_struct = k
        .params
        .iter()
        .any(|p| matches!(p.kind, ParamKind::Struct { .. }));
    if abi == StructAbi::Flattened || !has_struct {
        return crate::kernel::lower_kernel(k);
    }
    crate::kernel::admit_schedule(k)?;
    if k.launch.is_some_and(|l| l.devices > 1) {
        return Err(refuse(
            "a struct parameter passed as a struct in a launch of several devices",
        ));
    }
    let name = format!("unpopped_cpu_kernel_{}", ident(&k.name));
    let flat = format!("{name}_flat");
    let text = crate::kernel::function_text(k, (None, &flat, false))?;
    let head = format!("int {flat}(");
    if text.matches(&head).count() != 1 {
        return Err(refuse(
            "the flat entry point was not found in the generated text",
        ));
    }
    let text = text.replacen(&head, &format!("static {head}"), 1);
    let source = format!(
        "{text}\n{}\n{}",
        typedefs(k, &name)?,
        entry(k, (&name, &flat), abi)?
    );
    Ok(
        GeneratedKernel::new(name, crate::kernel::with_prelude(&k.name, &source))
            .with_interface(interface(k, abi)?),
    )
}
