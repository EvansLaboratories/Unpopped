// SPDX-License-Identifier: MIT OR Apache-2.0
//! [`LiftContext`]: what a CUDA source does not carry, given by the caller (split out of `context.rs`, ROADMAP U39 slice C2).

use unpopped::exec::LaunchShape;

/// The launch shape, dynamic shared-memory size and macro definitions a lift assumes.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LiftContext {
    /// The launch the kernel runs under; `None` for [`crate::lift_kernel`] (no builtins, no shared memory).
    pub launch: Option<LaunchShape>,
    /// Bytes of dynamic shared memory (`extern __shared__ T a[];`), `0` when the launch gives none.
    pub dynamic_shared_bytes: u32,
    /// Integer macro definitions, in addition to the source's own `#define`s.
    pub defines: Vec<(String, i64)>,
    /// Buffer parameters that are **null** in this lift (an optional buffer the launch does not bind): a null check on one is false.
    /// Every other buffer is non-null.
    pub null_buffers: Vec<String>,
    /// Template **type** arguments of the kernel (`T` is `float`), by parameter name (ROADMAP U19 census slice 1).
    pub type_args: Vec<(String, String)>,
    /// Template **non-type** arguments of the kernel (`N` is `128`, `kCausal` is `1`), by parameter name.
    pub const_args: Vec<(String, i64)>,
    /// Include files the caller supplies, by the exact name the source writes (`#include "baracuda_loss.cuh"` is `baracuda_loss.cuh`).
    pub includes: Vec<(String, String)>,
}

impl LiftContext {
    /// A context for a kernel that runs under `launch`, with no dynamic shared memory and no predefined macros.
    #[must_use]
    pub fn new(launch: LaunchShape) -> Self {
        Self {
            launch: Some(launch),
            dynamic_shared_bytes: 0,
            defines: Vec::new(),
            null_buffers: Vec::new(),
            type_args: Vec::new(),
            const_args: Vec::new(),
            includes: Vec::new(),
        }
    }

    /// The context of a kernel with no launch.
    pub(crate) fn without_launch() -> Self {
        Self {
            launch: None,
            dynamic_shared_bytes: 0,
            defines: Vec::new(),
            null_buffers: Vec::new(),
            type_args: Vec::new(),
            const_args: Vec::new(),
            includes: Vec::new(),
        }
    }

    /// With `bytes` of dynamic shared memory.
    #[must_use]
    pub fn with_dynamic_shared_bytes(mut self, bytes: u32) -> Self {
        self.dynamic_shared_bytes = bytes;
        self
    }

    /// With the buffer parameter `name` null (a `if (p && ...)` check on it is false).
    #[must_use]
    pub fn with_null_buffer(mut self, name: impl Into<String>) -> Self {
        self.null_buffers.push(name.into());
        self
    }

    /// With the kernel's template type parameter `name` instantiated as the C type `ty` (`with_type("T", "float")`). A parameter
    /// with a default and no argument takes its default; one with neither declines.
    #[must_use]
    pub fn with_type(mut self, name: impl Into<String>, ty: impl Into<String>) -> Self {
        self.type_args.push((name.into(), ty.into()));
        self
    }

    /// With the kernel's template non-type parameter `name` instantiated as `value` (`with_const("N", 128)`; a `bool` is `0` or `1`).
    #[must_use]
    pub fn with_const(mut self, name: impl Into<String>, value: i64) -> Self {
        self.const_args.push((name.into(), value));
        self
    }

    /// With the file `name` available to `#include "name"` (or `<name>`): its `text` is spliced where the directive is, after being
    /// preprocessed itself (so a header's own guards, `#pragma once`, conditionals and nested includes work). **Nothing is read
    /// from disk.** The name is matched exactly; the same name given twice with different text declines. A quoted include
    /// the caller did not supply is named in the decline of anything the file could have defined (a call, a type, a name).
    #[must_use]
    pub fn with_include(mut self, name: impl Into<String>, text: impl Into<String>) -> Self {
        self.includes.push((name.into(), text.into()));
        self
    }

    /// With the macro `name` defined as `value` (a flag such as `FOO` is `1`).
    #[must_use]
    pub fn with_define(mut self, name: impl Into<String>, value: i64) -> Self {
        self.defines.push((name.into(), value));
        self
    }
}
