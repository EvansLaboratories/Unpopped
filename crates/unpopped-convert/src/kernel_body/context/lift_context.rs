// SPDX-License-Identifier: MIT OR Apache-2.0
//! [`LiftContext`]: what a CUDA source does not carry, given by the caller (split out of `context.rs`, ROADMAP U39 slice C2).

use super::StructLayout;
use unpopped::exec::LaunchShape;
use unpopped::kernel::{SampleAddress, SampleFilter};

/// A value the caller binds to a kernel scalar parameter ([`LiftContext::with_param_value`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParamValue {
    /// For an integer or `bool` parameter.
    Int(i64),
    /// For a `float` or `double` parameter.
    Float(f64),
}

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
    /// Buffer parameters and the alignment in bytes the CALLER states for each (ROADMAP U115). It is the caller's claim: the
    /// launcher must pass a pointer that keeps it, and nothing in the lifted kernel checks it.
    pub buffer_alignments: Vec<(String, u32)>,
    /// Template **type** arguments of the kernel (`T` is `float`), by parameter name (ROADMAP U19 census slice 1).
    pub type_args: Vec<(String, String)>,
    /// Template **non-type** arguments of the kernel (`N` is `128`, `kCausal` is `1`), by parameter name.
    pub const_args: Vec<(String, i64)>,
    /// Values the caller binds to the kernel's own scalar PARAMETERS, by name (`with_param_value`).
    pub param_values: Vec<(String, ParamValue)>,
    /// Include files the caller supplies, by the exact name the source writes (`#include "baracuda_loss.cuh"` is `baracuda_loss.cuh`).
    pub includes: Vec<(String, String)>,
    /// Memory layouts of C structs the CALLER states (`sizeof` and `offsetof` from its own compiler), by struct name. The walker
    /// never derives a layout: a struct read through a pointer into a byte buffer lifts only with one of these (ROADMAP U38d).
    pub struct_layouts: Vec<(String, StructLayout)>,
    /// Texture objects (`cudaTextureObject_t` parameters) the CALLER describes, by parameter name: the host sets the dimension, the
    /// filter and the address mode when it builds the object, so the source does not carry them.
    pub textures: Vec<(String, TextureSpec)>,
    /// Surface objects (`cudaSurfaceObject_t` parameters) the CALLER describes, by parameter name: the host sets the dimension
    /// and the texel type when it builds the object.
    pub surfaces: Vec<(String, SurfaceSpec)>,
}

/// What the host states about one surface object: its dimension and the type of its texels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceSpec {
    /// One or two.
    pub rank: u8,
    /// The element type of the buffer the surface writes.
    pub texel: unpopped_vocab::ElementKind,
}

/// What the host states about one texture object: its dimension, how texels combine and what an index outside the buffer names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureSpec {
    /// One or two.
    pub rank: u8,
    /// Nearest or linear.
    pub filter: SampleFilter,
    /// What an index outside the buffer names.
    pub address: SampleAddress,
    /// A layered texture: the buffer has one more dimension than `rank`, the first, naming the layer.
    pub layered: bool,
    /// The element type of the buffer the texture reads: `F32` unless the caller states another with `with_texture_texels`.
    pub texel: unpopped_vocab::ElementKind,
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
            buffer_alignments: Vec::new(),
            type_args: Vec::new(),
            const_args: Vec::new(),
            param_values: Vec::new(),
            includes: Vec::new(),
            struct_layouts: Vec::new(),
            textures: Vec::new(),
            surfaces: Vec::new(),
        }
    }

    /// The context of a kernel with no launch.
    pub(crate) fn without_launch() -> Self {
        Self {
            launch: None,
            dynamic_shared_bytes: 0,
            defines: Vec::new(),
            null_buffers: Vec::new(),
            buffer_alignments: Vec::new(),
            type_args: Vec::new(),
            const_args: Vec::new(),
            param_values: Vec::new(),
            includes: Vec::new(),
            struct_layouts: Vec::new(),
            textures: Vec::new(),
            surfaces: Vec::new(),
        }
    }

    /// With the texture object parameter `name` of `rank` dimensions (one or two) read with `filter` and `address`.
    #[must_use]
    pub fn with_texture(
        mut self,
        name: impl Into<String>,
        rank: u8,
        filter: SampleFilter,
        address: SampleAddress,
    ) -> Self {
        self.textures.push((
            name.into(),
            TextureSpec {
                rank,
                filter,
                address,
                layered: false,
                texel: unpopped_vocab::ElementKind::F32,
            },
        ));
        self
    }

    /// With the **layered** texture object parameter `name`: `rank` dimensions (one or two) per layer, and a buffer whose first
    /// dimension is the layer. The layer is never filtered; `filter` and `address` apply to the coordinates.
    #[must_use]
    pub fn with_layered_texture(
        mut self,
        name: impl Into<String>,
        rank: u8,
        filter: SampleFilter,
        address: SampleAddress,
    ) -> Self {
        self.textures.push((
            name.into(),
            TextureSpec {
                rank,
                filter,
                address,
                layered: true,
                texel: unpopped_vocab::ElementKind::F32,
            },
        ));
        self
    }

    /// States the element type of the texels texture `name` holds (`F16`, `Bf16`, `Fp8E4M3FN` or `Fp8E5M2` lift; a read of any
    /// of them is an exact widening to `float`). It changes the texture `name` already described; none described: no change.
    #[must_use]
    pub fn with_texture_texels(mut self, name: &str, texel: unpopped_vocab::ElementKind) -> Self {
        for (n, spec) in &mut self.textures {
            if n == name {
                spec.texel = texel;
            }
        }
        self
    }

    /// With the surface object parameter `name` of `rank` dimensions (one to three) whose texels are `texel`.
    #[must_use]
    pub fn with_surface(
        mut self,
        name: impl Into<String>,
        rank: u8,
        texel: unpopped_vocab::ElementKind,
    ) -> Self {
        self.surfaces
            .push((name.into(), SurfaceSpec { rank, texel }));
        self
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

    /// With the buffer parameter `name` passed at an address that is a multiple of `bytes`. A source that rounds an element's
    /// address down to its 32-bit word lifts only with a multiple of 4 here; otherwise the lifted kernel would not be the
    /// source's when the buffer starts in the middle of a word.
    #[must_use]
    pub fn with_buffer_alignment(mut self, name: impl Into<String>, bytes: u32) -> Self {
        self.buffer_alignments.push((name.into(), bytes));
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

    /// With the kernel's scalar parameter `name` bound to `value` for this lift: the body reads the constant, not the argument
    /// (the parameter stays in the signature, so every other parameter keeps its position). An integer value binds an integer
    /// parameter, a float value a float parameter; any other pairing, or a name that is no scalar parameter, declines by name.
    #[must_use]
    pub fn with_param_value(mut self, name: impl Into<String>, value: ParamValue) -> Self {
        self.param_values.push((name.into(), value));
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

    /// With the C struct `name` laid out as `layout` (the caller's `sizeof` and `offsetof`; **the walker never derives one**). The
    /// same name given twice with different layouts, or a layout that is not self-consistent ([`StructLayout::validate`]),
    /// declines the lift by name.
    #[must_use]
    pub fn with_struct_layout(mut self, name: impl Into<String>, layout: StructLayout) -> Self {
        self.struct_layouts.push((name.into(), layout));
        self
    }

    /// Checks every supplied struct layout.
    pub(in crate::kernel_body) fn validate_layouts(&self) -> Result<(), String> {
        for (i, (name, layout)) in self.struct_layouts.iter().enumerate() {
            layout
                .validate()
                .map_err(|why| format!("the struct layout `{name}`: {why}"))?;
            if self.struct_layouts[..i]
                .iter()
                .any(|(n, l)| n == name && l != layout)
            {
                return Err(format!(
                    "the struct layout `{name}` was supplied twice with different layouts"
                ));
            }
        }
        Ok(())
    }

    /// With the macro `name` defined as `value` (a flag such as `FOO` is `1`).
    #[must_use]
    pub fn with_define(mut self, name: impl Into<String>, value: i64) -> Self {
        self.defines.push((name.into(), value));
        self
    }
}
