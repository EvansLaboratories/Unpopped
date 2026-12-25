// SPDX-License-Identifier: MIT OR Apache-2.0
//! Texture reads (ROADMAP U21, slice 1): a `cudaTextureObject_t` parameter, `tex1Dfetch<float>`, `tex1D<float>`,
//! `tex2D<float>`, `tex3D<float>`, `tex1DLayered<float>` and `tex2DLayered<float>` (the layer is the last argument and the buffer's first dimension).
//!
//! A texture parameter is a read-only buffer parameter (`F32` unless the caller states `F16`, `Bf16` or an 8-bit float texel type) of the rank the caller states. The source does not carry the
//! dimension, the filter or the address mode (the host sets them when it builds the object), so the caller gives all three
//! through `LiftContext::with_texture`, once per texture; a texture it does not describe declines by name. `tex1Dfetch` is an
//! ordinary indexed load; `tex1D` and `tex2D` are `Stmt::Sample` over the buffer, in the texel-unit coordinates that statement
//! documents (`tex2D(t, x, y)` is `[y, x]` of a row-major buffer: `x` is the last dimension). Only the clamp address mode lifts. Every other form declines by name, and nothing here spells a texture API.

use super::context::TextureSpec;
use super::{PShape, R, Sym, Walker, text};
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Place, SampleAddress, Stmt};
use unpopped::types::int_range;
use unpopped_vocab::ElementKind as E;

/// The integer texel types a `tex1Dfetch<T>` returns as they are.
fn is_int_texel(e: E) -> bool {
    matches!(e, E::I8 | E::U8 | E::I16 | E::U16 | E::I32 | E::U32)
}

/// Texture forms that decline by name.
const OTHER_FORMS: &[&str] = &[
    "texCubemap",
    "texCubemapLayered",
    "tex1DLod",
    "tex2DLod",
    "tex3DLod",
    "tex1DGrad",
    "tex2DGrad",
    "tex3DGrad",
    "tex1DLayeredLod",
    "tex2DLayeredLod",
    "tex1DLayeredGrad",
    "tex2DLayeredGrad",
    "texCubemapLod",
    "texCubemapGrad",
    "tex2Dgather",
];

impl Walker<'_, '_> {
    /// The parameter `p` when it is a texture object (`cudaTextureObject_t t`), or `None` when it is not one.
    pub(super) fn texture_parameter(&self, p: Node<'_>) -> Option<R<(String, PShape)>> {
        let ty = text(p.child_by_field_name("type")?, self.src).trim();
        if ty.strip_prefix("const ").map_or(ty, str::trim) != "cudaTextureObject_t" {
            return None;
        }
        let d = p.child_by_field_name("declarator")?;
        if d.kind() != "identifier" {
            return Some(self.not_yet(d, "a texture object parameter that is not a plain name"));
        }
        let name = text(d, self.src).to_string();
        Some(
            self.texture_spec(d, &name)
                .map(|spec| (name, PShape::Texture(spec))),
        )
    }

    /// What the caller states about texture `name`, when the lift can take it.
    fn texture_spec(&self, at: Node<'_>, name: &str) -> R<TextureSpec> {
        let Some(spec) = self.textures.get(name).copied() else {
            return self.not_yet(
                at,
                format!(
                    "the dimension, filter and address mode of texture `{name}` are not stated"
                ),
            );
        };
        if spec.layered && spec.rank == 3 {
            return self.not_yet(
                at,
                format!("texture `{name}` that is layered and three-dimensional"),
            );
        }
        if !matches!(spec.rank, 1..=3) {
            return self.not_yet(
                at,
                format!(
                    "texture `{name}` of {} dimensions (one to three only)",
                    spec.rank
                ),
            );
        }
        if !matches!(
            spec.texel,
            E::F32 | E::F16 | E::Bf16 | E::Fp8E4M3FN | E::Fp8E5M2
        ) && !is_int_texel(spec.texel)
        {
            return self.not_yet(
                at,
                format!(
                    "texture `{name}` of {:?} texels (float or 8, 16 or 32-bit integer texels only)",
                    spec.texel
                ),
            );
        }
        if spec.address != SampleAddress::Clamp {
            return self.not_yet(
                at,
                format!("texture `{name}` with an address mode other than clamp"),
            );
        }
        Ok(spec)
    }

    /// `tex1Dfetch<float>(t, i)`, `tex1D<float>(t, x)` or `tex2D<float>(t, x, y)`; `None` when `name` is none of the forms
    /// lifted or declined here.
    pub(super) fn texture_call(&mut self, n: Node<'_>, name: &str) -> Option<R<(ScalarExpr, E)>> {
        let (form, rest) = name.split_once('<')?;
        let form = form.trim();
        if OTHER_FORMS.contains(&form) {
            return Some(self.not_yet(
                n,
                format!(
                    "`{form}`, a texture form other than `tex1Dfetch`, `tex1D`, `tex2D` and `tex3D`"
                ),
            ));
        }
        let dims = match form {
            "tex1Dfetch" | "tex1D" | "tex1DLayered" => 1,
            "tex2D" | "tex2DLayered" => 2,
            "tex3D" => 3,
            _ => return None,
        };
        let elem = rest.strip_suffix('>')?.trim();
        Some(self.texture_read(n, (form, elem), dims))
    }

    fn texture_read(
        &mut self,
        n: Node<'_>,
        (form, elem): (&str, &str),
        dims: usize,
    ) -> R<(ScalarExpr, E)> {
        let int_elem = self.ctype(elem).ok().filter(|&e| is_int_texel(e));
        if elem != "float" && int_elem.is_none() {
            return self.not_yet(
                n,
                format!("`{form}<{elem}>`, a texture read of other than `float` or a 8, 16 or 32-bit integer"),
            );
        }
        let args = self.call_args(n);
        let layered = form.ends_with("Layered");
        if args.len() != dims + 1 + usize::from(layered) {
            return self.not_yet(n, format!("`{form}` with {} argument(s)", args.len()));
        }
        let (buffer, spec) = self.texture_named(args[0])?;
        if usize::from(spec.rank) != dims || spec.layered != layered {
            return self.not_yet(
                n,
                format!(
                    "`{form}` on a {}texture of {} dimension(s)",
                    if spec.layered { "layered " } else { "" },
                    spec.rank
                ),
            );
        }
        self.check_texel_type(n, (form, elem), int_elem, &spec)?;
        let local = self.new_local(if form == "tex1Dfetch" {
            spec.texel
        } else {
            E::F32
        });
        let stmt = if form == "tex1Dfetch" {
            self.fetch_stmt(local, buffer, args[1])?
        } else {
            self.sample_stmt(local, (buffer, &spec), &args[1..], layered)?
        };
        self.hoisted.push(stmt);
        // a `Sample` result is always `F32`; a fetch loads the texel type and widens it
        if let Some(e) = int_elem {
            return Ok((ScalarExpr::Local(local), e));
        }
        if form == "tex1Dfetch" && spec.texel != E::F32 {
            let wide = self.convert_c(ScalarExpr::Local(local), (spec.texel, E::F32), false, n)?;
            return Ok((wide, E::F32));
        }
        Ok((ScalarExpr::Local(local), E::F32))
    }

    /// A read of an integer type is the texel itself, so it must be `tex1Dfetch` of a texture of that type; a `float` read of an
    /// integer texture is a normalised float in the source, which is not a widening.
    fn check_texel_type(
        &self,
        n: Node<'_>,
        (form, elem): (&str, &str),
        int_elem: Option<E>,
        spec: &TextureSpec,
    ) -> R<()> {
        if let Some(e) = int_elem
            && (form != "tex1Dfetch" || spec.texel != e)
        {
            return self.not_yet(
                n,
                format!("`{form}<{elem}>` on a texture of {:?} texels (an integer read is `tex1Dfetch` of the stated type only)", spec.texel),
            );
        }
        if int_elem.is_none() && is_int_texel(spec.texel) {
            return self.not_yet(
                n,
                format!("`{form}<float>` on a texture of {:?} texels (the source reads a normalised float, which is not a widening)", spec.texel),
            );
        }
        Ok(())
    }

    /// `tex1Dfetch(t, i)`: a load of the texel at an integer index.
    fn fetch_stmt(&mut self, local: u32, buffer: u32, index: Node<'_>) -> R<Stmt> {
        let (index_expr, it) = self.expr(index)?;
        if int_range(it).is_none() {
            return self.not_yet(index, "a floating-point `tex1Dfetch` index");
        }
        let place = Place::Logical {
            buffer,
            coords: vec![index_expr],
        };
        Ok(Stmt::Load { local, place })
    }

    /// `tex2D(t, x, y)` and the other sampled forms: `rest` is the coordinates, then the layer of a layered texture.
    fn sample_stmt(
        &mut self,
        local: u32,
        (buffer, spec): (u32, &TextureSpec),
        rest: &[Node<'_>],
        layered: bool,
    ) -> R<Stmt> {
        let (coords, layer) = if layered {
            let (last, coord_args) = rest
                .split_last()
                .expect("a layered read has a layer argument");
            let (index, it) = self.expr(*last)?;
            if int_range(it).is_none() {
                return self.not_yet(*last, "a floating-point texture layer");
            }
            (self.sample_coords(coord_args)?, Some(index))
        } else {
            (self.sample_coords(rest)?, None)
        };
        Ok(Stmt::Sample {
            local,
            buffer,
            coords,
            filter: spec.filter,
            address: spec.address,
            layer,
        })
    }

    /// The `F32` coordinates `args` name, in the order of a row-major buffer: `tex2D(t, x, y)` names the column first, and the
    /// buffer takes its coordinates row first.
    fn sample_coords(&mut self, args: &[Node<'_>]) -> R<Vec<ScalarExpr>> {
        let mut coords = Vec::with_capacity(args.len());
        for &a in args {
            let (v, t) = self.expr(a)?;
            coords.push(self.convert_c(v, (t, E::F32), false, a)?);
        }
        coords.reverse();
        Ok(coords)
    }

    /// The buffer and the stated spec of the texture parameter that `arg` names.
    fn texture_named(&self, arg: Node<'_>) -> R<(u32, TextureSpec)> {
        let found = (arg.kind() == "identifier")
            .then(|| self.lookup(text(arg, self.src)))
            .flatten();
        if let Some(Sym::Buffer(buffer, _)) = found
            && let Some(spec) = self.texture_buffers.get(&buffer)
        {
            return Ok((buffer, *spec));
        }
        self.not_yet(
            arg,
            "a texture read of something other than a texture parameter",
        )
    }
}
