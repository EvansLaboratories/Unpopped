// SPDX-License-Identifier: MIT OR Apache-2.0
//! Surface writes (ROADMAP U21): a `cudaSurfaceObject_t` parameter with `surf1Dwrite(v, s, x)`, `surf2Dwrite(v, s, x, y)` and `surf3Dwrite(v, s, x, y, z)`.
//!
//! A surface parameter is a write-only buffer of the rank and texel type the caller states through `LiftContext::with_surface`
//! (the host sets both when it builds the object). The write is an ordinary linear store: `surf1Dwrite` stores `v` at byte `x`
//! of the buffer (a byte offset, as in the source), `surf2Dwrite` stores it at `[y, x / sizeof(texel)]` and `surf3Dwrite` at `[z, y, x / sizeof(texel)]`, which need `x`
//! written as `i * sizeof(T)` or `i * N` with `N` the texel size. An index outside the buffer traps, as for any buffer.
//!
//! A write with a boundary-mode argument (`cudaBoundaryModeTrap`, `Clamp` or `Zero`, named as written) is `Stmt::SurfaceStore`, whose
//! coordinates count elements, so `surf1Dwrite` needs `x` written the same way. The reference interpreter refuses that statement and
//! only an NVIDIA emitter lowers it. The other surface forms and every read decline by name.

use super::context::SurfaceSpec;
use super::pointer::byte_size;
use super::{PShape, R, Sym, Walker, text};
use tree_sitter::Node;
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Place, Stmt, SurfaceBoundary};
use unpopped::types::int_range;
use unpopped_vocab::ElementKind as E;

/// Surface forms that decline by name.
const OTHER_FORMS: &[&str] = &[
    "surf1DLayeredwrite",
    "surf2DLayeredwrite",
    "surfCubemapwrite",
    "surfCubemapLayeredwrite",
    "surf1Dread",
    "surf2Dread",
    "surf3Dread",
    "surf1DLayeredread",
    "surf2DLayeredread",
    "surfCubemapread",
    "surfCubemapLayeredread",
];

impl Walker<'_, '_> {
    /// The parameter `p` when it is a surface object (`cudaSurfaceObject_t s`), or `None` when it is not one.
    pub(super) fn surface_parameter(&self, p: Node<'_>) -> Option<R<(String, PShape)>> {
        let ty = text(p.child_by_field_name("type")?, self.src).trim();
        if ty.strip_prefix("const ").map_or(ty, str::trim) != "cudaSurfaceObject_t" {
            return None;
        }
        let d = p.child_by_field_name("declarator")?;
        if d.kind() != "identifier" {
            return Some(self.not_yet(d, "a surface object parameter that is not a plain name"));
        }
        let name = text(d, self.src).to_string();
        Some(
            self.surface_spec(d, &name)
                .map(|spec| (name, PShape::Surface(spec))),
        )
    }

    fn surface_spec(&self, at: Node<'_>, name: &str) -> R<SurfaceSpec> {
        let Some(spec) = self.surfaces.get(name).copied() else {
            return self.not_yet(
                at,
                format!("the dimension and texel type of surface `{name}` are not stated"),
            );
        };
        if !matches!(spec.rank, 1..=3) {
            return self.not_yet(
                at,
                format!(
                    "surface `{name}` of {} dimensions (one to three only)",
                    spec.rank
                ),
            );
        }
        if byte_size(spec.texel).is_none_or(|s| s == 0) || spec.texel == E::Bool {
            return self.not_yet(at, format!("surface `{name}` of {:?} texels", spec.texel));
        }
        Ok(spec)
    }

    /// `surf1Dwrite(v, s, x)` or `surf2Dwrite(v, s, x, y)` as a statement; `None` when `callee` is no surface form.
    pub(super) fn surface_statement(
        &mut self,
        e: Node<'_>,
        callee: &str,
        out: &mut Vec<Stmt>,
    ) -> Option<R<()>> {
        let (form, rest) = callee
            .split_once('<')
            .map_or((callee, None), |(f, r)| (f, Some(r)));
        let form = form.trim();
        if OTHER_FORMS.contains(&form) {
            return Some(self.not_yet(
                e,
                format!("`{form}`, a surface form other than `surf1Dwrite`, `surf2Dwrite` and `surf3Dwrite`"),
            ));
        }
        let dims: usize = match form {
            "surf1Dwrite" => 1,
            "surf2Dwrite" => 2,
            "surf3Dwrite" => 3,
            _ => return None,
        };
        let elem = rest.and_then(|r| r.strip_suffix('>')).map(str::trim);
        Some(self.surface_write(e, (form, elem), dims, out))
    }

    fn surface_write(
        &mut self,
        e: Node<'_>,
        (form, elem): (&str, Option<&str>),
        dims: usize,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let args = self.call_args(e);
        let boundary = match args.get(dims + 2) {
            Some(&m) if args.len() == dims + 3 => Some(self.surface_boundary(form, m)?),
            _ => None,
        };
        if boundary.is_none() && args.len() != dims + 2 {
            return self.not_yet(e, format!("`{form}` with {} argument(s)", args.len()));
        }
        let (buffer, spec) = self.surface_named(args[1])?;
        if usize::from(spec.rank) != dims {
            return self.not_yet(
                e,
                format!("`{form}` on a surface of {} dimension(s)", spec.rank),
            );
        }
        if let Some(t) = elem
            && self.ctype(t).ok() != Some(spec.texel)
        {
            return self.not_yet(
                e,
                format!("`{form}<{t}>` on a surface of {:?} texels", spec.texel),
            );
        }
        let (v, vt) = self.expr(args[0])?;
        let value = self.convert_c(v, (vt, spec.texel), false, args[0])?;
        let stmt = match boundary {
            None => Stmt::Store {
                place: self.surface_place(&args, buffer, spec)?,
                value,
            },
            Some(boundary) => Stmt::SurfaceStore {
                buffer,
                coords: self.surface_coords(&args, spec)?,
                layer: None,
                value: vec![value],
                boundary,
            },
        };
        self.flush(out);
        out.push(stmt);
        Ok(())
    }

    /// The boundary mode `arg` names: one of CUDA's three enumerators written by name, not a variable or an expression.
    fn surface_boundary(&self, form: &str, arg: Node<'_>) -> R<SurfaceBoundary> {
        let name = text(arg, self.src);
        let mode = match name {
            "cudaBoundaryModeTrap" => Some(SurfaceBoundary::Trap),
            "cudaBoundaryModeClamp" => Some(SurfaceBoundary::Clamp),
            "cudaBoundaryModeZero" => Some(SurfaceBoundary::Zero),
            _ => None,
        };
        match mode {
            Some(mode) if arg.kind() == "identifier" && self.lookup(name).is_none() => Ok(mode),
            _ => self.not_yet(
                arg,
                format!("`{form}` with a boundary mode that is not one of the three named ones"),
            ),
        }
    }

    /// The place a write to surface `buffer` with the call arguments `args` stores to.
    fn surface_place(&mut self, args: &[Node<'_>], buffer: u32, spec: SurfaceSpec) -> R<Place> {
        let dims = usize::from(spec.rank);
        Ok(if dims == 1 {
            let (x, xt) = self.expr(args[2])?;
            if int_range(xt).is_none() {
                return self.not_yet(args[2], "a floating-point surface byte offset");
            }
            Place::Raw {
                buffer,
                byte_offset: x,
                elem: spec.texel,
            }
        } else {
            Place::Logical {
                buffer,
                coords: self.surface_coords(args, spec)?,
            }
        })
    }

    /// The element coordinates, in the buffer's order, that the call arguments `args` name on a surface of `spec`.
    fn surface_coords(&mut self, args: &[Node<'_>], spec: SurfaceSpec) -> R<Vec<ScalarExpr>> {
        let dims = usize::from(spec.rank);
        let size = byte_size(spec.texel).unwrap_or(1);
        let Some(index) = self.texel_index(args[2], size) else {
            return self.not_yet(
                args[2],
                "a surface x coordinate that is not written as `i * sizeof(T)` of the texel size",
            );
        };
        let (x, xt) = self.expr(index)?;
        // the later coordinates name the outer dimensions, so the buffer takes them last-written first
        let mut coords = vec![x];
        for &a in &args[3..dims + 2] {
            let (c, ct) = self.expr(a)?;
            if int_range(ct).is_none() {
                return self.not_yet(a, "a floating-point surface coordinate");
            }
            coords.insert(0, c);
        }
        if int_range(xt).is_none() {
            return self.not_yet(args[2], "a floating-point surface coordinate");
        }
        Ok(coords)
    }

    /// `i` of `i * size` (either order, `size` as `sizeof(T)` or a literal, parentheses allowed); `None` for any other shape.
    fn texel_index<'n>(&self, n: Node<'n>, size: i64) -> Option<Node<'n>> {
        let mut n = n;
        while n.kind() == "parenthesized_expression" {
            n = n.named_child(0)?;
        }
        if n.kind() != "binary_expression" {
            return None;
        }
        let op = n.child_by_field_name("operator")?;
        if text(op, self.src).trim() != "*" {
            return None;
        }
        let (l, r) = (
            n.child_by_field_name("left")?,
            n.child_by_field_name("right")?,
        );
        let is_size = |x: Node<'_>| match x.kind() {
            "sizeof_expression" => matches!(
                self.sizeof_expr(x),
                Ok((unpopped::ir::ScalarExpr::ConstInt(v, _), _)) if v == i128::from(size)
            ),
            "number_literal" => text(x, self.src).trim().parse::<i64>() == Ok(size),
            _ => false,
        };
        if is_size(r) {
            Some(l)
        } else if is_size(l) {
            Some(r)
        } else {
            None
        }
    }

    fn surface_named(&self, arg: Node<'_>) -> R<(u32, SurfaceSpec)> {
        let found = (arg.kind() == "identifier")
            .then(|| self.lookup(text(arg, self.src)))
            .flatten();
        if let Some(Sym::Buffer(buffer, _)) = found
            && let Some(spec) = self.surface_buffers.get(&buffer)
        {
            return Ok((buffer, *spec));
        }
        self.not_yet(
            arg,
            "a surface write to something other than a surface parameter",
        )
    }
}
