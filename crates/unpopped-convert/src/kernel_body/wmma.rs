// SPDX-License-Identifier: MIT OR Apache-2.0
//! The warp-level matrix fragment API (`fragment`, `fill_fragment`, `load_matrix_sync`, `mma_sync`, `store_matrix_sync`) for
//! one case: a 16x16x16 tile of `half` inputs and a `float` accumulator, on a launch whose subgroup is 32 lanes. Every other
//! shape, element type or layout declines by name.
//!
//! A fragment is a name for the lane-private registers of the dense `m16n8k16` atom (`MmaAtom::nvidia_m16n8k16_f16_f32`): `A`
//! is one fragment, and `B`, `C` and `D` are two each, one per half of the 16 columns. `mma_sync` is two separate `Stmt::Mma`,
//! one per half; they are never merged and neither reuses the other's operands. A load or store moves each register to or from
//! the matrix element the atom's own lane map names, so the per-lane mapping is used here and never leaves the walker.

use super::pointer::PBase;
use super::scalars::plain_count;
use super::structs::ArrSize;
use super::{R, Walker, text};
use tree_sitter::Node;
use unpopped::exec::{AllocDecl, ExecId, Extent, MemorySpace};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{Place, Stmt};
use unpopped::mma::MmaAtom;
use unpopped_vocab::ElementKind as E;

/// The side of the product a fragment holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    A,
    B,
    Acc,
}

/// A declared fragment: its role, whether `A`/`B` are read column-major, and its `Private` allocations (one for `A`, two for
/// the others).
#[derive(Clone)]
pub(super) struct Frag {
    role: Role,
    col_major: bool,
    allocs: Vec<u32>,
}

/// The template arguments of a `fragment<...>` type, or `None` when `t` is not one.
fn fragment_args(t: &str) -> Option<Vec<String>> {
    let t: String = t.split_whitespace().collect();
    let t = t.strip_prefix("nvcuda::").unwrap_or(&t);
    let inner = t.strip_prefix("wmma::fragment<")?.strip_suffix('>')?;
    Some(inner.split(',').map(str::to_string).collect())
}

fn unqualified(a: &str) -> &str {
    let a = a.trim();
    let a = a.strip_prefix("nvcuda::").unwrap_or(a);
    a.strip_prefix("wmma::").unwrap_or(a)
}

fn int(v: i64) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), E::I64)
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(b))
}

/// `r0 + dg * gid + dt * tig` as the atom's lane map gives row or column of fragment value `value`, checked on all 32 lanes;
/// `None` when the map is not of that form.
fn affine(
    atom: &MmaAtom,
    which: usize,
    value: u32,
    pick: fn(u32) -> u32,
) -> Option<(i64, i64, i64)> {
    let at = |lane: u32| -> Option<i64> { Some(i64::from(pick(atom.id(which, lane, value)?))) };
    let base = at(0)?;
    let dg = at(4)? - base;
    let dt = at(1)? - base;
    (0..32u32)
        .all(|l| at(l) == Some(base + dg * i64::from(l / 4) + dt * i64::from(l % 4)))
        .then_some((base, dg, dt))
}

fn row_of(id: u32) -> u32 {
    id % 16
}

fn col_of(id: u32) -> u32 {
    id / 16
}

impl Walker<'_, '_> {
    /// `wmma::fragment<...> name;` (one or more names), or `None` when the declared type is not a fragment.
    pub(super) fn wmma_declaration(&mut self, n: Node<'_>) -> Option<R<()>> {
        let args = fragment_args(text(n.child_by_field_name("type")?, self.src))?;
        Some(self.wmma_declare(n, &args))
    }

    fn wmma_count(&mut self, a: &str, at: Node<'_>) -> R<u32> {
        let a = a.trim();
        let size = plain_count(a).map_or_else(|| ArrSize::Named(a.to_string()), ArrSize::Lit);
        self.arr_count(&size, at)
    }

    fn wmma_declare(&mut self, n: Node<'_>, args: &[String]) -> R<()> {
        let role = match unqualified(&args[0]) {
            "matrix_a" => Role::A,
            "matrix_b" => Role::B,
            "accumulator" => Role::Acc,
            other => return self.not_yet(n, format!("a fragment of use `{other}`")),
        };
        let want = if role == Role::Acc { 5 } else { 6 };
        if args.len() != want {
            return self.not_yet(n, "a fragment with these template arguments");
        }
        let mut shape = [0u32; 3];
        for (s, a) in shape.iter_mut().zip(&args[1..4]) {
            *s = self.wmma_count(a, n)?;
        }
        let elem = args[4].trim();
        let elem_ok = if role == Role::Acc {
            elem == "float"
        } else {
            matches!(elem, "__half" | "half")
        };
        if shape != [16, 16, 16] || !elem_ok {
            return self.not_yet(
                n,
                format!(
                    "a fragment of shape {}x{}x{} over `{elem}`: only 16x16x16 with `half` inputs and a `float` accumulator lifts",
                    shape[0], shape[1], shape[2]
                ),
            );
        }
        let col_major = match args.get(5).map(|a| unqualified(a)) {
            None | Some("row_major") => false,
            Some("col_major") => true,
            Some(other) => return self.not_yet(n, format!("the fragment layout `{other}`")),
        };
        let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
        let (stem, ty, which, count) = match role {
            Role::A => ("wmma_a", E::F16, 0, 1),
            Role::B => ("wmma_b", E::F16, 1, 2),
            Role::Acc => ("wmma_c", E::F32, 2, 2),
        };
        let mut c = n.walk();
        let names: Vec<Node<'_>> = n.children_by_field_name("declarator", &mut c).collect();
        let mut declared = Vec::new();
        for d in names {
            if d.kind() != "identifier" {
                return self.not_yet(d, "a fragment declared with an initialiser or as an array");
            }
            let allocs = (0..count)
                .map(|_| self.wmma_alloc(d, stem, ty, atom.values(which)))
                .collect();
            declared.push((
                text(d, self.src).to_string(),
                Frag {
                    role,
                    col_major,
                    allocs,
                },
            ));
        }
        self.frags.extend(declared);
        Ok(())
    }

    fn wmma_alloc(&mut self, e: Node<'_>, stem: &str, ty: E, len: u32) -> u32 {
        let name = format!("{stem}{}_{}", self.allocs.len(), Self::line(e));
        self.allocs.push(AllocDecl::new(
            name,
            MemorySpace::Private,
            ty,
            Extent::Static(len),
        ));
        u32::try_from(self.allocs.len() - 1).unwrap_or(u32::MAX)
    }

    fn frag_arg(&self, a: Node<'_>) -> R<Frag> {
        match self.frags.get(text(a, self.src)) {
            Some(f) => Ok(f.clone()),
            None => self.not_yet(a, "a fragment operand that is not a declared fragment"),
        }
    }

    /// A statement-level call of one of the fragment functions, or `None` when it names no declared fragment.
    pub(super) fn wmma_statement(
        &mut self,
        call: Node<'_>,
        written: &str,
        out: &mut Vec<Stmt>,
    ) -> Option<R<()>> {
        let name = written.rsplit("::").next().unwrap_or(written).trim();
        if !matches!(
            name,
            "fill_fragment" | "load_matrix_sync" | "store_matrix_sync" | "mma_sync"
        ) {
            return None;
        }
        let args = self.call_args(call);
        let names_one = args
            .iter()
            .any(|a| self.frags.contains_key(text(*a, self.src)));
        if !names_one {
            return None;
        }
        Some(match (name, args.len()) {
            ("fill_fragment", 2) => self.wmma_fill(call, &args, out),
            ("load_matrix_sync", 3 | 4) => self.wmma_move(call, &args, false, out),
            ("store_matrix_sync", 4) => self.wmma_move(call, &args, true, out),
            ("mma_sync", 4) => self.wmma_mma(call, &args, out),
            _ => self.not_yet(call, format!("`{name}` with these arguments")),
        })
    }

    fn wmma_fill(&mut self, call: Node<'_>, args: &[Node<'_>], out: &mut Vec<Stmt>) -> R<()> {
        let f = self.frag_arg(args[0])?;
        let ty = if f.role == Role::Acc { E::F32 } else { E::F16 };
        let (v, vt) = self.expr(args[1])?;
        let v = self.convert(v, vt, ty, call)?;
        self.flush(out);
        let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
        let which = match f.role {
            Role::A => 0,
            Role::B => 1,
            Role::Acc => 2,
        };
        for &alloc in &f.allocs {
            for i in 0..atom.values(which) {
                out.push(Stmt::Store {
                    place: Place::Alloc {
                        alloc,
                        index: ScalarExpr::ConstInt(i128::from(i), E::U32),
                    },
                    value: v.clone(),
                });
            }
        }
        Ok(())
    }

    /// `load_matrix_sync(frag, ptr, ld[, layout])` and `store_matrix_sync(ptr, frag, ld, layout)`.
    fn wmma_move(
        &mut self,
        call: Node<'_>,
        args: &[Node<'_>],
        store: bool,
        out: &mut Vec<Stmt>,
    ) -> R<()> {
        let (fi, pi) = if store { (1, 0) } else { (0, 1) };
        let f = self.frag_arg(args[fi])?;
        if store && f.role != Role::Acc {
            return self.not_yet(call, "a store of a fragment that is not an accumulator");
        }
        // an accumulator names its memory layout in the call, an operand in its type
        let col_major = if f.role == Role::Acc {
            match args.get(3).map(|a| unqualified(text(*a, self.src))) {
                Some("mem_row_major") => false,
                Some("mem_col_major") => true,
                _ => return self.not_yet(call, "an accumulator transfer without a stated layout"),
            }
        } else if args.len() == 3 {
            f.col_major
        } else {
            return self.not_yet(call, "a layout argument on an operand fragment load");
        };
        let ty = if f.role == Role::Acc { E::F32 } else { E::F16 };
        let Some(p) = self.ptr_expr(args[pi])? else {
            return self.not_yet(
                args[pi],
                "a fragment transfer through something that is not a pointer",
            );
        };
        if p.pointee != ty || p.lanes != 1 || p.strukt.is_some() || p.boolean {
            return self.not_yet(
                args[pi],
                "a fragment transfer through a pointer of another element type",
            );
        }
        let (ld, lt) = self.expr(args[2])?;
        let ld = self.convert(ld, lt, E::I64, call)?;
        self.flush(out);
        let lane = self.convert(ScalarExpr::Exec(ExecId::LaneId), E::U32, E::I64, call)?;
        let gid = self.pin_offset(
            ScalarExpr::Div(Box::new(lane.clone()), Box::new(int(4))),
            out,
        );
        let tig = self.pin_offset(
            ScalarExpr::Sub(Box::new(lane), Box::new(mul(gid.clone(), int(4)))),
            out,
        );
        let ld = self.pin_offset(ld, out);
        let size = if ty == E::F32 { 4 } else { 2 };
        let atom = MmaAtom::nvidia_m16n8k16_f16_f32();
        let which = match f.role {
            Role::A => 0,
            Role::B => 1,
            Role::Acc => 2,
        };
        for (half, &alloc) in f.allocs.iter().enumerate() {
            for v in 0..atom.values(which) {
                let (Some(r), Some(c)) = (
                    affine(&atom, which, v, row_of),
                    affine(&atom, which, v, col_of),
                ) else {
                    return self.not_yet(call, "an atom lane map that is not affine in the lane");
                };
                let at = |(b, dg, dt): (i64, i64, i64), shift: i64| {
                    add(
                        add(int(b + shift), mul(int(dg), gid.clone())),
                        mul(int(dt), tig.clone()),
                    )
                };
                let row = at(r, 0);
                let col = at(c, 8 * i64::try_from(half).unwrap_or(0));
                let index = if col_major {
                    add(mul(col, ld.clone()), row)
                } else {
                    add(mul(row, ld.clone()), col)
                };
                let off = add(p.off.clone(), mul(index, int(size)));
                let place = match p.base {
                    PBase::Buffer(buffer) => Place::Raw {
                        buffer,
                        byte_offset: off,
                        elem: ty,
                    },
                    PBase::Alloc(a) => Place::AllocRaw {
                        alloc: a,
                        byte_offset: off,
                        elem: ty,
                    },
                    PBase::Loaded(_) => {
                        return self
                            .not_yet(args[pi], "a fragment transfer through a loaded pointer");
                    }
                };
                let slot = Place::Alloc {
                    alloc,
                    index: ScalarExpr::ConstInt(i128::from(v), E::U32),
                };
                let local = self.new_local(ty);
                if store {
                    out.push(Stmt::Load { local, place: slot });
                    out.push(Stmt::Store {
                        place,
                        value: ScalarExpr::Local(local),
                    });
                } else {
                    out.push(Stmt::Load { local, place });
                    out.push(Stmt::Store {
                        place: slot,
                        value: ScalarExpr::Local(local),
                    });
                }
            }
        }
        Ok(())
    }

    /// `mma_sync(d, a, b, c)`: one `Stmt::Mma` for each half of the columns.
    fn wmma_mma(&mut self, call: Node<'_>, args: &[Node<'_>], out: &mut Vec<Stmt>) -> R<()> {
        let [d, a, b, c] = [0, 1, 2, 3].map(|i| self.frag_arg(args[i]));
        let (d, a, b, c) = (d?, a?, b?, c?);
        if (d.role, a.role, b.role, c.role) != (Role::Acc, Role::A, Role::B, Role::Acc) {
            return self.not_yet(
                call,
                "`mma_sync` operands that are not (accumulator, a, b, accumulator)",
            );
        }
        for half in 0..2 {
            out.push(Stmt::Mma {
                atom: MmaAtom::nvidia_m16n8k16_f16_f32(),
                a: a.allocs[0],
                b: b.allocs[half],
                c: c.allocs[half],
                d: d.allocs[half],
                extra: Vec::new(),
            });
        }
        Ok(())
    }
}
