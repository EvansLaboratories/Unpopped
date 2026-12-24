// SPDX-License-Identifier: MIT OR Apache-2.0
//! The store index of a 2-D or 3-D dispatch. An elementwise lift reads its index as the work-item's linear position in the whole
//! dispatch, so in such a dispatch the index is accepted only when the walker can see that it is that position:
//!
//! * the linear id (`it.get_linear_id()`, `it.get_global_linear_id()`);
//! * in a 2-D dispatch, `id0 * extent1 + id1`, `extent1` being the dispatch range's second extent;
//! * the whole id or item (`out[id]`, a multi-dimensional accessor).
//!
//! A 1-D dispatch, and a source with no multi-dimensional id or range, is not judged here.

use super::*;

/// The id types whose first template argument is the dimension count.
const ID_TYPES: &[&str] = &["id", "item", "nd_item", "h_item"];

const DECLINE: &str = "index of a 2-D or 3-D dispatch is not seen to be the work-item's linear position (the linear id, or \
                       `id0 * extent1 + id1` with the range's own second extent)";

fn text<'s>(n: Node, src: &'s str) -> &'s str {
    n.utf8_text(src.as_bytes()).unwrap_or("")
}

fn children(n: Node<'_>) -> Vec<Node<'_>> {
    let mut cursor = n.walk();
    n.named_children(&mut cursor)
        .filter(|c| c.kind() != "comment")
        .collect()
}

/// `n` and every named node under it, outermost first.
fn subtree(n: Node<'_>) -> Vec<Node<'_>> {
    let mut all = vec![n];
    let mut at = 0;
    while at < all.len() {
        all.extend(children(all[at]));
        at += 1;
    }
    all
}

/// The last `::` segment of a name, without template arguments.
fn last_segment(s: &str) -> &str {
    let head = s.split('<').next().unwrap_or(s);
    head.rsplit("::").next().unwrap_or(head).trim()
}

/// The dimension count `name<N>` states anywhere under `n`, for a `name` in `names`.
fn stated_rank(n: Node, src: &str, names: &[&str]) -> Option<u32> {
    subtree(n)
        .into_iter()
        .filter(|c| matches!(c.kind(), "template_type" | "template_function"))
        .filter_map(|c| {
            let name = last_segment(text(c.child_by_field_name("name")?, src));
            if !names.contains(&name) {
                return None;
            }
            let first = *children(c.child_by_field_name("arguments")?).first()?;
            text(first, src).parse().ok()
        })
        .max()
}

/// The identifier a declarator declares.
fn declared_name<'s>(declarator: Node, src: &'s str) -> Option<&'s str> {
    subtree(declarator)
        .into_iter()
        .find(|c| c.kind() == "identifier")
        .map(|c| text(c, src))
}

/// The extent expressions of the global range `n` builds (`range<2>(R, C)`, `range{R, C}`, the first range of an `nd_range`).
fn extents<'t>(n: Node<'t>, src: &str) -> Option<Vec<Node<'t>>> {
    let (head, args) = match n.kind() {
        "call_expression" => (
            n.child_by_field_name("function")?,
            n.child_by_field_name("arguments")?,
        ),
        "compound_literal_expression" => (
            n.child_by_field_name("type")?,
            n.child_by_field_name("value")?,
        ),
        _ => return None,
    };
    match last_segment(text(head, src)) {
        "range" => Some(children(args)),
        "nd_range" => extents(*children(args).first()?, src),
        _ => None,
    }
}

/// What the dispatch's range and id parameters say.
struct Dispatch<'t, 's> {
    src: &'s str,
    locals: &'s [(String, Node<'t>)],
    /// The names of the kernel's id, item and lambda parameters.
    params: Vec<String>,
    /// The kernel lambdas' bodies.
    bodies: Vec<Node<'t>>,
    /// The global range's extent expressions, when the walker can read them.
    extents: Vec<Node<'t>>,
    /// The name of the variable passed as the range, if it was passed as one.
    range_name: Option<String>,
    rank: u32,
}

impl<'t, 's> Dispatch<'t, 's> {
    fn read(root: Node<'t>, src: &'s str, marker: &str, locals: &'s [(String, Node<'t>)]) -> Self {
        let mut d = Dispatch {
            src,
            locals,
            params: Vec::new(),
            bodies: Vec::new(),
            extents: Vec::new(),
            range_name: None,
            rank: 1,
        };
        let all = subtree(root);
        for n in &all {
            match n.kind() {
                "parameter_declaration" => d.id_parameter(*n),
                "call_expression" => d.dispatch_call(*n, marker, &all),
                _ => {}
            }
        }
        d
    }

    fn id_parameter(&mut self, p: Node<'t>) {
        let rank = p
            .child_by_field_name("type")
            .and_then(|t| stated_rank(t, self.src, ID_TYPES));
        if let (Some(rank), Some(name)) = (
            rank,
            p.child_by_field_name("declarator")
                .and_then(|d| declared_name(d, self.src)),
        ) {
            self.params.push(name.to_string());
            self.rank = self.rank.max(rank);
        }
    }

    /// A call of the frontend's kernel marker (the dispatch): its range argument and its lambda's parameters.
    fn dispatch_call(&mut self, call: Node<'t>, marker: &str, all: &[Node<'t>]) {
        let is_dispatch = call.child_by_field_name("function").is_some_and(|f| {
            let head = text(f, self.src).split('<').next().unwrap_or_default();
            head.trim_end().ends_with(marker)
        });
        let Some(args) = call.child_by_field_name("arguments") else {
            return;
        };
        if !is_dispatch {
            return;
        }
        let args = children(args);
        if let Some(range) = args.first() {
            self.range(*range, all);
        }
        for lambda in args.iter().filter(|a| a.kind() == "lambda_expression") {
            self.bodies.extend(lambda.child_by_field_name("body"));
            let params = subtree(*lambda)
                .into_iter()
                .filter(|c| c.kind() == "parameter_declaration");
            for p in params {
                if let Some(name) = p
                    .child_by_field_name("declarator")
                    .and_then(|d| declared_name(d, self.src))
                {
                    self.params.push(name.to_string());
                }
            }
        }
    }

    /// The range argument: built in place, or a variable declared elsewhere in the source.
    fn range(&mut self, arg: Node<'t>, all: &[Node<'t>]) {
        let mut built = extents(arg, self.src);
        let mut stated = stated_rank(arg, self.src, &["range", "nd_range"]);
        if arg.kind() == "identifier" {
            let name = text(arg, self.src);
            self.range_name = Some(name.to_string());
            for decl in all.iter().filter(|n| n.kind() == "declaration") {
                for d in children(*decl) {
                    let declarator = d.child_by_field_name("declarator").unwrap_or(d);
                    if declared_name(declarator, self.src) != Some(name) {
                        continue;
                    }
                    stated = stated.max(stated_rank(*decl, self.src, &["range", "nd_range"]));
                    built = d
                        .child_by_field_name("value")
                        .and_then(|v| match v.kind() {
                            "argument_list" | "initializer_list" => Some(children(v)),
                            _ => extents(v, self.src),
                        })
                        .or_else(|| d.child_by_field_name("parameters").map(children));
                }
            }
        }
        self.extents = built.unwrap_or_default();
        let count = u32::try_from(self.extents.len()).unwrap_or(u32::MAX);
        self.rank = self.rank.max(count).max(stated.unwrap_or(1));
    }

    /// `n` with parentheses removed and single-assignment locals followed.
    fn resolved(&self, mut n: Node<'t>) -> Node<'t> {
        for _ in 0..16 {
            let next = match n.kind() {
                "parenthesized_expression" => n.named_child(0),
                "identifier" => self
                    .locals
                    .iter()
                    .find(|(name, _)| name == text(n, self.src))
                    .map(|(_, v)| *v),
                _ => None,
            };
            match next {
                Some(v) => n = v,
                None => break,
            }
        }
        n
    }

    fn is_param(&self, n: Node) -> bool {
        n.kind() == "identifier" && self.params.iter().any(|p| p == text(n, self.src))
    }

    /// `receiver.method(args)` on a kernel parameter: the method and its arguments.
    fn method(&self, n: Node<'t>) -> Option<(&'s str, Vec<Node<'t>>)> {
        if n.kind() != "call_expression" {
            return None;
        }
        let f = n.child_by_field_name("function")?;
        let args = children(n.child_by_field_name("arguments")?);
        if f.kind() != "field_expression" || !self.is_param(f.child_by_field_name("argument")?) {
            return None;
        }
        Some((text(f.child_by_field_name("field")?, self.src), args))
    }

    /// `base[k]` for a single literal `k`.
    fn subscript(&self, n: Node<'t>) -> Option<(Node<'t>, &'s str)> {
        if n.kind() != "subscript_expression" {
            return None;
        }
        let base = n.child_by_field_name("argument")?;
        match children(n.child_by_field_name("indices")?)[..] {
            [k] => Some((base, text(k, self.src))),
            _ => None,
        }
    }

    /// Whether `n` is component `k` of the work-item's global id.
    fn component(&self, n: Node<'t>, k: &str) -> bool {
        let n = self.resolved(n);
        if let Some((base, at)) = self.subscript(n) {
            return self.is_param(base) && at == k;
        }
        self.method(n).is_some_and(|(m, args)| {
            matches!(m, "get" | "get_id" | "get_global_id")
                && args.len() == 1
                && text(args[0], self.src) == k
        })
    }

    /// Whether the kernel body declares or assigns `name`, so it is not the name the range was built from.
    fn bound_in_kernel(&self, name: &str) -> bool {
        self.bodies.iter().flat_map(|b| subtree(*b)).any(|n| {
            let target = match n.kind() {
                "init_declarator" => n.child_by_field_name("declarator"),
                "assignment_expression" => n.child_by_field_name("left"),
                "update_expression" => n.child_by_field_name("argument"),
                _ => None,
            };
            target.is_some_and(|t| t.kind() == "identifier" && text(t, self.src) == name)
        })
    }

    /// Whether `n` is the second extent of a 2-D dispatch range.
    fn second_extent(&self, n: Node<'t>) -> bool {
        let Some(own) = self.extents.get(1).map(|e| text(*e, self.src)) else {
            return self.asked_extent(self.resolved(n));
        };
        let same = |c: Node| {
            text(c, self.src) == own
                && !(c.kind() == "identifier" && self.bound_in_kernel(text(c, self.src)))
        };
        let r = self.resolved(n);
        same(n) || same(r) || self.asked_extent(r)
    }

    /// `it.get_range(1)`, `it.get_global_range(1)`, or `r[1]` / `r.get(1)` of the variable passed as the range.
    fn asked_extent(&self, n: Node<'t>) -> bool {
        if let Some((m, args)) = self.method(n) {
            return matches!(m, "get_range" | "get_global_range")
                && args.len() == 1
                && text(args[0], self.src) == "1";
        }
        let Some(range) = self.range_name.as_deref() else {
            return false;
        };
        if let Some((base, at)) = self.subscript(n) {
            return text(base, self.src) == range && at == "1";
        }
        let compact: String = text(n, self.src)
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        compact == format!("{range}.get(1)")
    }

    /// The two operands of a binary `op`.
    fn operands(&self, n: Node<'t>, op: &str) -> Option<(Node<'t>, Node<'t>)> {
        if n.kind() != "binary_expression"
            || text(n.child_by_field_name("operator")?, self.src) != op
        {
            return None;
        }
        Some((
            n.child_by_field_name("left")?,
            n.child_by_field_name("right")?,
        ))
    }

    /// Whether `n` is `id0 * extent1`.
    fn row_start(&self, n: Node<'t>) -> bool {
        self.operands(self.resolved(n), "*").is_some_and(|(a, b)| {
            (self.component(a, "0") && self.second_extent(b))
                || (self.component(b, "0") && self.second_extent(a))
        })
    }

    fn linear(&self, index: Node<'t>) -> bool {
        let n = self.resolved(index);
        if self.is_param(n) {
            return true;
        }
        if let Some((m, args)) = self.method(n) {
            return matches!(m, "get_linear_id" | "get_global_linear_id") && args.is_empty();
        }
        if text(n, self.src) == "get_global_linear_id()" {
            return true;
        }
        self.rank == 2
            && self.operands(n, "+").is_some_and(|(a, b)| {
                (self.row_start(a) && self.component(b, "1"))
                    || (self.row_start(b) && self.component(a, "1"))
            })
    }
}

/// The single index node of the first store to `out_name`.
fn store_index<'t>(root: Node<'t>, src: &str, out_name: &str) -> Option<Node<'t>> {
    subtree(root).into_iter().find_map(|n| {
        let lhs =
            (n.kind() == "assignment_expression").then(|| n.child_by_field_name("left"))??;
        if lhs.kind() != "subscript_expression"
            || text(lhs.child_by_field_name("argument")?, src) != out_name
        {
            return None;
        }
        children(lhs.child_by_field_name("indices")?)
            .first()
            .copied()
    })
}

/// Decline the index of the store to `out_name` when the dispatch is 2-D or 3-D and the index is not seen to be linear.
pub(crate) fn check_dispatch_index(
    root: Node<'_>,
    src: &str,
    marker: &str,
    out_name: &str,
    locals: &[(String, Node<'_>)],
) -> Result<(), LiftError> {
    let dispatch = Dispatch::read(root, src, marker, locals);
    if dispatch.rank < 2 {
        return Ok(());
    }
    match store_index(root, src, out_name) {
        Some(index) if !dispatch.linear(index) => Err(LiftError::Unrecognized(DECLINE.into())),
        _ => Ok(()),
    }
}
