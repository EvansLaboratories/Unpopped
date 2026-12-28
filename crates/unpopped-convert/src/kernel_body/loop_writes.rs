// SPDX-License-Identifier: MIT OR Apache-2.0
//! **What a counted loop's body writes.** A `For` reads its bound and step once; C reads them every pass. A body can change them
//! through a lambda, a method or a called function, which no scan of the source's own assignments sees, so the lowered body is
//! checked: it must write no local that the condition or the update names (ROADMAP U19).

use super::*;

impl<'s, 't> Walker<'s, 't> {
    /// The locals named by a loop's condition and update, apart from its own counter.
    pub(super) fn loop_inputs(&mut self, n: Node<'_>, counter: &str) -> HashSet<u32> {
        let mut out = HashSet::new();
        for field in ["condition", "update"] {
            if let Some(part) = n.child_by_field_name(field) {
                self.named_locals(part, counter, &mut out);
            }
        }
        out
    }

    fn named_locals(&mut self, n: Node<'_>, counter: &str, out: &mut HashSet<u32>) {
        if n.kind() == "identifier" && text(n, self.src) == counter {
            return;
        }
        match self.named_symbol(n) {
            Some(Sym::Scalar(local, ..)) => {
                out.insert(local);
                return;
            }
            Some(Sym::Vector(lanes, ..)) => {
                out.extend(lanes.iter().copied());
                return;
            }
            _ => {}
        }
        let mut c = n.walk();
        let kids: Vec<_> = n.named_children(&mut c).collect();
        for k in kids {
            self.named_locals(k, counter, out);
        }
    }
}

/// Whether a statement of `b`, at any depth, writes one of `locals`.
pub(super) fn writes_any(b: &Block, locals: &HashSet<u32>) -> bool {
    b.0.iter().any(|s| match s {
        Stmt::If { then, els, .. } => writes_any(then, locals) || writes_any(els, locals),
        Stmt::For { body, .. } | Stmt::While { body, .. } => writes_any(body, locals),
        _ => written(s).iter().any(|l| locals.contains(l)),
    })
}

/// The locals a statement without a body defines or assigns.
fn written(s: &Stmt) -> Vec<u32> {
    match s {
        Stmt::Let { local, .. }
        | Stmt::Assign { local, .. }
        | Stmt::Load { local, .. }
        | Stmt::MarkedLoad { local, .. }
        | Stmt::AtomicLoad { local, .. }
        | Stmt::MaskedLoad { local, .. }
        | Stmt::MarkedMaskedLoad { local, .. }
        | Stmt::LoadLanes { local, .. }
        | Stmt::BindlessLoad { local, .. }
        | Stmt::Sample { local, .. }
        | Stmt::ImageQuery { local, .. }
        | Stmt::MulticastLoadReduce { local, .. } => vec![*local],
        Stmt::Call { result, .. } => result.iter().copied().collect(),
        Stmt::CallTuple { results, .. }
        | Stmt::ExternCall { results, .. }
        | Stmt::CollectiveTuple { results, .. }
        | Stmt::LaneShuffle { results, .. } => results.clone(),
        Stmt::ReadCounter { result, .. }
        | Stmt::ActiveMask { result }
        | Stmt::Collective { result, .. }
        | Stmt::MaskedCollective { result, .. }
        | Stmt::MbarTestWait { result, .. } => vec![*result],
        Stmt::AtomicRmw { old, .. }
        | Stmt::AtomicRmwL2 { old, .. }
        | Stmt::AtomicCas { old, .. } => old.iter().copied().collect(),
        Stmt::AtomicCasWeak { old, stored, .. } => old.iter().copied().chain([*stored]).collect(),
        Stmt::StreamKShare { first, count, .. } => vec![*first, *count],
        _ => Vec::new(),
    }
}
