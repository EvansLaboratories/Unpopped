// SPDX-License-Identifier: MIT OR Apache-2.0
//! A **thread-scope `cuda::pipeline` object** (ROADMAP U19): `cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline();`
//! is remembered by name and has no IR of its own. Its calls are the statements `__pipeline_*` already lift to: `p.producer_commit()`
//! is `AsyncCommit`, `p.consumer_wait()` and `cuda::pipeline_consumer_wait_prior<N>(p)` are `AsyncWait` (0 and N),
//! `cuda::memcpy_async(dst, src, size, p)` of 4, 8 or 16 bytes (a constant, or `cuda::aligned_size_t<A>(n)` of one) is `CopyAsync`,
//! and `p.producer_acquire()` and `p.consumer_release()` are nothing (one thread is its own producer and consumer). A pipeline of any
//! other scope, one with shared state or roles, and a `memcpy_async` of another group or barrier decline by name.

use super::{R, Walker, text};
use tree_sitter::Node;
use unpopped::kernel::Stmt;

/// `a  ::  b< c >` as `a::b<c>`: the text with its whitespace removed.
fn squashed(s: &str) -> String {
    s.split_whitespace().collect()
}

impl<'s, 't> Walker<'s, 't> {
    /// `cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline();`: remembered by name, no IR. `None` when `n` declares no
    /// pipeline; a pipeline of another scope or built another way declines.
    pub(super) fn cuda_pipeline_declaration(&mut self, n: Node<'_>) -> Option<R<()>> {
        let ty = squashed(text(n.child_by_field_name("type")?, self.src));
        let ty = ty.strip_prefix("cuda::").unwrap_or(&ty);
        if !ty.starts_with("pipeline<") {
            return None;
        }
        let mut c = n.walk();
        let decls: Vec<_> = n.children_by_field_name("declarator", &mut c).collect();
        let [d] = decls.as_slice() else {
            return Some(self.not_yet(n, "several `cuda::pipeline` objects in one declaration"));
        };
        let id = d
            .child_by_field_name("declarator")
            .filter(|i| i.kind() == "identifier");
        let value = d
            .child_by_field_name("value")
            .map(|v| squashed(text(v, self.src)));
        let thread = ty == "pipeline<cuda::thread_scope_thread>";
        let (Some(id), Some(v), true) = (id, value, thread) else {
            return Some(self.not_yet(
                n,
                "a `cuda::pipeline` that is not `cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline();`",
            ));
        };
        if v != "cuda::make_pipeline()" {
            return Some(self.not_yet(
                n,
                "a `cuda::pipeline` that is not `cuda::pipeline<cuda::thread_scope_thread> p = cuda::make_pipeline();`",
            ));
        }
        self.pipelines.insert(text(id, self.src).to_string());
        Some(Ok(()))
    }

    fn is_cuda_pipeline(&self, n: Node<'_>) -> bool {
        n.kind() == "identifier" && self.pipelines.contains(text(n, self.src))
    }

    /// `p.producer_acquire()`, `p.producer_commit()`, `p.consumer_wait()`, `p.consumer_release()` of a pipeline object. `None` when the
    /// callee is not a pipeline's method.
    pub(super) fn cuda_pipeline_method(
        &mut self,
        call: Node<'_>,
        callee: Node<'_>,
        out: &mut Vec<Stmt>,
    ) -> Option<R<()>> {
        let obj = callee.child_by_field_name("argument")?;
        if !self.is_cuda_pipeline(obj) {
            return None;
        }
        let m = text(callee.child_by_field_name("field")?, self.src);
        if !self.call_args(call).is_empty() {
            return Some(self.not_yet(call, format!("the pipeline method `{m}` with arguments")));
        }
        Some(match m {
            "producer_acquire" | "consumer_release" => Ok(()),
            "producer_commit" => {
                self.flush(out);
                out.push(Stmt::AsyncCommit);
                Ok(())
            }
            "consumer_wait" => {
                self.flush(out);
                out.push(Stmt::AsyncWait { pending: 0 });
                Ok(())
            }
            _ => self.not_yet(call, format!("the pipeline method `{m}`")),
        })
    }

    /// `cuda::memcpy_async(dst, src, size, p)` and `cuda::pipeline_consumer_wait_prior<N>(p)`. `None` for any other callee.
    pub(super) fn cuda_pipeline_call(
        &mut self,
        call: Node<'_>,
        callee: &str,
        out: &mut Vec<Stmt>,
    ) -> Option<R<()>> {
        let name = squashed(callee);
        let args = self.call_args(call);
        if name == "cuda::memcpy_async" {
            let [dst, src, size, pipe] = args.as_slice() else {
                return Some(self.not_yet(
                    call,
                    format!("a `cuda::memcpy_async` with {} arguments", args.len()),
                ));
            };
            if !self.is_cuda_pipeline(*pipe) {
                return Some(self.not_yet(
                    call,
                    "a `cuda::memcpy_async` whose last argument is not a thread-scope `cuda::pipeline` of this kernel",
                ));
            }
            let size = self.aligned_size_argument(*size);
            return Some(self.pipeline_copy(call, [*dst, *src, size], None, out));
        }
        let count = name
            .strip_prefix("cuda::pipeline_consumer_wait_prior<")?
            .strip_suffix('>')?;
        let [pipe] = args.as_slice() else {
            return Some(self.not_yet(
                call,
                "a `pipeline_consumer_wait_prior` without one pipeline",
            ));
        };
        if !self.is_cuda_pipeline(*pipe) {
            return Some(self.not_yet(
                call,
                "a `pipeline_consumer_wait_prior` of something that is not a thread-scope `cuda::pipeline` of this kernel",
            ));
        }
        let Ok(pending) = count.parse::<u32>() else {
            return Some(self.not_yet(
                call,
                "a `pipeline_consumer_wait_prior` whose count is not a literal",
            ));
        };
        self.flush(out);
        out.push(Stmt::AsyncWait { pending });
        Some(Ok(()))
    }

    /// `cuda::aligned_size_t<A>(n)` is the byte count `n`; anything else is the size as written.
    fn aligned_size_argument<'n>(&self, size: Node<'n>) -> Node<'n> {
        let inner = (size.kind() == "call_expression")
            .then(|| size.child_by_field_name("function"))
            .flatten()
            .filter(|f| squashed(text(*f, self.src)).starts_with("cuda::aligned_size_t<"))
            .and_then(|_| self.call_args(size).first().copied());
        inner.unwrap_or(size)
    }
}
