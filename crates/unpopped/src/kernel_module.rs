// SPDX-License-Identifier: MIT OR Apache-2.0
//! [`check_module`]: a [`Module`] of kernels in which any may [`Stmt::Call`] another
//! (`docs/options-u3-calls.md`, Q3 and Q5), split from `kernel_check.rs` so neither outgrows the size the
//! analysers accept.

use std::collections::BTreeSet;

use crate::exec::{LaunchShape, MemorySpace};
use crate::kernel::{Block, CollectiveKind, ExternDecl, KernelError, KernelFn, Module, Stmt};
use crate::kernel_check::{CalleeSig, check_kernel_with};
use crate::kernel_extern::ExternSig;
use crate::kernel_uniform::syncs_across_blocks;

/// A module whose `f32` denormal mode is `Preserve` holds no function that flushes `f32`: neither a `Qualified` with `ftz`
/// nor a `fast_math` function. The serialized form of a function is scanned, so every expression position is seen.
fn check_numerics(m: &Module) -> Result<(), KernelError> {
    if m.numerics.f32 != crate::kernel::DenormMode::Preserve {
        return Ok(());
    }
    for f in &m.fns {
        if f.fast_math {
            return Err(KernelError::NumericsConflict {
                what: "a fast-math function in a module whose f32 denormal mode is Preserve",
            });
        }
        let json = serde_json::to_value(f).expect("a KernelFn always serialises");
        if json_flushes(&json) {
            return Err(KernelError::NumericsConflict {
                what: "an operation that flushes subnormals in a module whose f32 denormal mode is Preserve",
            });
        }
    }
    Ok(())
}

/// Whether `v` holds a `Qualified` node whose numerics set `ftz`.
fn json_flushes(v: &serde_json::Value) -> bool {
    match v {
        serde_json::Value::Object(o) => {
            let own = match o.get("Qualified") {
                Some(serde_json::Value::Array(a)) => {
                    a.get(1).and_then(|n| n.get("ftz")) == Some(&serde_json::Value::Bool(true))
                }
                _ => false,
            };
            if own {
                return true;
            }
            o.values().any(json_flushes)
        }
        serde_json::Value::Array(a) => a.iter().any(json_flushes),
        _ => false,
    }
}

/// Check every function of `m`, with `entry` the function a launch starts at.
///
/// A `Call` resolves against the module: the callee exists, arity and argument kinds and types match, a
/// buffer is passed by alias with a role the caller has, and the result local has the callee's result type.
/// The call graph must be acyclic. A function that is called is a plain function: no launch, no
/// `Shared` or `Constant` allocation, no barrier (a barrier through a call needs the transitive
/// divergence check, a later slice).
///
/// # Errors
///
/// The first [`KernelError`], functions in index order.
pub fn check_module(m: &Module, entry: u32) -> Result<(), KernelError> {
    let hoisted = crate::kernel_extern_pure::hoist_extern_pure(m)?;
    let m = hoisted.as_ref();
    if m.fns.get(entry as usize).is_none() {
        return Err(KernelError::BadCallee { callee: entry });
    }
    crate::kernel_extern::check_extern_decls(m)?;
    check_numerics(m)?;
    let edges = call_edges(m)?;
    let launches = launch_edges(m)?;
    check_cycles(m, &edges, &launches)?;
    let called: BTreeSet<u32> = edges.iter().flatten().copied().collect();
    for f in called.iter().copied() {
        plain_function(&m.fns[f as usize])?;
    }
    let sigs = signatures(m, &edges)?;
    let externs = extern_sigs(m);
    let launched = launched_functions(m, &called, &launches)?;
    for (f, block) in &launched {
        let mut g = m.fns[*f as usize].clone();
        g.launch = Some(LaunchShape::new(*block, [1, 1, 1]));
        check_kernel_with(&g, sigs.clone(), externs.clone(), true)?;
    }
    let reach = reachable(&edges, entry);
    let launch = m.fns[entry as usize].launch;
    for (i, f) in m.fns.iter().enumerate() {
        // a launched function was checked above, under each block shape it is launched with
        if launched.iter().any(|(l, _)| *l as usize == i) {
            continue;
        }
        let is_called = u32::try_from(i).is_ok_and(|i| called.contains(&i));
        let inside = u32::try_from(i).is_ok_and(|i| i != entry && reach.contains(&i));
        if inside && launch.is_some() {
            // a callee runs inside the entry's launch: its ids and barriers are the entry's
            let mut g = f.clone();
            g.launch = launch;
            check_kernel_with(&g, sigs.clone(), externs.clone(), !is_called)?;
        } else {
            check_kernel_with(f, sigs.clone(), externs.clone(), !is_called)?;
        }
    }
    Ok(())
}

/// The functions `entry` can reach through calls.
fn reachable(edges: &[Vec<u32>], entry: u32) -> BTreeSet<u32> {
    let mut seen = BTreeSet::new();
    let mut todo = vec![entry];
    while let Some(f) = todo.pop() {
        if seen.insert(f) {
            todo.extend(edges[f as usize].iter().copied());
        }
    }
    seen
}

/// The callees of each function, by index; a callee outside the module is `BadCallee`.
fn call_edges(m: &Module) -> Result<Vec<Vec<u32>>, KernelError> {
    let mut edges = Vec::with_capacity(m.fns.len());
    for f in &m.fns {
        let mut out = Vec::new();
        collect_calls(&f.body, &mut out);
        if let Some(bad) = out.iter().find(|c| (**c as usize) >= m.fns.len()) {
            return Err(KernelError::BadCallee { callee: *bad });
        }
        edges.push(out);
    }
    Ok(edges)
}

fn collect_calls(b: &Block, out: &mut Vec<u32>) {
    for st in &b.0 {
        match st {
            Stmt::Call { callee, .. } | Stmt::CallTuple { callee, .. } => out.push(*callee),
            // a combining collective calls its combine function once per lane
            Stmt::Collective {
                kind: CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine },
                ..
            }
            | Stmt::CollectiveTuple {
                kind: CollectiveKind::ReduceWith { combine } | CollectiveKind::ScanWith { combine },
                ..
            } => out.push(*combine),
            Stmt::If { then, els, .. } => {
                collect_calls(then, out);
                collect_calls(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect_calls(body, out),
            _ => {}
        }
    }
}

/// The `(callee, block)` of every `LaunchGrid` of each function, by index.
type LaunchEdges = Vec<Vec<(u32, [u32; 3])>>;

fn launch_edges(m: &Module) -> Result<LaunchEdges, KernelError> {
    let mut edges = Vec::with_capacity(m.fns.len());
    for f in &m.fns {
        let mut out = Vec::new();
        collect_launches(&f.body, &mut out);
        if let Some((bad, _)) = out.iter().find(|(c, _)| (*c as usize) >= m.fns.len()) {
            return Err(KernelError::BadCallee { callee: *bad });
        }
        edges.push(out);
    }
    Ok(edges)
}

fn collect_launches(b: &Block, out: &mut Vec<(u32, [u32; 3])>) {
    for st in &b.0 {
        match st {
            Stmt::LaunchGrid { callee, block, .. } => out.push((*callee, *block)),
            Stmt::If { then, els, .. } => {
                collect_launches(then, out);
                collect_launches(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => collect_launches(body, out),
            _ => {}
        }
    }
}

/// The launched functions with each distinct block shape: a launched function is a kernel (no launch or result of its
/// own, not also called), and a called function launches nothing.
fn launched_functions(
    m: &Module,
    called: &BTreeSet<u32>,
    launches: &LaunchEdges,
) -> Result<BTreeSet<(u32, [u32; 3])>, KernelError> {
    let refuse = |what| Err(KernelError::CallUnsupported { what });
    if called.iter().any(|f| !launches[*f as usize].is_empty()) {
        return refuse("a LaunchGrid in a called function");
    }
    let launched: BTreeSet<(u32, [u32; 3])> = launches.iter().flatten().copied().collect();
    for (f, _) in &launched {
        if called.contains(f) {
            return refuse("a function both called and launched");
        }
        if m.fns[*f as usize].launch.is_some() {
            return refuse("a launched kernel with a launch shape of its own");
        }
    }
    Ok(launched)
}

/// The most activations all the functions on cycles may declare together, so no declared bound can overflow the
/// interpreter's own stack.
pub(crate) const MAX_RECURSION_DEPTH: u32 = 64;

/// A cycle of calls is admitted when every function on it declares `max_depth`; a cycle through a `LaunchGrid` never is.
fn check_cycles(m: &Module, calls: &[Vec<u32>], launches: &LaunchEdges) -> Result<(), KernelError> {
    let both: Vec<Vec<u32>> = calls
        .iter()
        .zip(launches)
        .map(|(c, l)| c.iter().copied().chain(l.iter().map(|(f, _)| *f)).collect())
        .collect();
    let mut total: u64 = 0;
    for (i, f) in m.fns.iter().enumerate() {
        let me = u32::try_from(i).unwrap_or(u32::MAX);
        if f.max_depth == Some(0) {
            return Err(KernelError::CallUnsupported {
                what: "a max_depth of 0 (no call of the function could run)",
            });
        }
        let after = successors(&both, me);
        if !after.contains(&me) {
            continue;
        }
        let Some(depth) = f.max_depth else {
            return Err(KernelError::CallCycle { callee: me });
        };
        total += u64::from(depth);
        // the launches this function makes must not lead back to it
        if launches[i]
            .iter()
            .any(|(c, _)| *c == me || successors(&both, *c).contains(&me))
        {
            return Err(KernelError::CallCycle { callee: me });
        }
    }
    if total > u64::from(MAX_RECURSION_DEPTH) {
        return Err(KernelError::CallUnsupported {
            what: "recursive functions whose max_depth bounds sum to more than 64",
        });
    }
    Ok(())
}

/// The functions reachable from `f` by at least one edge.
fn successors(edges: &[Vec<u32>], f: u32) -> BTreeSet<u32> {
    let mut seen = BTreeSet::new();
    let mut todo = edges[f as usize].clone();
    while let Some(n) = todo.pop() {
        if seen.insert(n) {
            todo.extend(edges[n as usize].iter().copied());
        }
    }
    seen
}

/// A callee runs on the calling thread: no launch of its own and only private allocations (a barrier is
/// allowed: a call that reaches one is a barrier site, checked by the uniformity rule).
fn plain_function(f: &KernelFn) -> Result<(), KernelError> {
    let refuse = |what| Err(KernelError::CallUnsupported { what });
    if f.launch.is_some() {
        return refuse("a callee with a launch shape (a callee runs on the calling thread)");
    }
    if f.allocs.iter().any(|a| a.space != MemorySpace::Private) {
        return refuse(
            "a callee that declares a Shared or Constant allocation (the kernel owns those)",
        );
    }
    Ok(())
}

/// Whether `b` holds a rendezvous: a `Barrier`, a `Collective`, an `Mma` or an `ExternCall` declared `sync` (a call
/// that reaches one is a barrier site).
fn holds_barrier(b: &Block, externs: &[ExternDecl]) -> bool {
    b.0.iter().any(|st| match st {
        Stmt::Barrier { .. }
        | Stmt::Collective { .. }
        | Stmt::MaskedSync { .. }
        | Stmt::MaskedCollective { .. }
        | Stmt::WorkRequest { .. }
        | Stmt::GridRegisters { .. }
        | Stmt::CollectiveTuple { .. }
        | Stmt::Mma { .. }
        | Stmt::Wgmma { .. }
        | Stmt::WgmmaSparse { .. }
        | Stmt::MatrixLoad { .. }
        | Stmt::MatrixStore { .. }
        | Stmt::TileLoad { .. }
        | Stmt::TileMma { .. }
        | Stmt::TileFill { .. }
        | Stmt::TileConvert { .. }
        | Stmt::TileAxpby { .. }
        | Stmt::TileShape { .. }
        | Stmt::TileStore { .. } => true,
        Stmt::MmaRawDescriptor { op, .. } => matches!(**op, Stmt::Wgmma { .. }),
        Stmt::ExternCall { decl, .. } => externs
            .get(*decl as usize)
            .is_some_and(|d| d.effects.sync.is_some()),
        Stmt::If { then, els, .. } => holds_barrier(then, externs) || holds_barrier(els, externs),
        Stmt::For { body, .. } | Stmt::While { body, .. } => holds_barrier(body, externs),
        _ => false,
    })
}

/// The extern declarations as the checker reads them.
fn extern_sigs(m: &Module) -> Vec<ExternSig> {
    m.externs
        .iter()
        .map(|d| ExternSig {
            params: d.params.clone(),
            results: d.results.clone(),
            pure: d.effects.pure,
            sync: d.effects.sync,
            mem: d.mem.clone(),
            reads: d.effects.reads.clone(),
            writes: d.effects.writes.clone(),
        })
        .collect()
}

/// Whether each function reaches a barrier, directly or through its calls: iterated to a fixed point, since the call graph
/// may have cycles.
fn reaches_barrier(m: &Module, edges: &[Vec<u32>]) -> Vec<bool> {
    let holds = m
        .fns
        .iter()
        .map(|f| holds_barrier(&f.body, &m.externs))
        .collect();
    through_calls(holds, edges)
}

/// Whether each function reaches a synchronization across blocks, directly or through its calls.
fn reaches_across_blocks(m: &Module, edges: &[Vec<u32>]) -> Vec<bool> {
    let externs = extern_sigs(m);
    let holds = m
        .fns
        .iter()
        .map(|f| syncs_across_blocks(&f.body, &externs, &[]))
        .collect();
    through_calls(holds, edges)
}

/// `reach` extended to every function that calls one it marks.
fn through_calls(mut reach: Vec<bool>, edges: &[Vec<u32>]) -> Vec<bool> {
    loop {
        let mut changed = false;
        for (f, callees) in edges.iter().enumerate() {
            if !reach[f] && callees.iter().any(|c| reach[*c as usize]) {
                reach[f] = true;
                changed = true;
            }
        }
        if !changed {
            return reach;
        }
    }
}

fn signatures(m: &Module, edges: &[Vec<u32>]) -> Result<Vec<CalleeSig>, KernelError> {
    let barrier = reaches_barrier(m, edges);
    let cross = reaches_across_blocks(m, edges);
    m.fns
        .iter()
        .zip(barrier.into_iter().zip(cross))
        .map(|(f, (barrier, cross_block))| {
            let result = match f.result {
                None => None,
                Some(l) => match f.locals.get(l as usize) {
                    Some(d) => Some(d.ty()),
                    None => return Err(KernelError::UnknownLocal { local: l }),
                },
            };
            let extra = f
                .results
                .iter()
                .map(|l| match f.locals.get(*l as usize) {
                    Some(d) => Ok(d.ty()),
                    None => Err(KernelError::UnknownLocal { local: *l }),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(CalleeSig {
                params: f.params.iter().map(|p| p.kind.clone()).collect(),
                result,
                extra,
                barrier,
                cross_block,
            })
        })
        .collect()
}
