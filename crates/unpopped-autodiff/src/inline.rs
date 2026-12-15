// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reverse mode through a [`Module`]: every call is first replaced by the body of its callee, over new locals, so the
//! reverse sweep sees one function and needs no rule of its own for a call. A call of a function with a custom reverse
//! derivative stays one step: its body and the derivative are both inlined, but set aside for the two sweeps.

use std::collections::BTreeSet;
use std::convert::Infallible;

use unpopped::exec::{AllocDecl, Extent};
use unpopped::ir::ScalarExpr as E;
use unpopped::kernel::{
    Block, BufferRole, CallArg, KernelFn, LocalDecl, Module, ParamKind, Place, Stmt, check_module,
};
use unpopped::types::map_children;
use unpopped_vocab::ElementKind;

use crate::custom::{self, CustomDerivative, Passed};
use crate::exits;
use crate::floats::has_tangent;
use crate::reverse::{transform, unsupported};
use crate::{AutodiffError, is_integer, scalar_locals, variant_name};

/// The most calls that may be inlined. Functions that each call the next one twice double the count at every level.
const MOST_CALLS: u32 = 1 << 10;

/// The kernel that computes function `entry` of `m` and then the gradient with respect to the parameters `wrt` of that
/// function, with the parameters laid out as [`crate::reverse`] lays them out.
///
/// The result is one function: each call is replaced by the body of its callee, and each inlined call gets its own copy
/// of the callee's allocations, which may only be `Private` ones of a fixed size. A copy of one with initial values has
/// them stored into it at the start of every call.
///
/// # Errors
///
/// An [`AutodiffError`] naming what cannot be differentiated. Recursive functions, callees with other
/// kinds of allocation, and more than 1024 calls after inlining are refused.
pub fn reverse_module(m: &Module, entry: u32, wrt: &[usize]) -> Result<KernelFn, AutodiffError> {
    reverse_module_with(m, entry, wrt, &[])
}

/// [`reverse_module`], using the reverse derivatives in `custom` for the functions they name.
///
/// # Errors
///
/// As [`reverse_module`], and [`AutodiffError::CustomDerivative`] for an entry of `custom` that cannot be used.
pub fn reverse_module_with(
    m: &Module,
    entry: u32,
    wrt: &[usize],
    custom: &[CustomDerivative],
) -> Result<KernelFn, AutodiffError> {
    inlined(m, (entry, wrt), (custom, None))
}

/// [`reverse_module_with`] of functions that may also hold `While`, each making at most `most_passes` passes each time
/// it is reached, as [`crate::reverse_bounded`] says. A `While` of a custom derivative's two functions is not reversed,
/// and the bound does not apply to it.
///
/// # Errors
///
/// As [`reverse_module_with`] and [`crate::reverse_bounded`].
pub fn reverse_module_bounded(
    m: &Module,
    entry: u32,
    wrt: &[usize],
    custom: &[CustomDerivative],
    most_passes: u32,
) -> Result<KernelFn, AutodiffError> {
    inlined(m, (entry, wrt), (custom, Some(most_passes)))
}

fn inlined(
    m: &Module,
    (entry, wrt): (u32, &[usize]),
    (custom, most_passes): (&[CustomDerivative], Option<u32>),
) -> Result<KernelFn, AutodiffError> {
    check_module(m, entry).map_err(AutodiffError::Invalid)?;
    custom::check(m, entry, custom)?;
    let mut source = m.fns[entry as usize].resolve_aggregates().into_owned();
    let mut flags = BTreeSet::new();
    exits::lower(&mut source, &mut flags);
    if source.max_depth.is_some() {
        return Err(unsupported("a recursive function"));
    }
    let mut inliner = Inliner {
        module: m,
        locals: source.locals.clone(),
        allocs: source.allocs.clone(),
        calls: 0,
        rules: custom,
        custom: Vec::new(),
        flags,
        entry: &source,
        wrt,
    };
    let frame = Frame {
        base: 0,
        first_alloc: 0,
        buffers: (0..source.params.len() as u32)
            .map(Memory::Buffer)
            .collect(),
    };
    let body = inliner.block(&source, &frame, &source.body)?;
    let (locals, allocs) = (inliner.locals, inliner.allocs);
    let (customs, flags) = (inliner.custom, inliner.flags);
    let mut flat = source;
    flat.body = body;
    flat.locals = locals;
    flat.allocs = allocs;
    transform(flat, wrt, (&customs, &flags, most_passes))
}

/// A call whose reverse derivative the author supplied.
#[derive(Clone)]
pub(crate) struct Custom {
    /// The forward sweep: the callee's body, inlined.
    pub(crate) primal: Block,
    /// For each float value of the callee: its local, and the local the derivative reads its adjoint from.
    pub(crate) seeds: Vec<(u32, u32)>,
    /// The reverse sweep: the derivative's body, inlined.
    pub(crate) backward: Block,
    /// For each float argument: the local holding it, and the local the derivative leaves its adjoint in.
    pub(crate) gradients: Vec<(u32, u32)>,
}

/// Where the names of one function being inlined end up in the result.
struct Frame {
    /// Its local `i` becomes local `base + i`.
    base: u32,
    /// Its allocation `i` becomes allocation `first_alloc + i`.
    first_alloc: u32,
    /// What each of its buffer parameters names.
    buffers: Vec<Memory>,
}

/// What a buffer parameter of an inlined function names in the result.
#[derive(Clone, Copy)]
enum Memory {
    /// A buffer parameter of the entry.
    Buffer(u32),
    /// An allocation the caller passed to it.
    Alloc(u32),
}

impl Frame {
    fn local(&self, local: u32) -> u32 {
        self.base + local
    }

    fn expr(&self, e: &E) -> E {
        match e {
            E::Local(local) => E::Local(self.local(*local)),
            other => map_children(other, &mut |c| Ok::<_, Infallible>(self.expr(c)))
                .unwrap_or_else(|never| match never {}),
        }
    }

    fn place(&self, place: &Place) -> Result<Place, AutodiffError> {
        Ok(match place {
            Place::Logical { buffer, coords } => self.element(*buffer, coords)?,
            Place::Alloc { alloc, index } => Place::Alloc {
                alloc: self.first_alloc + alloc,
                index: self.expr(index),
            },
            other => {
                let what = format!("reverse mode of this {} place", variant_name(other));
                return Err(unsupported(what));
            }
        })
    }

    /// An atomic update, renamed. Reverse mode refuses one that the differentiated code makes; a custom derivative
    /// adds to an adjoint with it.
    fn atomic(&self, s: &Stmt) -> Result<Stmt, AutodiffError> {
        let mut s = s.clone();
        if let Stmt::AtomicRmw {
            place, value, old, ..
        } = &mut s
        {
            *place = self.place(place)?;
            *value = self.expr(value);
            *old = old.map(|l| self.local(l));
        }
        Ok(s)
    }

    /// The element of its buffer parameter `buffer` at `coords`. An allocation has one dimension.
    fn element(&self, buffer: u32, coords: &[E]) -> Result<Place, AutodiffError> {
        let coords: Vec<E> = coords.iter().map(|c| self.expr(c)).collect();
        Ok(match (self.buffers[buffer as usize], &coords[..]) {
            (Memory::Buffer(buffer), _) => Place::Logical { buffer, coords },
            (Memory::Alloc(alloc), [index]) => Place::Alloc {
                alloc,
                index: index.clone(),
            },
            _ => return Err(unsupported("reverse mode of this element of an allocation")),
        })
    }
}

struct Inliner<'a> {
    module: &'a Module,
    /// The custom derivatives still to be applied: none while inlining something that is not differentiated.
    rules: &'a [CustomDerivative],
    /// The calls that use one, in the order their placeholders name them.
    custom: Vec<Custom>,
    /// The flags, among the locals of the result, that rewriting early exits added.
    flags: BTreeSet<u32>,
    /// The locals of the result.
    locals: Vec<LocalDecl>,
    /// The allocations of the result: the entry's, then a copy of the callee's for each inlined call.
    allocs: Vec<AllocDecl>,
    /// How many calls have been inlined.
    calls: u32,
    /// The entry and the parameters it is differentiated by, which say where the adjoint of a buffer is.
    entry: &'a KernelFn,
    wrt: &'a [usize],
}

/// What a function being inlined has its parameters bound to: locals for its scalars and struct fields, and memory for
/// its buffers, each in parameter order.
#[derive(Default)]
struct Bindings {
    scalars: Vec<u32>,
    buffers: Vec<Memory>,
}

impl Inliner<'_> {
    /// `block`, a block of function `f`, as it reads in the result.
    fn block(&mut self, f: &KernelFn, at: &Frame, block: &Block) -> Result<Block, AutodiffError> {
        let mut out = Vec::new();
        for s in &block.0 {
            match s {
                Stmt::Call {
                    callee,
                    args,
                    result,
                } => self.call((f, at), (*callee, args), result.as_slice(), &mut out)?,
                Stmt::CallTuple {
                    callee,
                    args,
                    results,
                } => self.call((f, at), (*callee, args), results, &mut out)?,
                other => out.push(self.statement(f, at, other)?),
            }
        }
        Ok(Block(out))
    }

    /// A statement that is not a call, renamed.
    fn statement(&mut self, f: &KernelFn, at: &Frame, s: &Stmt) -> Result<Stmt, AutodiffError> {
        Ok(match s {
            Stmt::Let { local, init } => Stmt::Let {
                local: at.local(*local),
                init: at.expr(init),
            },
            Stmt::Assign { local, value } => Stmt::Assign {
                local: at.local(*local),
                value: at.expr(value),
            },
            Stmt::Load { local, place } => Stmt::Load {
                local: at.local(*local),
                place: at.place(place)?,
            },
            Stmt::Store { place, value } => Stmt::Store {
                place: at.place(place)?,
                value: at.expr(value),
            },
            Stmt::If { cond, then, els } => Stmt::If {
                cond: at.expr(cond),
                then: self.block(f, at, then)?,
                els: self.block(f, at, els)?,
            },
            Stmt::For {
                local,
                start,
                end,
                step,
                unroll,
                body,
            } => Stmt::For {
                local: at.local(*local),
                start: at.expr(start),
                end: at.expr(end),
                step: at.expr(step),
                unroll: *unroll,
                body: self.block(f, at, body)?,
            },
            Stmt::While { cond, body } => Stmt::While {
                cond: at.expr(cond),
                body: self.block(f, at, body)?,
            },
            Stmt::AtomicRmw { .. } => at.atomic(s)?,
            Stmt::Trap => Stmt::Trap,
            other => {
                let what = format!("reverse mode of this {} statement", variant_name(other));
                return Err(unsupported(what));
            }
        })
    }

    /// Append the body of `callee`: its parameters bound to the arguments, then its statements, then the caller's
    /// `results` bound to the values it returns.
    fn call(
        &mut self,
        (caller, at): (&KernelFn, &Frame),
        (callee, args): (u32, &[CallArg]),
        results: &[u32],
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        if let Some(derivative) = custom::reverse_of(self.rules, callee) {
            let site = CustomSite {
                caller,
                at,
                callee,
                derivative,
                args,
                results,
            };
            return self.custom_call(site, out);
        }
        let (f, flags) = self.callee(caller, callee)?;
        let base = self.locals.len() as u32;
        self.flags.extend(flags.iter().map(|flag| base + flag));
        let mut inner = Frame {
            base: self.locals.len() as u32,
            first_alloc: self.adopt(&f, out),
            buffers: vec![Memory::Buffer(0); f.params.len()],
        };
        self.locals.extend_from_slice(&f.locals);
        bind_arguments(&f, (caller, at), args, &mut inner, out)?;
        out.extend(self.block(&f, &inner, &f.body)?.0);
        for (&dst, src) in results.iter().zip(f.all_results()) {
            out.push(Stmt::Let {
                local: at.local(dst),
                init: E::Local(inner.local(src)),
            });
        }
        Ok(())
    }

    /// Append a placeholder for a call of `callee`, whose reverse derivative is function `derivative`, between copies
    /// of its arguments and the bindings of its results.
    fn custom_call(
        &mut self,
        site: CustomSite<'_>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), AutodiffError> {
        let CustomSite {
            caller,
            at,
            callee,
            derivative,
            args,
            results,
        } = site;
        let (f, _) = self.callee(caller, callee)?;
        let (d, _) = self.callee(caller, derivative)?;
        let (primal_to, adjoints) = self.hold((caller, at), &f, args, out)?;
        let held = primal_to.scalars.clone();
        let rules = std::mem::take(&mut self.rules);
        let (primal, values) = self.body(&f, &primal_to)?;
        let seeds = self.seeds(&f, &values);
        let mut derivative_to = primal_to;
        derivative_to
            .scalars
            .extend(seeds.iter().map(|&(_, seed)| seed));
        derivative_to.buffers.extend(adjoints);
        let (backward, gradients) = self.body(&d, &derivative_to)?;
        self.rules = rules;
        let floats = held
            .into_iter()
            .filter(|&l| has_tangent(self.locals[l as usize].elem));
        let gradients = floats.zip(gradients).collect();
        out.push(Stmt::Call {
            callee: self.custom.len() as u32,
            args: Vec::new(),
            result: None,
        });
        self.custom.push(Custom {
            primal,
            seeds,
            backward,
            gradients,
        });
        for (&dst, src) in results.iter().zip(values) {
            out.push(Stmt::Let {
                local: at.local(dst),
                init: E::Local(src),
            });
        }
        Ok(())
    }

    /// For each result of `f` that has a derivative, the local holding it (of `values`) and a new local for its seed.
    fn seeds(&mut self, f: &KernelFn, values: &[u32]) -> Vec<(u32, u32)> {
        let mut seeds = Vec::new();
        for (value, src) in values.iter().zip(f.all_results()) {
            let decl = f.locals[src as usize];
            if has_tangent(decl.elem) {
                seeds.push((*value, self.fresh(decl)));
            }
        }
        seeds
    }

    /// What a call of `f` passes, ready to bind to `f` and to its derivative, and the adjoint of each float buffer.
    /// Scalars and struct fields are copied into new locals: the derivative reads them as they were passed, so they are
    /// held where nothing assigns them again.
    fn hold(
        &mut self,
        (caller, at): (&KernelFn, &Frame),
        f: &KernelFn,
        args: &[CallArg],
        out: &mut Vec<Stmt>,
    ) -> Result<(Bindings, Vec<Memory>), AutodiffError> {
        let mut held = Bindings::default();
        let mut adjoints = Vec::new();
        for passed in custom::arguments(f, args, caller)? {
            match passed {
                Passed::Scalar(local, e) => {
                    let copy = self.fresh(f.locals[local as usize]);
                    out.push(Stmt::Let {
                        local: copy,
                        init: at.expr(&e),
                    });
                    held.scalars.push(copy);
                }
                Passed::Buffer(elem, arg) => {
                    let buffer = self.unchanging(at, arg)?;
                    held.buffers.push(Memory::Buffer(buffer));
                    if has_tangent(elem) {
                        adjoints.push(Memory::Buffer(self.adjoint_of(buffer)?));
                    }
                }
            }
        }
        Ok((held, adjoints))
    }

    /// The entry's buffer that `arg` names, if the kernel cannot change it between the call and the reverse sweep:
    /// an allocation or a read-write buffer may be stored to in between, and the derivative would read the new value.
    fn unchanging(&self, at: &Frame, arg: &CallArg) -> Result<u32, AutodiffError> {
        let memory = match arg {
            CallArg::Buffer(b) => Some(at.buffers[*b as usize]),
            _ => None,
        };
        if let Some(Memory::Buffer(buffer)) = memory {
            let kind = &self.entry.params[buffer as usize].kind;
            if !matches!(kind, ParamKind::Buffer { role, .. } if *role == BufferRole::ReadWrite) {
                return Ok(buffer);
            }
        }
        Err(unsupported(
            "passing anything but the entry's Read and Write buffers to a custom reverse derivative",
        ))
    }

    /// The parameter of the result that holds the adjoint of the entry's buffer `buffer`.
    fn adjoint_of(&self, buffer: u32) -> Result<u32, AutodiffError> {
        let listed = self.wrt.iter().position(|&p| p == buffer as usize);
        let i = listed.ok_or_else(|| {
            unsupported(
                "a float buffer passed to a custom reverse derivative that is not differentiated",
            )
        })?;
        Ok((self.entry.params.len() + i) as u32)
    }

    /// The body of `f` inlined with its parameters set as `to` says; and the locals that then hold what it returns.
    fn body(&mut self, f: &KernelFn, to: &Bindings) -> Result<(Block, Vec<u32>), AutodiffError> {
        let mut out = Vec::new();
        let mut memory = to.buffers.iter();
        let buffers = f
            .params
            .iter()
            .map(|p| match p.kind {
                ParamKind::Buffer { .. } => memory.next().copied(),
                _ => None,
            })
            .map(|m| m.unwrap_or(Memory::Buffer(0)))
            .collect();
        let frame = Frame {
            base: self.locals.len() as u32,
            first_alloc: self.adopt(f, &mut out),
            buffers,
        };
        self.locals.extend_from_slice(&f.locals);
        for (local, &argument) in f.params.iter().flat_map(scalar_locals).zip(&to.scalars) {
            out.push(Stmt::Let {
                local: frame.local(local),
                init: E::Local(argument),
            });
        }
        out.extend(self.block(f, &frame, &f.body)?.0);
        let results = f.all_results().map(|l| frame.local(l)).collect();
        Ok((Block(out), results))
    }

    fn fresh(&mut self, decl: LocalDecl) -> u32 {
        self.locals.push(decl);
        (self.locals.len() - 1) as u32
    }

    /// Append a copy of the allocations of `f` for one inlined call, and return the index of the first. The call starts
    /// with their initial values again, so those are stored at the call, not declared on the copy.
    fn adopt(&mut self, f: &KernelFn, out: &mut Vec<Stmt>) -> u32 {
        let first = self.allocs.len() as u32;
        for a in &f.allocs {
            let mut copy = a.clone();
            copy.name = format!("{}_{}{}", a.name, f.name, self.calls);
            if let Some(values) = copy.init.take() {
                initialise(self.allocs.len() as u32, a.elem, &values, out);
            }
            self.allocs.push(copy);
        }
        first
    }

    /// Function `callee`, if it can be inlined into `caller`, with its early exits rewritten and the flags that took.
    fn callee(
        &mut self,
        caller: &KernelFn,
        callee: u32,
    ) -> Result<(KernelFn, BTreeSet<u32>), AutodiffError> {
        let mut f = self.module.fns[callee as usize]
            .resolve_aggregates()
            .into_owned();
        let mut flags = BTreeSet::new();
        exits::lower(&mut f, &mut flags);
        if f.max_depth.is_some() {
            return Err(unsupported("a recursive function"));
        }
        if f.compute != caller.compute {
            return Err(AutodiffError::MixedFloat(format!("function {callee}")));
        }
        for a in &f.allocs {
            check_adoptable(a)?;
        }
        self.calls += 1;
        if self.calls > MOST_CALLS {
            return Err(unsupported(format!(
                "reverse mode of more than {MOST_CALLS} inlined calls"
            )));
        }
        Ok((f, flags))
    }
}

/// Refuse a callee's allocation that its copy in the caller would not stand for: a size that names a parameter would
/// name the caller's. A checked module has no callee allocation that is not `Private`.
fn check_adoptable(a: &AllocDecl) -> Result<(), AutodiffError> {
    if matches!(a.extent, Extent::Static(_)) && a.dyn_layout.is_none() {
        return Ok(());
    }
    let what = "reverse mode of a callee allocation sized by a parameter";
    Err(unsupported(what))
}

/// Store `values` into the elements of allocation `alloc`: one entry per element of type `elem`, an integer as its
/// value and a float as its bit pattern.
fn initialise(alloc: u32, elem: ElementKind, values: &[i128], out: &mut Vec<Stmt>) {
    for (i, &v) in values.iter().enumerate() {
        let value = if is_integer(elem) {
            E::ConstInt(v, elem)
        } else {
            let bits = match elem {
                ElementKind::F16 | ElementKind::Bf16 => ElementKind::U16,
                ElementKind::F64 => ElementKind::U64,
                _ => ElementKind::U32,
            };
            E::Bitcast(Box::new(E::ConstInt(v, bits)), elem)
        };
        let index = E::ConstInt(i as i128, ElementKind::U32);
        out.push(Stmt::Store {
            place: Place::Alloc { alloc, index },
            value,
        });
    }
}

/// Bind the parameters of `f`, whose body takes the frame `inner`, to the arguments of a call made at `at` in `caller`.
fn bind_arguments(
    f: &KernelFn,
    (caller, at): (&KernelFn, &Frame),
    args: &[CallArg],
    inner: &mut Frame,
    out: &mut Vec<Stmt>,
) -> Result<(), AutodiffError> {
    for (p, (param, arg)) in f.params.iter().zip(args).enumerate() {
        match (&param.kind, arg) {
            (ParamKind::Buffer { .. }, CallArg::Buffer(b)) => {
                inner.buffers[p] = at.buffers[*b as usize];
            }
            (ParamKind::Buffer { .. }, CallArg::Alloc(a)) => {
                inner.buffers[p] = Memory::Alloc(at.first_alloc + a);
            }
            (ParamKind::Scalar { local, .. }, CallArg::Scalar(e)) => out.push(Stmt::Let {
                local: inner.local(*local),
                init: at.expr(e),
            }),
            (ParamKind::Struct { fields }, arg) if fields.iter().all(|f| f.pointer.is_none()) => {
                for (j, field) in fields.iter().enumerate() {
                    out.push(Stmt::Let {
                        local: inner.local(field.local),
                        init: at.expr(&field_value(caller, arg, j)?),
                    });
                }
            }
            _ => return Err(unsupported("reverse mode of this form of call argument")),
        }
    }
    Ok(())
}

/// A call, in `caller` inlined at `at`, of a function whose reverse derivative the caller supplied.
struct CustomSite<'a> {
    caller: &'a KernelFn,
    at: &'a Frame,
    callee: u32,
    derivative: u32,
    args: &'a [CallArg],
    results: &'a [u32],
}

/// The value `arg`, an argument of a struct parameter, gives field `j`.
pub(crate) fn field_value(caller: &KernelFn, arg: &CallArg, j: usize) -> Result<E, AutodiffError> {
    match arg {
        CallArg::Struct(values) => Ok(values[j].clone()),
        CallArg::Group(g) => Ok(E::Local(caller.groups[*g as usize].locals[j])),
        _ => Err(unsupported("this form of struct argument")),
    }
}
