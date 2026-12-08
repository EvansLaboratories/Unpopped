// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A GEMM generated from a stated schedule** (union rows CUTLASS 52 and 53): the generator reads a `ScheduleSpec`'s
//! tile hierarchy (block, warp, instruction) and stage count, and builds the thread-to-element mapping, the `Shared`
//! ring and the `cp.async` prefetch depth from them. A field it does not honour is declined by name. Every honoured
//! schedule gives the hand GEMM; wrong kernels fail by value or trap.

use unpopped::exec::{AllocDecl, ExecId, Extent, LaunchShape, MemorySpace, Scope};
use unpopped::ir::ScalarExpr;
use unpopped::kernel::{
    BarrierKind, Block, BufferRole, CacheHint, KernelFn, LocalDecl, Param, Place, Stmt,
    check_kernel,
};
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::{KernelArg, KernelTrap};
use unpopped::oracle::kernel_launch::run_launch;
use unpopped::schedule::{
    ScheduleField, ScheduleSpec, StageCount, TileDims, TileHierarchy, WorkDivision,
};
use unpopped_vocab::ElementKind::{I32, U32};

/// The block tile this generator is built for: `m = n = 8`, so 64 threads are two warps.
const M: u32 = 8;
const N: u32 = 8;
const CK: u32 = 8;
const CHUNKS: u32 = 3;
const K: u32 = CK * CHUNKS;
const THREADS: u32 = M * N;
const WARP: u32 = 32;
/// Elements of one ring stage: an `M x CK` tile of `a`, then a `CK x N` tile of `b`.
const STAGE: u32 = M * CK + CK * N;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    None,
    /// Every chunk's `b` tile is fetched from chunk 0.
    BNeverAdvances,
    /// The last instruction-sized `k` slice of each chunk is skipped.
    DropsLastSlice,
    /// The wait leaves one group too many in flight.
    WaitsTooLittle,
}

fn c(v: u32) -> ScalarExpr {
    ScalarExpr::ConstInt(i128::from(v), U32)
}

fn tid() -> ScalarExpr {
    ScalarExpr::Exec(ExecId::ThreadIdx(0))
}

fn add(a: ScalarExpr, b: ScalarExpr) -> ScalarExpr {
    ScalarExpr::Add(Box::new(a), Box::new(b))
}

fn mul(a: ScalarExpr, b: u32) -> ScalarExpr {
    ScalarExpr::Mul(Box::new(a), Box::new(c(b)))
}

fn div(a: ScalarExpr, b: u32) -> ScalarExpr {
    ScalarExpr::Div(Box::new(a), Box::new(c(b)))
}

fn rem(a: ScalarExpr, b: u32) -> ScalarExpr {
    ScalarExpr::Sub(Box::new(a.clone()), Box::new(mul(div(a, b), b)))
}

/// The output row and column of the calling thread, from the warp and instruction tiles.
fn element(warp: TileDims, instr: TileDims) -> [ScalarExpr; 2] {
    let (w, lane) = (div(tid(), WARP), rem(tid(), WARP));
    let warps_n = N / warp.n;
    let per = instr.m * instr.n;
    let (atom, within) = (div(lane.clone(), per), rem(lane, per));
    let atoms_n = warp.n / instr.n;
    let row = add(
        mul(div(w.clone(), warps_n), warp.m),
        add(
            mul(div(atom.clone(), atoms_n), instr.m),
            div(within.clone(), instr.n),
        ),
    );
    let col = add(
        mul(rem(w, warps_n), warp.n),
        add(mul(rem(atom, atoms_n), instr.n), rem(within, instr.n)),
    );
    [row, col]
}

struct Plan {
    warp: TileDims,
    instr: TileDims,
    stages: u32,
}

/// Honour the spec, or name the first field that cannot be honoured.
fn plan(s: &ScheduleSpec) -> Result<Plan, &'static str> {
    if s.work != WorkDivision::DataParallel {
        return Err(ScheduleField::WorkDivision.name());
    }
    if s.epilogue.is_some() {
        return Err(ScheduleField::Epilogue.name());
    }
    if s.cluster.is_some() {
        return Err(ScheduleField::Cluster.name());
    }
    let t = s.tile.ok_or(ScheduleField::Tile.name())?;
    if t.cta != TileDims::new(M, N, CK) {
        return Err(ScheduleField::Tile.name());
    }
    let warp = t.warp.ok_or(ScheduleField::WarpTile.name())?;
    if warp.m * warp.n != WARP || warp.k != CK {
        return Err(ScheduleField::WarpTile.name());
    }
    let instr = t.instr.ok_or(ScheduleField::InstrTile.name())?;
    let stages = match s.stages {
        StageCount::Fixed(n) => n,
        _ => 2,
    };
    if s.smem_carveout_bytes
        .is_some_and(|bytes| bytes < stages * STAGE * 4)
    {
        return Err(ScheduleField::SmemCarveout.name());
    }
    Ok(Plan {
        warp,
        instr,
        stages,
    })
}

fn global(buffer: u32, index: ScalarExpr) -> Place {
    Place::Logical {
        buffer,
        coords: vec![index],
    }
}

fn ring(index: ScalarExpr) -> Place {
    Place::Alloc { alloc: 0, index }
}

/// Fetch both tiles of `chunk` into its stage: one element of each per thread.
fn fetch(chunk: u32, stages: u32, fault: Fault) -> [Stmt; 2] {
    let base = (chunk % stages) * STAGE;
    let b_chunk = if fault == Fault::BNeverAdvances {
        0
    } else {
        chunk
    };
    let a_src = add(mul(div(tid(), CK), K), add(c(chunk * CK), rem(tid(), CK)));
    let b_src = add(mul(add(c(b_chunk * CK), div(tid(), N)), N), rem(tid(), N));
    let copy = |dst, src| Stmt::CopyAsync {
        valid: None,
        cache: CacheHint::Auto,
        l2_prefetch: None,
        dst,
        src,
        elems: 1,
    };
    [
        copy(ring(add(c(base), tid())), global(0, a_src)),
        copy(ring(add(c(base + M * CK), tid())), global(1, b_src)),
    ]
}

fn barrier() -> Stmt {
    Stmt::Barrier {
        scope: Scope::Block,
        kind: BarrierKind::Full,
    }
}

/// Accumulate one chunk, an instruction-sized `k` slice at a time. Locals: 0 the sum, 1 the row, 2 the column.
fn consume(chunk: u32, p: &Plan, fault: Fault, locals: &mut Vec<LocalDecl>) -> Vec<Stmt> {
    let base = (chunk % p.stages) * STAGE;
    let mut slices = CK / p.instr.k;
    if fault == Fault::DropsLastSlice {
        slices -= 1;
    }
    let mut out = Vec::new();
    for k in 0..slices * p.instr.k {
        let a = u32::try_from(locals.len()).unwrap();
        locals.extend([LocalDecl::scalar(I32), LocalDecl::scalar(I32)]);
        let row = ScalarExpr::Local(1);
        let col = ScalarExpr::Local(2);
        out.push(Stmt::Load {
            local: a,
            place: ring(add(c(base + k), mul(row, CK))),
        });
        out.push(Stmt::Load {
            local: a + 1,
            place: ring(add(c(base + M * CK + k * N), col)),
        });
        let product = ScalarExpr::Mul(
            Box::new(ScalarExpr::Local(a)),
            Box::new(ScalarExpr::Local(a + 1)),
        );
        out.push(Stmt::Assign {
            local: 0,
            value: add(ScalarExpr::Local(0), product),
        });
    }
    out
}

/// Prefetch `stages - 1` chunks ahead, then fetch, wait and consume each chunk in turn.
fn pipeline(p: &Plan, fault: Fault, locals: &mut Vec<LocalDecl>) -> Vec<Stmt> {
    let mut body = Vec::new();
    let ahead = p.stages - 1;
    for chunk in 0..ahead.min(CHUNKS) {
        body.extend(fetch(chunk, p.stages, fault));
        body.push(Stmt::AsyncCommit);
    }
    // with fewer chunks than the prefetch depth, pad with empty groups so the wait below counts the same
    body.extend((CHUNKS..ahead).map(|_| Stmt::AsyncCommit));
    for chunk in 0..CHUNKS {
        if chunk + ahead < CHUNKS {
            body.extend(fetch(chunk + ahead, p.stages, fault));
        }
        body.push(Stmt::AsyncCommit);
        let pending = ahead + u32::from(fault == Fault::WaitsTooLittle);
        body.push(Stmt::AsyncWait { pending });
        body.push(barrier());
        body.extend(consume(chunk, p, fault, locals));
        body.push(barrier());
    }
    body
}

/// The kernel for `spec`: `a` is `M x K`, `b` is `K x N`, `out` is `M x N`, all `I32`.
fn gemm(spec: &ScheduleSpec, fault: Fault) -> Result<KernelFn, &'static str> {
    let p = plan(spec)?;
    let [row, col] = element(p.warp, p.instr);
    let mut locals = vec![
        LocalDecl::scalar(I32),
        LocalDecl::scalar(U32),
        LocalDecl::scalar(U32),
    ];
    let mut body = vec![
        Stmt::Let {
            local: 0,
            init: ScalarExpr::ConstInt(0, I32),
        },
        Stmt::Let {
            local: 1,
            init: row,
        },
        Stmt::Let {
            local: 2,
            init: col,
        },
    ];
    body.extend(pipeline(&p, fault, &mut locals));
    body.push(Stmt::AsyncWait { pending: 0 });
    body.push(Stmt::Store {
        place: global(2, add(mul(ScalarExpr::Local(1), N), ScalarExpr::Local(2))),
        value: ScalarExpr::Local(0),
    });
    let buffer = |name, role| Param::buffer(name, I32, role, Some(1));
    Ok(KernelFn::new(
        "scheduled_gemm",
        I32,
        vec![
            buffer("a", BufferRole::Read),
            buffer("b", BufferRole::Read),
            buffer("out", BufferRole::Write),
        ],
        locals,
        Block(body),
    )
    .with_allocs(vec![AllocDecl::new(
        "ring",
        MemorySpace::Shared,
        I32,
        Extent::Static(p.stages * STAGE),
    )])
    .with_launch(LaunchShape::new([THREADS, 1, 1], [1, 1, 1]))
    .with_schedule(spec.clone()))
}

fn spec(warp: [u32; 2], instr: [u32; 3], stages: u32) -> ScheduleSpec {
    ScheduleSpec {
        tile: Some(TileHierarchy {
            cta: TileDims::new(M, N, CK),
            warp: Some(TileDims::new(warp[0], warp[1], CK)),
            instr: Some(TileDims::new(instr[0], instr[1], instr[2])),
        }),
        stages: StageCount::Fixed(stages),
        smem_carveout_bytes: Some(stages * STAGE * 4),
        ..ScheduleSpec::default()
    }
}

fn operands() -> (Vec<i32>, Vec<i32>) {
    let a = (0..M * K).map(|i| (i * 7 % 23) as i32 - 11).collect();
    let b = (0..K * N).map(|i| (i * 5 % 19) as i32 - 9).collect();
    (a, b)
}

fn reference() -> Vec<f64> {
    let (a, b) = operands();
    let (m, n, k) = (M as usize, N as usize, K as usize);
    (0..m * n)
        .map(|e| {
            let sum: i32 = (0..k).map(|p| a[e / n * k + p] * b[p * n + e % n]).sum();
            f64::from(sum)
        })
        .collect()
}

fn run(k: &KernelFn) -> Result<Vec<f64>, KernelTrap> {
    assert_eq!(check_kernel(k), Ok(()));
    let (a, b) = operands();
    let buffer = |v: &[i32]| KernelArg::Buffer(TypedBuffer::from_i32(&[v.len() as i64], v));
    let mut args = [buffer(&a), buffer(&b), buffer(&vec![0; (M * N) as usize])];
    run_launch(k, &mut args)?;
    let KernelArg::Buffer(out) = &args[2] else {
        unreachable!("a buffer")
    };
    Ok(out.to_f64_vec())
}

#[test]
fn every_stated_hierarchy_and_stage_count_gives_the_gemm() {
    let hierarchies = [
        ([4, 8], [2, 4, 4]),
        ([8, 4], [4, 2, 8]),
        ([4, 8], [1, 1, 1]),
    ];
    for (warp, instr) in hierarchies {
        for stages in 1..=4 {
            let k = gemm(&spec(warp, instr, stages), Fault::None).expect("honoured");
            assert_eq!(run(&k), Ok(reference()), "{warp:?} {instr:?} x{stages}");
        }
    }
}

#[test]
fn the_stage_count_sizes_the_ring() {
    for stages in [1, 3] {
        let k = gemm(&spec([4, 8], [2, 4, 4], stages), Fault::None).expect("honoured");
        assert_eq!(k.allocs[0].extent, Extent::Static(stages * STAGE));
    }
}

#[test]
fn a_wrong_pipeline_gives_a_wrong_product() {
    let s = spec([4, 8], [2, 4, 4], 2);
    for fault in [Fault::BNeverAdvances, Fault::DropsLastSlice] {
        let got = run(&gemm(&s, fault).expect("honoured")).expect("runs");
        assert_ne!(got, reference(), "{fault:?}");
    }
}

#[test]
fn waiting_for_too_little_traps() {
    let s = spec([4, 8], [2, 4, 4], 2);
    let k = gemm(&s, Fault::WaitsTooLittle).expect("honoured");
    assert!(run(&k).is_err());
}

#[test]
fn a_field_the_generator_cannot_honour_is_declined_by_name() {
    let base = spec([4, 8], [2, 4, 4], 2);
    let declined = |edit: fn(&mut ScheduleSpec)| {
        let mut s = base.clone();
        edit(&mut s);
        gemm(&s, Fault::None).err()
    };
    assert_eq!(declined(|_| {}), None, "the control");
    assert_eq!(
        declined(|s| s.smem_carveout_bytes = Some(2 * STAGE * 4 - 1)),
        Some("shared-memory carveout")
    );
    assert_eq!(
        declined(|s| s.work = WorkDivision::StreamK),
        Some("work division")
    );
    assert_eq!(
        declined(|s| s.cluster = Some([2, 1, 1])),
        Some("cluster shape")
    );
    assert_eq!(declined(|s| s.tile = None), Some("tile"));
}
