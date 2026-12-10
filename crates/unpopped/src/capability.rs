// SPDX-License-Identifier: MIT OR Apache-2.0
//! What a target *can do*, as the numbers a schedule chooser needs.
//!
//! # Why this exists
//!
//! Unpopped chooses **one** hardware-dependent thing: [`crate::plan::HalfArith`],
//! which reads this table's arithmetic-throughput figures to decide whether
//! 16-bit floats compute natively or in f32 (it promotes only on sm_61). Every
//! other decision is still the caller's. A caller hands
//! [`crate::generate`] a finished [`unpopped_vocab::StructureKey`] — `vec_width` included — and
//! the plan gate honours it. That is the right default (the key names the
//! *request*, and a key that named one particular answer could not be compared
//! against another), but it means a caller who does not already know a good
//! `vec_width` for their device has nowhere to ask.
//!
//! This module is the asking. It carries **no policy** — it does not decide a
//! schedule, it states what the hardware permits, so that a *variant* chooser
//! can enumerate what is legal and a measurement can pick.
//!
//! # Where candidates actually live, corrected by measurement
//!
//! A first design had this feeding a generator of alternative
//! [`unpopped_vocab::StructureKey`]s. **That is not expressible, and the reason is load-bearing
//! rather than incidental:** every field of a key is *derived* from
//! `(op, operands, target)` — `idx` from the largest offset, `work` from
//! `frame_work_class`, and `vec_width` from the operand's own alignment and
//! extent via `classify_vec_width`. **A key is a pure function of the request,
//! so two candidates for one request cannot differ in it.**
//!
//! That is the identity property working as intended — the key names the
//! request, which is exactly what lets N kernels compete inside one cell — but
//! it means variation belongs somewhere else. **That somewhere is
//! [`crate::backend::Backend::lower_variants`]**, which already returns a
//! `Vec<Variant>` carrying a `tag`, its kernels, and a
//! [`crate::backend::VariantFidelity`]. Candidates share a `structure_key` and
//! differ by revision hash, which is precisely the shape a consumer's profiler
//! keys siblings on.
//!
//! So: capabilities inform **which variants are worth emitting**, not which key
//! to build.
//!
//! # Two sources, and only one of them is authoritative
//!
//! **Per-device facts must be queried.** `multiprocessor_count`, L2 size and
//! clocks vary between parts that share a compute capability — an RTX 4070 and a
//! 4090 are both `sm_89` with *identical* per-SM limits and very different SM
//! counts. A caller holding a live device should build a `TargetCapabilities`
//! from its own driver query ([`TargetCapabilities::from_queried`]); through
//! `baracuda-driver` that is `Device::attribute`, which is public and generic
//! over `CUdevice_attribute`, so every field below is reachable.
//!
//! **The static table is for ahead-of-time generation only** — building a kernel
//! for a device that is not in the machine. [`cuda_capabilities`] is transcribed
//! from NVIDIA's *Technical Specifications per Compute Capability* table, and
//! transcription is exactly the step that goes stale: a queried value always
//! wins over a row here, and the row exists so that a cross-compile is possible
//! at all, not because it is a better answer.
//!
//! **An unknown compute capability returns `None`, never a nearby row.** A
//! future architecture that is not in this table is a `None` the caller must
//! handle, because a plausible-looking wrong row is the failure mode that does
//! not announce itself — a tile sized against the wrong shared-memory limit
//! still compiles, still runs, and is merely slower or illegal.

use crate::exec::SubgroupSize;
use unpopped_vocab::{TargetId, VecWidth};

/// The resource limits a schedule chooser needs, for one target.
///
/// # ⚠️ THESE ARE TARGET PROPERTIES. A LAUNCHER NEEDS THE DEVICE'S OWN ANSWER.
///
/// Every field here is a **static property of a compute capability, known at EMIT
/// time**. That is the right thing for deciding **what to OFFER**: *should this
/// variant be emitted for this target at all?*
///
/// ⚠️ **It is the wrong thing for deciding what to RUN.** A launcher executes on a
/// specific device, after compilation, and must ask that device — on CUDA,
/// `cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)` rather
/// than a row from this table. **A static figure baked into a launcher asserts a
/// fact about the target the code was BUILT for, not the device it is RUNNING
/// on.**
///
/// **The two coincide in the normal case, which is exactly why this class of bug
/// survives** — the substitution looks like an obvious cleanup and the field name
/// invites it. **baracuda talked themselves out of it while adopting 0.8.7 and
/// asked for this paragraph** (2026-09-06); they keep a runtime
/// `dynamic_smem_fits` in CUDA C and use this table only for emit-time offering.
///
/// **And a per-target table structurally CANNOT express the divergent case.**
/// vulkane measured `maxVectorComponents` **absent** on an integrated Radeon and
/// **1024** on an RTX 4070 — **one host, two answers.** A per-target row has
/// nowhere to put that, and should not try; a per-device query cannot be
/// evaluated at emit time, and should not try.
///
/// **The seam: the emitter decides what to OFFER, the launcher decides what to
/// RUN, and the same number means different things on the two sides of it.** Use
/// [`Self::from_queried`] — documented as the authoritative path — wherever a
/// live device is in hand.
///
/// # ⚠️ AND THESE LIMITS ARE NOT MONOTONIC IN THE ARCHITECTURE NUMBER
///
/// **A newer compute capability is NOT necessarily at least as capable.** Shared
/// memory per block, from [`cuda_capabilities`]:
///
/// ```text
/// sm_80   166_912
/// sm_86   101_376
/// sm_87   166_912
/// sm_89   101_376   <- LOWER than sm_80 and sm_87, higher arch number
/// sm_90   232_448
/// ```
///
/// ⚠️ **Any consumer reasoning "newer architecture, so at least as much" is wrong
/// on real hardware, and sm_89 is the counterexample sitting in the middle of the
/// range.** baracuda hit this on-device 2026-09-06: one kernel/dtype/head_dim is
/// unsupportable on sm_89 (needs 131840, cap 101376) and **fits on both sm_80 and
/// sm_90.**
///
/// **Cross-validated:** the three rows they measured on live devices —
/// `sm_80 166912`, `sm_89 101376`, `sm_90 232448` — **match this static table
/// exactly.** A compile-time table and a driver query agreeing on the
/// counterexample is the strongest check either could get.
///
/// **This is also why [`cuda_capabilities`] returns `None` for an unknown
/// capability rather than the nearest lower row.** ⚠️ **A nearest-neighbour
/// fallback silently assumes monotonicity**, and on this table it would hand
/// `sm_89` a figure 65 KiB too large.
///
/// `#[non_exhaustive]`: this grows as choosers learn to use more of the machine
/// (L2 size, memory bandwidth, tensor-core shapes), and a caller must not be
/// broken by a field it does not read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TargetCapabilities {
    /// Threads in one block / workgroup.
    pub max_threads_per_block: u32,
    /// Bytes of shared / group memory one **block** may hold. On CUDA this is
    /// the opt-in maximum (`cudaFuncSetAttribute`), not the 48 KiB default.
    pub max_shared_mem_per_block: u32,
    /// Bytes of shared memory per SM — the occupancy denominator, and larger
    /// than the per-block figure on every architecture that has both.
    pub max_shared_mem_per_sm: u32,
    /// 32-bit registers per SM.
    pub regs_per_sm: u32,
    /// Registers one thread may use before spilling.
    pub max_regs_per_thread: u32,
    /// Warp / subgroup width.
    pub warp_size: u32,
    /// Resident warps per SM at full occupancy.
    pub max_warps_per_sm: u32,
    /// Resident blocks per SM.
    pub max_blocks_per_sm: u32,
    /// Widest single vector access, in bytes (CUDA's `float4` is 16).
    pub max_vector_bytes: u32,
    /// SM count — **per device, not per compute capability**. `None` when only
    /// the capability is known, which is why it is not a bare `u32`: a
    /// cross-compile genuinely does not know it, and defaulting would invent a
    /// number that an occupancy calculation would then trust.
    pub multiprocessor_count: Option<u32>,
    /// 16-bit floating-point add/multiply/multiply-add **results per clock per
    /// SM**: NVIDIA's *Throughput of Native Arithmetic Instructions* table.
    /// `None` when the table has no column for this capability, and always
    /// `None` from [`Self::from_queried`]: no driver attribute reports it.
    ///
    /// Read it only next to [`Self::fp32_results_per_clk_per_sm`]. The ratio
    /// is the fact: sm_61 (the P40) does 2 against fp32's 128, so f16 math
    /// there is ~64x slower than computing in f32. See
    /// [`crate::plan::HalfArith`].
    pub fp16_results_per_clk_per_sm: Option<u32>,
    /// 32-bit floating-point add/multiply/multiply-add results per clock per
    /// SM, from the same table and with the same `None` rules.
    pub fp32_results_per_clk_per_sm: Option<u32>,
}

impl TargetCapabilities {
    /// Build from values a caller queried off a live device.
    ///
    /// This is the authoritative path. Every argument corresponds to a driver
    /// attribute rather than to a table row, so it stays correct for parts that
    /// did not exist when this crate was written.
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "one argument per queried device limit; the constructor mirrors the driver query field for field"
    )]
    pub fn from_queried(
        max_threads_per_block: u32,
        max_shared_mem_per_block: u32,
        max_shared_mem_per_sm: u32,
        regs_per_sm: u32,
        max_regs_per_thread: u32,
        warp_size: u32,
        max_warps_per_sm: u32,
        max_blocks_per_sm: u32,
        max_vector_bytes: u32,
        multiprocessor_count: Option<u32>,
    ) -> Self {
        Self {
            max_threads_per_block,
            max_shared_mem_per_block,
            max_shared_mem_per_sm,
            regs_per_sm,
            max_regs_per_thread,
            warp_size,
            max_warps_per_sm,
            max_blocks_per_sm,
            max_vector_bytes,
            multiprocessor_count,
            fp16_results_per_clk_per_sm: None,
            fp32_results_per_clk_per_sm: None,
        }
    }

    /// Attach arithmetic throughput a caller knows from a source of its own.
    ///
    /// [`Self::from_queried`] leaves both rates `None` because no driver
    /// attribute reports them. A caller that has a sourced figure for its part
    /// supplies it here, and a guess must not be.
    #[must_use]
    pub fn with_arith_throughput(mut self, fp16: Option<u32>, fp32: Option<u32>) -> Self {
        self.fp16_results_per_clk_per_sm = fp16;
        self.fp32_results_per_clk_per_sm = fp32;
        self
    }

    /// The widest [`VecWidth`] legal for `elem_bytes`-sized elements here.
    ///
    /// Legality only — a wider access being *permitted* says nothing about it
    /// being *faster*, which is a measurement rather than a property. Returns
    /// `Scalar` when even `V2` would exceed [`Self::max_vector_bytes`].
    #[must_use]
    pub fn widest_vec_width(&self, elem_bytes: u32) -> VecWidth {
        if elem_bytes == 0 {
            return VecWidth::Scalar;
        }
        let fits = |lanes: u32| elem_bytes.saturating_mul(lanes) <= self.max_vector_bytes;
        if fits(8) {
            VecWidth::V8
        } else if fits(4) {
            VecWidth::V4
        } else if fits(2) {
            VecWidth::V2
        } else {
            VecWidth::Scalar
        }
    }

    /// Blocks resident per SM at `threads_per_block`, ignoring registers and
    /// shared memory.
    ///
    /// **This is a ceiling, not an occupancy figure.** Real occupancy also
    /// depends on registers per thread, which `ptxas` decides and does not
    /// publish — so it is not computable before emission, only measurable after
    /// (`ptxas -v`). A chooser should use this to discard the clearly illegal
    /// and leave the ranking to measurement.
    #[must_use]
    pub fn block_ceiling(&self, threads_per_block: u32) -> u32 {
        if threads_per_block == 0 || self.warp_size == 0 {
            return 0;
        }
        let warps = threads_per_block.div_ceil(self.warp_size);
        if warps == 0 {
            return 0;
        }
        (self.max_warps_per_sm / warps).min(self.max_blocks_per_sm)
    }
}

/// The limits a launch has to fit on one device, in terms every target reports.
///
/// [`TargetCapabilities`] also carries per-SM figures (registers, resident warps and blocks) that a Vulkan device does not
/// report, so [`TargetCapabilities::from_queried`] cannot be filled there. This type holds only what a launch is refused
/// for, queried off the live device; check a kernel against it with
/// [`check_device_limits`](crate::kernel_interface::check_device_limits). It is for deciding what to run: no builder picks
/// a launch shape from it.
///
/// On Vulkan the four values are `maxComputeWorkGroupSize`, `maxComputeWorkGroupInvocations`,
/// `maxComputeSharedMemorySize` and `minSubgroupSize..=maxSubgroupSize`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceLimits {
    /// Largest block / workgroup extent on each axis.
    pub max_block: [u32; 3],
    /// Largest number of threads / invocations in one block (the product of the three extents).
    pub max_invocations: u32,
    /// Bytes of shared / workgroup memory one block may hold.
    pub max_shared_bytes: u32,
    /// The subgroup sizes the device can run, smallest to largest. A device with one size has `min == max`.
    pub subgroup: SubgroupSize,
}

impl DeviceLimits {
    /// Build from values a caller queried off a live device.
    #[must_use]
    pub const fn new(
        max_block: [u32; 3],
        max_invocations: u32,
        max_shared_bytes: u32,
        subgroup: SubgroupSize,
    ) -> Self {
        Self {
            max_block,
            max_invocations,
            max_shared_bytes,
            subgroup,
        }
    }
}

/// Per-compute-capability limits for CUDA, transcribed from NVIDIA's
/// per-compute-capability tables.
///
/// **Keyed by capability, not by part.** Every `sm_89` device has these
/// per-SM limits whatever its SM count, which is why `multiprocessor_count` is
/// `None` here and must be queried.
///
/// Returns `None` for a capability this table does not carry. **Deliberately
/// not "the nearest row"**: answering an absent capability with a neighbour's
/// figures would be a wrong answer wearing a right one's clothes.
///
/// # Sources: two NVIDIA editions, because CUDA 13 dropped the older archs
///
/// Re-transcribed 2026-10-02 by parsing the HTML tables, with `colspan`
/// expansion and column labels read, never positionally guessed:
///
/// * **(A)** *CUDA Programming Guide*, appendix "Compute Capabilities", Tables
///   30 (SM info) and 31 (memory), docs.nvidia.com, "Last updated on Sep 10,
///   2026" (page sha256 `6d1b79c6...`). It covers 7.5, 8.0, 8.6, 8.7, 8.9, 9.0,
///   10.0, 10.3, 10.7, 11.0 and 12.x, and **nothing older**.
/// * **(B)** *CUDA C++ Programming Guide* 12.9.1 (archive), "Technical
///   Specifications per Compute Capability", "Last updated on Jun 09, 2025"
///   (page sha256 `06499a0c...`). It is used for **6.1, 7.0 and 7.2 only**,
///   which (A) no longer lists.
///
/// The four shared constants below (1024 threads/block, 64 K registers/SM,
/// 255 registers/thread, warp 32) hold in every row of both sources.
///
/// **(A) and (B) disagree on 12.x blocks/SM**: (B) gives 32 for 12.0, (A) gives
/// 24 for 12.x. The row uses **(A)**, NVIDIA's later statement. A launcher must
/// query the device anyway (see [`TargetCapabilities`]). The figures here decide
/// what to *offer*, not what to *run*.
///
/// # Verified how
///
/// | rows | the installed toolkit (CUDA 13.3) accepts the arch | verified on hardware |
/// |---|---|---|
/// | 8.9 | yes | yes (RTX 4070, the only GPU on the build box) |
/// | 7.5, 8.0, 8.6, 8.7, 9.0, 10.0, 10.3, 11.0, 12.0, 12.1 | yes | no, compile-level only |
/// | 6.1, 7.0, 7.2 | **no** (CUDA 13.3's `nvcc --list-gpu-arch` starts at `compute_75`); **yes in CUDA 12.9.2**, installed user-local beside it: its `nvcc --list-gpu-arch` lists `compute_61`/`70`/`72`, and its NVRTC compiles sm_61/sm_70 cubins (measured 2026-10-02). Its `nvcc` cannot build on this machine (Visual Studio 18's STL needs CUDA 13.2+), so a full `nvcc` build belongs on a Linux runner | no; 6.1 awaits the P40 |
///
/// **Deliberately absent**, and `None`:
/// * **10.7**: in (A), but CUDA 13.3 does not accept `compute_107`.
/// * **8.8**: CUDA 13.3 accepts `compute_88`, but neither source tabulates it.
/// * Anything below 6.1: out of scope (the sm_61-through-latest ruling).
#[must_use]
pub fn cuda_capabilities(major: u32, minor: u32) -> Option<TargetCapabilities> {
    // smem_block, smem_sm, warps_sm, blocks_sm
    let (smem_block, smem_sm, warps_sm, blocks_sm) = match (major, minor) {
        // (B) 12.9.1: 48 KB/block, 96 KB/SM, 64 warps, 32 blocks.
        (6, 1) => (49_152, 98_304, 64, 32),
        // (B) 12.9.1: 96 KB/block, 96 KB/SM, 64 warps, 32 blocks.
        (7, 0) | (7, 2) => (98_304, 98_304, 64, 32),
        (7, 5) => (65_536, 65_536, 32, 16),
        (8, 0) => (166_912, 167_936, 64, 32),
        (8, 6) => (101_376, 102_400, 48, 16),
        (8, 7) => (166_912, 167_936, 48, 16),
        (8, 9) => (101_376, 102_400, 48, 24),
        (9, 0) => (232_448, 233_472, 64, 32),
        // (A): 227 KB/block, 228 KB/SM, 64 warps, 32 blocks.
        (10, 0) | (10, 3) => (232_448, 233_472, 64, 32),
        // (A): 227 KB/block, 228 KB/SM, 48 warps, 24 blocks.
        (11, 0) => (232_448, 233_472, 48, 24),
        // (A) "12.x": 99 KB/block, 100 KB/SM, 48 warps, 24 blocks (see the
        // (A)/(B) disagreement on blocks above).
        (12, 0) | (12, 1) => (101_376, 102_400, 48, 24),
        _ => return None,
    };
    let (fp16, fp32) = cuda_arith_throughput(major, minor);
    Some(TargetCapabilities {
        max_threads_per_block: 1024,
        max_shared_mem_per_block: smem_block,
        max_shared_mem_per_sm: smem_sm,
        regs_per_sm: 65_536,
        max_regs_per_thread: 255,
        warp_size: 32,
        max_warps_per_sm: warps_sm,
        max_blocks_per_sm: blocks_sm,
        max_vector_bytes: 16,
        multiprocessor_count: None,
        fp16_results_per_clk_per_sm: fp16,
        fp32_results_per_clk_per_sm: fp32,
    })
}

/// `(fp16, fp32)` add/multiply/multiply-add results per clock per SM.
///
/// # Source
///
/// Every number is from source **(B)** of [`cuda_capabilities`]: *CUDA C++
/// Programming Guide* 12.9.1, "Throughput of Native Arithmetic Instructions
/// (Number of Results per Clock Cycle per Multiprocessor)", page sha256
/// `06499a0c6bfc6925cf54c76f6ba86a4986a081c44c602e10d4ef3b4f33a33865`. It was
/// read 2026-10-07 by parsing the HTML table with `colspan` expansion. The
/// table's columns are `5.0,5.2 | 5.3 | 6.0 | 6.1 | 6.2 | 7.x | 8.0 | 8.6 |
/// 8.9 | 9.0 | 10.0 | 12.0`.
///
/// * The `7.x` column is applied to 7.0, 7.2 and 7.5.
/// * The 8.0 and 8.6 fp16 cells read `256` with footnote 3: *"128 for
///   `__nv_bfloat16`"*. The figure here is the fp16 one.
/// * **No column, so `(None, None)`:** 8.7, 10.3, 11.0 and 12.1. The table
///   is not stretched to a neighbour, for the same reason the resource rows
///   are not (see [`TargetCapabilities`]).
fn cuda_arith_throughput(major: u32, minor: u32) -> (Option<u32>, Option<u32>) {
    match (major, minor) {
        (6, 1) => (Some(2), Some(128)),                    // (B) col 6.1
        (7, 0) | (7, 2) | (7, 5) => (Some(128), Some(64)), // (B) col 7.x
        (8, 0) => (Some(256), Some(64)),                   // (B) col 8.0
        (8, 6) => (Some(256), Some(128)),                  // (B) col 8.6
        (8, 9) => (Some(128), Some(128)),                  // (B) col 8.9
        (9, 0) => (Some(256), Some(128)),                  // (B) col 9.0
        (10, 0) => (Some(256), Some(128)),                 // (B) col 10.0
        (12, 0) => (Some(256), Some(128)),                 // (B) col 12.0
        _ => (None, None),
    }
}

/// Capabilities for a `cuda:sm<NN>` target token, when the table carries it.
///
/// Parses the capability set as NVIDIA's two-or-three digit `sm` form — `sm80`,
/// `sm90`, `sm90a` — and looks it up. Any other namespace returns `None`: a
/// `vulkan:` token's limits come from `VkPhysicalDeviceLimits`, not from here,
/// and inventing them from a CUDA table would be the same wrong-row error one
/// vendor over.
#[must_use]
pub fn capabilities_for(target: TargetId) -> Option<TargetCapabilities> {
    let token = target.as_str();
    let (ns, cap) = token.split_once(':')?;
    if ns != "cuda" {
        return None;
    }
    let digits = cap.strip_prefix("sm")?;
    // `sm90a` and friends: the trailing letter is an architecture-specific
    // feature flag, not a different resource envelope.
    let digits: String = digits.chars().take_while(char::is_ascii_digit).collect();
    let (major, minor) = match digits.len() {
        2 => (digits[0..1].parse().ok()?, digits[1..2].parse().ok()?),
        3 => (digits[0..2].parse().ok()?, digits[2..3].parse().ok()?),
        _ => return None,
    };
    cuda_capabilities(major, minor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use unpopped_vocab::ArchSku;

    /// Rows differ between capabilities.
    ///
    /// The failure this catches is a table that compiles and looks populated
    /// while every arm returns the same tuple — a copy-paste that a
    /// "does sm89 return Some?" test passes happily. Turing's 64 KiB and
    /// Hopper's 227 KiB are the widest spread in the table.
    #[test]
    fn the_table_discriminates_between_capabilities() {
        let t75 = cuda_capabilities(7, 5).expect("sm75 is in the table");
        let t90 = cuda_capabilities(9, 0).expect("sm90 is in the table");
        assert_ne!(
            t75.max_shared_mem_per_block, t90.max_shared_mem_per_block,
            "Turing and Hopper returned the same shared-memory limit"
        );
        assert_ne!(t75.max_warps_per_sm, t90.max_warps_per_sm);
        // Ada and Ampere-consumer share warps/SM but not blocks/SM: a table
        // keyed too coarsely would collapse them.
        let t86 = cuda_capabilities(8, 6).expect("sm86");
        let t89 = cuda_capabilities(8, 9).expect("sm89");
        assert_eq!(t86.max_warps_per_sm, t89.max_warps_per_sm);
        assert_ne!(
            t86.max_blocks_per_sm, t89.max_blocks_per_sm,
            "sm86 and sm89 differ in blocks/SM and the table lost it"
        );
    }

    /// An unknown capability is `None`, never the nearest row.
    ///
    /// This is the assertion the whole table rests on. A wrong row does not
    /// announce itself: a tile sized against another architecture's shared
    /// memory still compiles and still runs.
    #[test]
    fn an_unknown_capability_is_none_rather_than_a_neighbour() {
        // 10.7 is in NVIDIA's table but the installed toolkit rejects it; 8.8 is
        // the reverse. Both are deliberately absent, and their neighbours
        // (10.3, 8.9) are present, so a nearest-row fallback would answer.
        assert!(
            cuda_capabilities(10, 7).is_none(),
            "10.7: no toolkit accepts it here"
        );
        assert!(
            cuda_capabilities(8, 8).is_none(),
            "8.8: no NVIDIA table row"
        );
        assert!(cuda_capabilities(8, 5).is_none(), "8.5 does not exist");
        assert!(
            cuda_capabilities(6, 0).is_none(),
            "below 6.1 is out of scope"
        );
        assert!(
            cuda_capabilities(13, 0).is_none(),
            "a future arch is not guessed"
        );
        // Positive control: the same calls succeed for rows that exist.
        assert!(cuda_capabilities(10, 3).is_some() && cuda_capabilities(8, 9).is_some());
    }

    /// The rows added 2026-10-02, pinned to the transcribed source values, so a
    /// later edit to any of them is a deliberate, visible change. See the source
    /// notes on [`cuda_capabilities`].
    #[test]
    fn the_sm61_through_sm121_rows_match_their_sources() {
        // (cap, smem/block, smem/SM, warps/SM, blocks/SM)
        let rows = [
            ((6, 1), 49_152, 98_304, 64, 32),    // (B) 12.9.1
            ((10, 0), 232_448, 233_472, 64, 32), // (A)
            ((10, 3), 232_448, 233_472, 64, 32), // (A)
            ((11, 0), 232_448, 233_472, 48, 24), // (A)
            ((12, 0), 101_376, 102_400, 48, 24), // (A) "12.x"
            ((12, 1), 101_376, 102_400, 48, 24), // (A) "12.x"
        ];
        for ((maj, min), sb, ss, w, b) in rows {
            let c = cuda_capabilities(maj, min)
                .unwrap_or_else(|| panic!("{maj}.{min} must be in the table"));
            assert_eq!(
                (
                    c.max_shared_mem_per_block,
                    c.max_shared_mem_per_sm,
                    c.max_warps_per_sm,
                    c.max_blocks_per_sm
                ),
                (sb, ss, w, b),
                "{maj}.{min}"
            );
            // The four shared constants hold in every row of both sources.
            assert_eq!(
                (
                    c.max_threads_per_block,
                    c.regs_per_sm,
                    c.max_regs_per_thread,
                    c.warp_size
                ),
                (1024, 65_536, 255, 32),
                "{maj}.{min}"
            );
        }
    }

    /// Every arithmetic-throughput figure, pinned to the source column it was
    /// transcribed from: (B), page sha256 `06499a0c…`, the "Throughput of Native
    /// Arithmetic Instructions" table. See [`cuda_arith_throughput`].
    #[test]
    fn arith_throughput_matches_its_source_columns() {
        // (cap, fp16, fp32, source column)
        let rows = [
            ((6, 1), Some(2), Some(128), "6.1"),
            ((7, 0), Some(128), Some(64), "7.x"),
            ((7, 2), Some(128), Some(64), "7.x"),
            ((7, 5), Some(128), Some(64), "7.x"),
            ((8, 0), Some(256), Some(64), "8.0"),
            ((8, 6), Some(256), Some(128), "8.6"),
            ((8, 9), Some(128), Some(128), "8.9"),
            ((9, 0), Some(256), Some(128), "9.0"),
            ((10, 0), Some(256), Some(128), "10.0"),
            ((12, 0), Some(256), Some(128), "12.0"),
            // No column in (B): unsourced, not borrowed from a neighbour.
            ((8, 7), None, None, "-"),
            ((10, 3), None, None, "-"),
            ((11, 0), None, None, "-"),
            ((12, 1), None, None, "-"),
        ];
        for ((maj, min), f16, f32, col) in rows {
            let c = cuda_capabilities(maj, min)
                .unwrap_or_else(|| panic!("{maj}.{min} must have a resource row"));
            assert_eq!(
                (c.fp16_results_per_clk_per_sm, c.fp32_results_per_clk_per_sm),
                (f16, f32),
                "{maj}.{min} (source column {col})"
            );
        }
        // A queried device knows no rate until a caller supplies a sourced one.
        let q = TargetCapabilities::from_queried(1024, 1, 1, 1, 1, 32, 1, 1, 16, None);
        assert_eq!(
            (q.fp16_results_per_clk_per_sm, q.fp32_results_per_clk_per_sm),
            (None, None)
        );
        let q = q.with_arith_throughput(Some(2), Some(128));
        assert_eq!(
            (q.fp16_results_per_clk_per_sm, q.fp32_results_per_clk_per_sm),
            (Some(2), Some(128))
        );
    }

    /// The tokens these rows are reached by: `sm61` has two digits, `sm100` to
    /// `sm121` have three. Each must resolve to its own row, not a parse
    /// neighbour (`sm120` is not `sm12` plus a trailing zero).
    #[test]
    fn new_tokens_resolve_to_their_own_rows() {
        for (tok, maj, min) in [
            ("cuda:sm61", 6, 1),
            ("cuda:sm100", 10, 0),
            ("cuda:sm103", 10, 3),
            ("cuda:sm110", 11, 0),
            ("cuda:sm120", 12, 0),
            ("cuda:sm121", 12, 1),
        ] {
            let t = TargetId::parse(tok).expect("grammar-valid token");
            assert!(capabilities_for(t).is_some(), "{tok} must resolve");
            assert_eq!(capabilities_for(t), cuda_capabilities(maj, min), "{tok}");
        }
        let absent = TargetId::parse("cuda:sm107").unwrap();
        assert!(
            capabilities_for(absent).is_none(),
            "sm107 is deliberately absent"
        );
    }

    /// ⚠️ The table is NOT monotonic in the architecture number, and sm_89 is the
    /// counterexample sitting in the middle of the range.
    ///
    /// # Why this is a test and not a comment
    ///
    /// It was a comment until now — accurate, cross-validated against baracuda's
    /// live devices, and **unenforced**. A later reader tidying these rows into
    /// ascending order would break a real hardware fact and nothing would fire.
    /// **A documented invariant with no detector is the shape this workspace has
    /// spent the day removing.**
    ///
    /// The consequence is a wrong answer on conformant hardware, not missing
    /// data: baracuda measured one kernel/dtype/head_dim unsupportable on sm_89
    /// (needs 131_840) that fits on both sm_80 and sm_90.
    #[test]
    fn shared_memory_is_not_monotonic_in_the_architecture_number() {
        let cap = |maj, min| {
            cuda_capabilities(maj, min)
                .unwrap_or_else(|| panic!("sm_{maj}{min} must be in the table"))
                .max_shared_mem_per_block
        };

        let (sm80, sm86, sm87, sm89, sm90) =
            (cap(8, 0), cap(8, 6), cap(8, 7), cap(8, 9), cap(9, 0));

        assert!(
            sm89 < sm80,
            "sm_89 ({sm89}) must be BELOW sm_80 ({sm80}). This is measured \
             hardware, not an ordering mistake — baracuda confirmed both on \
             live devices. If this fires because the rows were sorted, the \
             sort is the defect"
        );
        assert!(
            sm89 < sm87,
            "sm_89 ({sm89}) is also below sm_87 ({sm87}), so the dip is not a \
             single stale row"
        );
        assert!(
            sm90 > sm80 && sm86 == sm89,
            "the surrounding shape must hold too: sm_90 ({sm90}) above sm_80 \
             ({sm80}), and sm_86 ({sm86}) sharing sm_89's cap ({sm89})"
        );

        // The control: the table must actually DISCRIMINATE, or every assertion
        // above is satisfied by a table of equal rows.
        assert_ne!(
            sm80, sm89,
            "control: if every row were equal the comparisons above would be \
             vacuous rather than wrong"
        );
    }

    #[test]
    fn a_cuda_target_token_resolves_and_other_namespaces_do_not() {
        let sm89 = capabilities_for(ArchSku::Sm89.into()).expect("sm89 token resolves");
        assert_eq!(sm89, cuda_capabilities(8, 9).unwrap());
        assert_eq!(
            capabilities_for(ArchSku::Sm90.into()),
            cuda_capabilities(9, 0),
            "three-digit sm90 must parse as 9.0, not 90.x"
        );
        // `sm90a`: the trailing feature letter is not a different envelope.
        assert_eq!(
            capabilities_for(ArchSku::Sm90a.into()),
            cuda_capabilities(9, 0)
        );
    }

    /// A `vulkan:` token gets `None`, not a CUDA row.
    ///
    /// Its limits come from `VkPhysicalDeviceLimits`. Answering from a CUDA
    /// table would be the wrong-row error one vendor over, and it is the exact
    /// mistake a `strip_prefix("sm")` that ignored the namespace would make.
    #[test]
    fn a_non_cuda_namespace_is_refused() {
        let vk = TargetId::parse("vulkan:sg32.arith-f16").expect("a valid vulkan token");
        assert!(
            capabilities_for(vk).is_none(),
            "a vulkan target was answered from the CUDA table"
        );
    }

    #[test]
    fn vector_width_is_capped_by_the_targets_widest_access() {
        let c = cuda_capabilities(8, 9).unwrap();
        assert_eq!(c.max_vector_bytes, 16);
        assert_eq!(c.widest_vec_width(2), VecWidth::V8, "f16: 8 x 2 = 16");
        assert_eq!(c.widest_vec_width(4), VecWidth::V4, "f32: 4 x 4 = 16");
        assert_eq!(c.widest_vec_width(8), VecWidth::V2, "f64: 2 x 8 = 16");
        assert_eq!(
            c.widest_vec_width(16),
            VecWidth::Scalar,
            "even V2 overflows"
        );
        assert_eq!(c.widest_vec_width(0), VecWidth::Scalar, "no divide by zero");
    }

    /// The ceiling is bounded by BOTH limits, and by the tighter of the two.
    ///
    /// A version that returned only `max_warps_per_sm / warps` passes at 256
    /// threads and is wrong at 32, where the blocks/SM cap binds instead.
    #[test]
    fn the_block_ceiling_honours_whichever_limit_binds() {
        let c = cuda_capabilities(8, 9).unwrap(); // 48 warps/SM, 24 blocks/SM
        assert_eq!(c.block_ceiling(256), 6, "8 warps each -> 48/8");
        assert_eq!(
            c.block_ceiling(32),
            24,
            "1 warp each would allow 48 blocks, but blocks/SM caps at 24"
        );
        assert_eq!(c.block_ceiling(1024), 1, "32 warps each -> 48/32 = 1");
        assert_eq!(c.block_ceiling(0), 0, "no divide by zero");
    }
}
