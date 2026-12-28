// SPDX-License-Identifier: MIT OR Apache-2.0
//! **Matrix-multiply-accumulate atoms as data** (ROADMAP U7 S2; `docs/options-u7-mma-atoms.md`, layer 2).
//!
//! An [`MmaAtom`] describes one collective `D = A.B + C` that a group of lanes computes together: the logical
//! `M x N x K`, the operand and accumulator types, the lane count, and for each of A, B and C/D the **thread-value
//! layout**: where in the logical matrix each (lane, value) fragment element lives. The atom is data, not an enum
//! of named hardware ops, so a vendor is a constructor and never touches [`crate::kernel::Stmt`].
//!
//! # Conventions
//!
//! - The logical matrices are column-major: `A` is `M x K` (element `(r, c)` has id `r + M*c`), `B` is `K x N`
//!   (`k + K*n`), `C` and `D` are `M x N` (`m + M*n`).
//! - A thread-value layout maps the linear index `lane + lanes * value` (colexicographic over its shape, lane
//!   fastest, exactly [`Layout::call`]) to that id. A well-formed atom's layout is a **bijection** from
//!   `lanes * values` fragment elements onto `0..rows*cols`: every logical element lives in exactly one slot of
//!   exactly one lane. [`MmaAtom::new`] checks it, so a wrong lane layout (the likeliest defect in an atom
//!   definition) is refused at construction and nothing downstream can run it.
//! - The layouts are stored as flat `(shape, stride)` mode lists so the atom serializes with the kernel; the
//!   nesting of a [`Layout`] does not change what [`Layout::call`] returns.
//!
//! # Flags: 2:4 sparsity and block scaling (S3)
//!
//! An atom may carry **extra operands**, numbered after C (`which` = 3, 4, ...), each with its own thread-value
//! layout and a `Private` fragment in the statement (`Stmt::Mma::extra`):
//!
//! - [`MmaAtom::with_sparse_24`]: `A` is stored **compressed** as `M x K/2` (two kept values per group of four `k`),
//!   and a **metadata** operand, an `M x K/4` matrix, names them: the low four bits of each entry are
//!   `i0 | i1 << 2`, the positions (`0..4`, `i0 < i1`) of the two kept values inside the group. **Only an NVIDIA
//!   emitter lowers a sparse atom**: the interpreter and every other emitter refuse it by name.
//! - [`MmaAtom::with_block_scale`]: two **scale** operands, `SFA` (`M x K/block`) and `SFB` (`K/block x N`), multiply
//!   every `A` and `B` element of their `k` block before the product. Float accumulators only.
//!
//! # Blocks and replicated operands (the AMD atoms, `mma_amd`)
//!
//! - [`MmaAtom::blocks`]: the atom is `blocks` independent `M x N x K` multiplies over the same lanes. The logical `A`
//!   is `M x K*blocks`, `B` is `K x N*blocks` and `C`/`D` is `M x N*blocks`; block `b` takes `k` columns
//!   `b*K..(b+1)*K` and `n` columns `b*N..(b+1)*N`. `blocks == 1` for every other atom.
//! - [`MmaAtom::input_copies`]: an `A` or `B` element may be held by several lanes, the same number for every
//!   element. Those lanes must hand over the same value.
//!
//! An extra operand's layout need only **cover** its matrix (a scale is broadcast to several lanes on hardware): lanes
//! that hold the same element must hand over the same value. The PTX block-scaled constructors are in
//! `mma_blockscaled.rs`.
//!
//! - [`MmaAtom::with_tf32_inputs`]: the `F32` operands are rounded to tf32 before the products (the compute rule of the
//!   tf32 atoms; there is no tf32 `ElementKind`, PM ruling Q5).
//!
//! - [`MmaAtom::with_bit_op`]: the `B1` operands are combined bitwise (`and` or `xor`) and the products are counted
//!   (`popc`) into one `I32` per `C` element: the compute rule of the 1-bit `mma.sync` atoms (PTX `.and.popc`,
//!   `.xor.popc`; there is no statement for it, only the atom's flag).
//! - [`MmaAtom::with_groups`]: the atom is one of `groups` independent MMAs that one subgroup runs side by side (the
//!   Volta f16 `m8n8k4`: four 8-lane MMAs per warp). A `(group, local lane) -> subgroup lane` map says which lanes form
//!   which group; every layout stays an `lanes`-lane layout. `groups == 1` (every other atom) is the identity.
//!
//! Shipped: the PTX `mma.sync.aligned` atoms `m16n8k16` (f16 and bf16 into f32), `m16n8k32` (s8 into s32) and `m16n8k8`
//! (tf32 into f32, [`MmaAtom::nvidia_m16n8k8_tf32_f32`]), and the 2:4 sparse `mma.sp::ordered_metadata` atoms `m16n8k16`
//! (f16 and bf16 into f32, [`MmaAtom::nvidia_m16n8k16_sparse_f16_f32`] and
//! [`MmaAtom::nvidia_m16n8k16_sparse_bf16_f32`]).

use serde::{Deserialize, Serialize};
use unpopped_vocab::ElementKind;
use unpopped_vocab::layout_algebra::Layout;

use crate::exec::Scope;

/// Why an [`MmaAtom`] was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MmaAtomError {
    /// A dimension or the lane count is zero.
    ZeroDimension,
    /// A scope other than `Subgroup`: the register-fragment atoms are warp-level.
    BadScope,
    /// A layout is not valid, or its size is not the logical matrix size.
    BadLayout(&'static str),
    /// A layout maps two fragment elements to one logical id, or past the matrix.
    NotABijection(&'static str),
    /// An extra operand's layout leaves a logical element held by no lane, or points past the matrix.
    NotACover(&'static str),
    /// A flag the atom's shape or types cannot carry (`K` not a multiple of the group, an integer accumulator, ...).
    BadFlag(&'static str),
    /// The atom already carries this flag.
    FlagTwice,
    /// An AMD instruction (named with its wave size) that has no atom: see [`crate::mma_amd`].
    NoAtom(String),
    /// An AMD integer instruction built without saying whether its operands are signed
    /// ([`MmaAtom::amd_int`]), or the reverse.
    Signedness(String),
}

/// The bitwise operation of a 1-bit atom (`mma.sync ... .and.popc` / `.xor.popc`): `D[r, c] = C[r, c] +
/// popc(A[r, :] op B[:, c])` over the `K` bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum BitOp {
    /// `a & b`.
    And,
    /// `a ^ b`.
    Xor,
}

/// Whether an operand of `m8n8k4` is read row-major or column-major (the PTX `.row`/`.col`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Major {
    /// `.row`.
    Row,
    /// `.col`.
    Col,
}

/// What an extra operand of an atom is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ExtraRole {
    /// The 2:4 sparsity metadata: `M x K/4` nibbles `i0 | i1 << 2`.
    Metadata,
    /// The scale of `A`: `M x K/block`.
    ScaleA,
    /// The scale of `B`: `K/block x N`.
    ScaleB,
}

/// One extra operand: its role, element type, logical shape and layout (see the [module docs](self)).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Extra {
    role: ExtraRole,
    #[serde(with = "crate::text::ek")]
    dtype: ElementKind,
    rows: u32,
    cols: u32,
    values: u32,
}

/// One flat `(shape, stride)` mode list: a [`Layout`] in a serializable form.
type Modes = Vec<(i64, i64)>;

/// What an atom is, apart from its fragment layouts: the arguments of [`MmaAtom::new`] as one record.
#[derive(Clone, Copy, Debug)]
pub struct AtomSpec<'a> {
    /// The atom's name, for diagnostics.
    pub name: &'a str,
    /// The logical `(M, N, K)`.
    pub mnk: (u32, u32, u32),
    /// The element types of A, B and of the accumulator (C and D).
    pub dtypes: (ElementKind, ElementKind, ElementKind),
    /// The group that takes part (the register-fragment atoms are `Subgroup`).
    pub scope: Scope,
    /// The number of lanes in the group.
    pub lanes: u32,
}

/// A matrix-multiply-accumulate atom: see the [module docs](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MmaAtom {
    name: String,
    m: u32,
    n: u32,
    k: u32,
    #[serde(with = "crate::text::ek")]
    a: ElementKind,
    #[serde(with = "crate::text::ek")]
    b: ElementKind,
    #[serde(with = "crate::text::ek")]
    acc: ElementKind,
    scope: Scope,
    lanes: u32,
    /// The layouts of A, B, C/D, then the extra operands.
    layouts: Vec<Modes>,
    #[serde(default)]
    extras: Vec<Extra>,
    /// The `k` block of the scale operands (0 when the atom is not block-scaled).
    #[serde(default)]
    block: u32,
    /// `A` and `B` are rounded to tf32 (10 explicit mantissa bits, ties away from zero, as `cvt.rna.tf32.f32`) before
    /// the products: the `m16n8k8` tf32 atom's compute rule (U57; PM ruling Q5, no `ElementKind`).
    #[serde(default)]
    tf32_inputs: bool,
    /// The 1-bit atoms' compute rule: count the set bits of `A op B` (`None` for every other atom).
    #[serde(default)]
    bit_op: Option<BitOp>,
    /// How many independent MMAs the subgroup runs side by side (1 for every atom but the Volta `m8n8k4`).
    #[serde(default = "one")]
    groups: u32,
    /// `(local lane + lanes * group) -> subgroup lane`; empty when `groups == 1` (the identity).
    #[serde(default)]
    group_map: Modes,
    /// How many independent `M x N x K` multiplies the atom is (1 for every atom but the AMD blocked ones).
    #[serde(default = "one")]
    blocks: u32,
}

const fn one() -> u32 {
    1
}

impl MmaAtom {
    /// Build an atom after checking its layouts. `layouts` are the thread-value layouts of A, B and C/D, each
    /// over `lanes` lanes (the fastest modes) and a number of values per lane.
    ///
    /// # Errors
    /// [`MmaAtomError`] for a zero dimension, a scope other than `Subgroup`, an invalid layout, or a layout that
    /// is not a bijection onto its logical matrix.
    pub fn new(spec: AtomSpec<'_>, layouts: [&Layout; 3]) -> Result<Self, MmaAtomError> {
        let AtomSpec {
            name,
            mnk: (m, n, k),
            dtypes: (a, b, acc),
            scope,
            lanes,
        } = spec;
        if m == 0 || n == 0 || k == 0 || lanes == 0 {
            return Err(MmaAtomError::ZeroDimension);
        }
        if scope != Scope::Subgroup {
            return Err(MmaAtomError::BadScope);
        }
        let atom = Self {
            name: name.to_owned(),
            m,
            n,
            k,
            a,
            b,
            acc,
            scope,
            lanes,
            layouts: layouts.map(Layout::flat_modes).to_vec(),
            extras: Vec::new(),
            block: 0,
            tf32_inputs: false,
            bit_op: None,
            groups: 1,
            group_map: Vec::new(),
            blocks: 1,
        };
        for (i, what) in ["A", "B", "C"].into_iter().enumerate() {
            atom.check_bijection(i, what)?;
        }
        Ok(atom)
    }

    /// An atom of `blocks` multiplies whose `A` and `B` elements may be held by several lanes: `A` and `B` must hold
    /// every element the same number of times, `C`/`D` exactly once.
    ///
    /// # Errors
    /// [`MmaAtomError`] as [`new`](Self::new).
    pub(crate) fn blocked(
        spec: AtomSpec<'_>,
        blocks: u32,
        layouts: [&Layout; 3],
    ) -> Result<Self, MmaAtomError> {
        let AtomSpec {
            name,
            mnk: (m, n, k),
            dtypes: (a, b, acc),
            scope,
            lanes,
        } = spec;
        if m == 0 || n == 0 || k == 0 || lanes == 0 || blocks == 0 {
            return Err(MmaAtomError::ZeroDimension);
        }
        let atom = Self {
            name: name.to_owned(),
            m,
            n,
            k,
            a,
            b,
            acc,
            scope,
            lanes,
            layouts: layouts.map(Layout::flat_modes).to_vec(),
            extras: Vec::new(),
            block: 0,
            tf32_inputs: false,
            bit_op: None,
            groups: 1,
            group_map: Vec::new(),
            blocks,
        };
        atom.check_uniform_cover(0, "A")?;
        atom.check_uniform_cover(1, "B")?;
        atom.check_bijection(2, "C")?;
        Ok(atom)
    }

    /// The number of independent `M x N x K` multiplies the atom is (see the [module docs](self)).
    #[must_use]
    pub const fn blocks(&self) -> u32 {
        self.blocks
    }

    /// How many lanes hold each element of operand `which` (0 = A, 1 = B); 1 for every other operand and for every
    /// atom that does not replicate its inputs.
    #[must_use]
    pub fn input_copies(&self, which: usize) -> u32 {
        let (r, c) = self.dims(which);
        if which >= 2 || r * c == 0 {
            return 1;
        }
        self.values(which) * self.lanes / (r * c)
    }

    /// The atom's name, for diagnostics.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The logical `(M, N, K)`.
    #[must_use]
    pub const fn mnk(&self) -> (u32, u32, u32) {
        (self.m, self.n, self.k)
    }

    /// The element types of A, B and of the accumulator (C and D).
    #[must_use]
    pub const fn dtypes(&self) -> (ElementKind, ElementKind, ElementKind) {
        (self.a, self.b, self.acc)
    }

    /// The group that takes part.
    #[must_use]
    pub const fn scope(&self) -> Scope {
        self.scope
    }

    /// The number of lanes in the group.
    #[must_use]
    pub const fn lanes(&self) -> u32 {
        self.lanes
    }

    /// The rows and columns of operand `which` (0 = A, 1 = B, 2 = C/D, then the extras) as its column-major
    /// logical matrix; `A` is `M x K/2` when the atom is sparse.
    #[must_use]
    pub fn dims(&self, which: usize) -> (u32, u32) {
        match which {
            0 if self.is_sparse() => (self.m, self.k / 2),
            0 => (self.m, self.k * self.blocks),
            1 => (self.k, self.n * self.blocks),
            2 => (self.m, self.n * self.blocks),
            _ => self
                .extras
                .get(which - 3)
                .map_or((0, 0), |e| (e.rows, e.cols)),
        }
    }

    /// Fragment elements per lane for operand `which` (0 = A, 1 = B, 2 = C/D, then the extras).
    #[must_use]
    pub fn values(&self, which: usize) -> u32 {
        if which >= 3 {
            return self.extras.get(which - 3).map_or(0, |e| e.values);
        }
        self.layouts.get(which).map_or(0, |modes| {
            (modes.iter().map(|&(s, _)| s).product::<i64>() as u32) / self.lanes
        })
    }

    /// Whether `A` is stored 2:4 compressed with a metadata operand.
    #[must_use]
    pub fn is_sparse(&self) -> bool {
        self.extras.iter().any(|e| e.role == ExtraRole::Metadata)
    }

    /// The `k` block of the scale operands, or `None` when the atom is not block-scaled.
    #[must_use]
    pub const fn block(&self) -> Option<u32> {
        if self.block == 0 {
            None
        } else {
            Some(self.block)
        }
    }

    /// The extra operands in statement order: role and element type.
    pub fn extras(&self) -> impl Iterator<Item = (ExtraRole, ElementKind)> + '_ {
        self.extras.iter().map(|e| (e.role, e.dtype))
    }

    /// The `which` index of the extra operand with this role.
    #[must_use]
    pub fn extra_which(&self, role: ExtraRole) -> Option<usize> {
        self.extras
            .iter()
            .position(|e| e.role == role)
            .map(|i| i + 3)
    }

    /// Make `A` 2:4 sparse. **Only an NVIDIA emitter lowers the result**: the interpreter and every other emitter refuse
    /// a statement over it by name. `a` is the thread-value layout of the **compressed** `M x K/2` `A`; `meta` that of the
    /// `M x K/4` metadata operand (element type first, an integer).
    ///
    /// # Errors
    /// [`MmaAtomError`] if the atom is already sparse, `K` is not a multiple of four, the metadata type is not an
    /// integer type, or a layout is invalid.
    pub fn with_sparse_24(
        mut self,
        a: &Layout,
        meta: (ElementKind, &Layout),
    ) -> Result<Self, MmaAtomError> {
        if self.is_sparse() {
            return Err(MmaAtomError::FlagTwice);
        }
        if self.k % 4 != 0 || crate::types::int_range(meta.0).is_none() {
            return Err(MmaAtomError::BadFlag(
                "2:4 sparsity needs K % 4 == 0 and an integer metadata type",
            ));
        }
        let dense_a = std::mem::replace(&mut self.layouts[0], a.flat_modes());
        let pushed = self.push_extra(ExtraRole::Metadata, meta.0, (self.m, self.k / 4), meta.1);
        let result = pushed.and_then(|()| self.check_bijection(0, "A"));
        if result.is_err() {
            self.layouts[0] = dense_a;
        }
        result.map(|()| self)
    }

    /// Scale `A` and `B` per `k` block: `sfa` is the layout of the `M x K/block` scale of `A`, `sfb` that of the
    /// `K/block x N` scale of `B`, both of element type `dtype`.
    ///
    /// # Errors
    /// [`MmaAtomError`] if the atom is already block-scaled, `block` does not divide `K`, the accumulator is an
    /// integer type, or a layout does not cover its matrix.
    pub fn with_block_scale(
        mut self,
        block: u32,
        dtype: ElementKind,
        (sfa, sfb): (&Layout, &Layout),
    ) -> Result<Self, MmaAtomError> {
        if self.block != 0 {
            return Err(MmaAtomError::FlagTwice);
        }
        if block == 0 || self.k % block != 0 || crate::types::int_range(self.acc).is_some() {
            return Err(MmaAtomError::BadFlag(
                "block scaling needs a block that divides K and a float accumulator",
            ));
        }
        self.push_extra(ExtraRole::ScaleA, dtype, (self.m, self.k / block), sfa)?;
        self.push_extra(ExtraRole::ScaleB, dtype, (self.k / block, self.n), sfb)?;
        self.block = block;
        Ok(self)
    }

    /// Round `A` and `B` to tf32 before the products (the tf32 atoms: the operands are `F32` registers whose low 13
    /// mantissa bits the hardware ignores, so the compute rule rounds them with `cvt.rna.tf32.f32` semantics).
    ///
    /// # Errors
    /// [`MmaAtomError`] if the atom already has the flag or its operands are not `F32`.
    pub fn with_tf32_inputs(mut self) -> Result<Self, MmaAtomError> {
        if self.tf32_inputs {
            return Err(MmaAtomError::FlagTwice);
        }
        if self.a != ElementKind::F32 || self.b != ElementKind::F32 {
            return Err(MmaAtomError::BadFlag(
                "tf32 input rounding needs F32 operand fragments",
            ));
        }
        self.tf32_inputs = true;
        Ok(self)
    }

    /// Make this atom one of `groups` independent MMAs of one subgroup. `map` sends `local lane + lanes * group` (the
    /// fastest mode first) to the subgroup lane; it must be a bijection onto `0..lanes * groups`.
    ///
    /// # Errors
    /// [`MmaAtomError`] if the atom already has groups, `groups < 2`, or `map` is not such a bijection.
    pub fn with_groups(mut self, groups: u32, map: &Layout) -> Result<Self, MmaAtomError> {
        if self.groups != 1 {
            return Err(MmaAtomError::FlagTwice);
        }
        if groups < 2 {
            return Err(MmaAtomError::BadFlag("groups needs at least two groups"));
        }
        let total = u64::from(self.lanes) * u64::from(groups);
        if u64::try_from(map.size()).ok() != Some(total) {
            return Err(MmaAtomError::BadLayout(
                "a lane map whose size is not lanes * groups",
            ));
        }
        let mut seen = vec![false; total as usize];
        for idx in 0..total {
            let lane = map
                .call(idx as i64)
                .ok()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v < seen.len())
                .ok_or(MmaAtomError::NotABijection("the group lane map"))?;
            if std::mem::replace(&mut seen[lane], true) {
                return Err(MmaAtomError::NotABijection("the group lane map"));
            }
        }
        self.groups = groups;
        self.group_map = map.flat_modes();
        Ok(self)
    }

    /// The number of independent MMAs one subgroup runs side by side (1 unless [`with_groups`](Self::with_groups)).
    #[must_use]
    pub const fn groups(&self) -> u32 {
        self.groups
    }

    /// The lanes the subgroup needs for this atom: `lanes * groups`.
    #[must_use]
    pub const fn subgroup_lanes(&self) -> u32 {
        self.lanes * self.groups
    }

    /// The subgroup lane that is lane `local` of group `group`, or `None` when either is out of range.
    #[must_use]
    pub fn group_lane(&self, group: u32, local: u32) -> Option<u32> {
        if group >= self.groups || local >= self.lanes {
            return None;
        }
        if self.groups == 1 {
            return Some(local);
        }
        let leaves: Result<Vec<Layout>, _> = self
            .group_map
            .iter()
            .map(|&(s, d)| Layout::leaf(s, d))
            .collect();
        let map = Layout::from_modes(&leaves.ok()?).ok()?;
        let idx = i64::from(local) + i64::from(self.lanes) * i64::from(group);
        u32::try_from(map.call(idx).ok()?).ok()
    }

    /// Whether `A` and `B` are rounded to tf32 before the products.
    #[must_use]
    pub const fn tf32_inputs(&self) -> bool {
        self.tf32_inputs
    }

    /// Make this a 1-bit atom: `D = C + popc(A op B)` over the `K` bits (the compute rule of `mma.sync ... .and.popc` and
    /// `.xor.popc`). The operands must be `B1` and the accumulator an integer.
    ///
    /// # Errors
    /// [`MmaAtomError`] if the atom already has the flag, an operand is not `B1`, or the accumulator is not `I32`.
    pub fn with_bit_op(mut self, op: BitOp) -> Result<Self, MmaAtomError> {
        if self.bit_op.is_some() {
            return Err(MmaAtomError::FlagTwice);
        }
        if self.a != ElementKind::B1 || self.b != ElementKind::B1 || self.acc != ElementKind::I32 {
            return Err(MmaAtomError::BadFlag(
                "a bit operation needs B1 operands and an I32 accumulator",
            ));
        }
        self.bit_op = Some(op);
        Ok(self)
    }

    /// The bitwise operation of a 1-bit atom (`None` for every other atom).
    #[must_use]
    pub const fn bit_op(&self) -> Option<BitOp> {
        self.bit_op
    }

    fn push_extra(
        &mut self,
        role: ExtraRole,
        dtype: ElementKind,
        (rows, cols): (u32, u32),
        layout: &Layout,
    ) -> Result<(), MmaAtomError> {
        let size = u64::try_from(layout.size())
            .map_err(|_| MmaAtomError::BadLayout("a layout with a negative size"))?;
        if size == 0 || size % u64::from(self.lanes) != 0 {
            return Err(MmaAtomError::BadLayout(
                "an extra operand whose layout size is not a multiple of the lane count",
            ));
        }
        self.extras.push(Extra {
            role,
            dtype,
            rows,
            cols,
            values: (size / u64::from(self.lanes)) as u32,
        });
        self.layouts.push(layout.flat_modes());
        let covered = self.check_cover(self.extras.len() + 2);
        if covered.is_err() {
            self.extras.pop();
            self.layouts.pop();
        }
        covered
    }

    fn check_cover(&self, which: usize) -> Result<(), MmaAtomError> {
        let (r, c) = self.dims(which);
        let total = (u64::from(r) * u64::from(c)) as usize;
        let layout = self.layout(which)?;
        let mut seen = vec![false; total];
        for idx in 0..layout.size() {
            let id = layout
                .call(idx)
                .ok()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v < total)
                .ok_or(MmaAtomError::NotACover("past the matrix"))?;
            seen[id] = true;
        }
        if seen.iter().all(|s| *s) {
            Ok(())
        } else {
            Err(MmaAtomError::NotACover("a matrix element no lane holds"))
        }
    }

    /// The logical column-major id of fragment element `value` of `lane` in operand `which` (0 = A, 1 = B,
    /// 2 = C/D, then the extras), or `None` when `which`, `lane` or `value` is out of range.
    #[must_use]
    pub fn id(&self, which: usize, lane: u32, value: u32) -> Option<u32> {
        if which >= 3 + self.extras.len() || lane >= self.lanes || value >= self.values(which) {
            return None;
        }
        let layout = self.layout(which).ok()?;
        let idx = i64::from(lane) + i64::from(self.lanes) * i64::from(value);
        u32::try_from(layout.call(idx).ok()?).ok()
    }

    fn layout(&self, which: usize) -> Result<Layout, MmaAtomError> {
        let leaves: Result<Vec<Layout>, _> = self.layouts[which]
            .iter()
            .map(|&(s, d)| Layout::leaf(s, d))
            .collect();
        leaves
            .ok()
            .and_then(|l| Layout::from_modes(&l).ok())
            .ok_or(MmaAtomError::BadLayout("a layout that does not rebuild"))
    }

    /// Every element of operand `which` is held by the same number (at least one) of fragment slots.
    fn check_uniform_cover(&self, which: usize, what: &'static str) -> Result<(), MmaAtomError> {
        let (r, c) = self.dims(which);
        let total = u64::from(r) * u64::from(c);
        let layout = self.layout(which)?;
        let size = u64::try_from(layout.size()).unwrap_or(0);
        if size == 0 || size % total != 0 || size % u64::from(self.lanes) != 0 {
            return Err(MmaAtomError::BadLayout(
                "a layout size that does not hold every element the same number of times",
            ));
        }
        let mut seen = vec![0u64; total as usize];
        for idx in 0..layout.size() {
            let id = layout
                .call(idx)
                .ok()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v < seen.len())
                .ok_or(MmaAtomError::NotABijection(what))?;
            seen[id] += 1;
        }
        if seen.iter().all(|n| *n == size / total) {
            Ok(())
        } else {
            Err(MmaAtomError::NotACover(what))
        }
    }

    fn check_bijection(&self, which: usize, what: &'static str) -> Result<(), MmaAtomError> {
        let (r, c) = self.dims(which);
        let total = u64::from(r) * u64::from(c);
        if total % u64::from(self.lanes) != 0 {
            return Err(MmaAtomError::BadLayout(
                "a matrix whose size is not a multiple of the lane count",
            ));
        }
        let layout = self.layout(which)?;
        if u64::try_from(layout.size()).ok() != Some(total) {
            return Err(MmaAtomError::BadLayout(
                "a layout whose size is not the matrix size",
            ));
        }
        let mut seen = vec![false; total as usize];
        for idx in 0..total {
            let id = layout
                .call(idx as i64)
                .ok()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| *v < seen.len())
                .ok_or(MmaAtomError::NotABijection(what))?;
            if std::mem::replace(&mut seen[id], true) {
                return Err(MmaAtomError::NotABijection(what));
            }
        }
        Ok(())
    }
}

pub(crate) fn flat(modes: &[(i64, i64)]) -> Layout {
    let leaves: Vec<Layout> = modes
        .iter()
        .map(|&(s, d)| Layout::leaf(s, d).expect("a constant mode is valid"))
        .collect();
    Layout::from_modes(&leaves).expect("a constant layout is valid")
}

/// The C/D layout of every `m16n8` atom: `(lane = tig + 4*gid, value = b0 + 2*b1)` holds row `gid + 8*b1`,
/// column `2*tig + b0` of a `16 x 8` column-major matrix (`tig` = lane % 4, `gid` = lane / 4).
pub(crate) fn c_m16n8() -> Layout {
    flat(&[(4, 32), (8, 1), (2, 16), (2, 8)])
}

impl MmaAtom {
    /// PTX `mma.sync.aligned.m16n8k16` with f16 inputs and an f32 accumulator.
    #[must_use]
    pub fn nvidia_m16n8k16_f16_f32() -> Self {
        Self::m16n8k16(ElementKind::F16, "nvidia.mma.sync.m16n8k16.f16.f32")
    }

    /// PTX `mma.sync.aligned.m16n8k16` with bf16 inputs and an f32 accumulator.
    #[must_use]
    pub fn nvidia_m16n8k16_bf16_f32() -> Self {
        Self::m16n8k16(ElementKind::Bf16, "nvidia.mma.sync.m16n8k16.bf16.f32")
    }

    /// PTX `mma.sp::ordered_metadata.sync.aligned.m16n8k16` with f16 inputs and an f32 accumulator: the dense
    /// [`nvidia_m16n8k16_f16_f32`](Self::nvidia_m16n8k16_f16_f32) made 2:4 sparse (see
    /// [`nvidia_m16n8k16_sparse_bf16_f32`](Self::nvidia_m16n8k16_sparse_bf16_f32) for the fragments).
    ///
    /// # Errors
    /// [`MmaAtomError::BadFlag`] if `meta` is not an integer type.
    pub fn nvidia_m16n8k16_sparse_f16_f32(meta: ElementKind) -> Result<Self, MmaAtomError> {
        Self::m16n8k16(ElementKind::F16, "nvidia.mma.sp.m16n8k16.f16.f32").sparse_m16n8k16(meta)
    }

    /// PTX `mma.sp::ordered_metadata.sync.aligned.m16n8k16` with bf16 inputs and an f32 accumulator. `meta` is the
    /// metadata element type (`U32` or `I32`, the low four bits of each entry count). With `tig = lane % 4` and
    /// `gid = lane / 4` (PTX ISA 9.5 9.7.16.6.2.1, Figures 121 and 122):
    ///
    /// - compressed `A`: value `v` of a lane is row `gid + 8 * (v / 2)`, compressed column `2 * tig + v % 2`;
    /// - metadata: value `j` of a lane is row `gid + 8 * (j / 4)`, `k` group `j % 4`; the four lanes of a `gid` hold the
    ///   same eight values;
    /// - `B` and `C`/`D` as the dense atom.
    ///
    /// # Errors
    /// [`MmaAtomError::BadFlag`] if `meta` is not an integer type.
    pub fn nvidia_m16n8k16_sparse_bf16_f32(meta: ElementKind) -> Result<Self, MmaAtomError> {
        Self::m16n8k16(ElementKind::Bf16, "nvidia.mma.sp.m16n8k16.bf16.f32").sparse_m16n8k16(meta)
    }

    fn sparse_m16n8k16(self, meta: ElementKind) -> Result<Self, MmaAtomError> {
        let a = flat(&[(4, 32), (8, 1), (2, 16), (2, 8)]);
        let m = flat(&[(4, 0), (8, 1), (4, 16), (2, 8)]);
        self.with_sparse_24(&a, (meta, &m))
    }

    fn m16n8k16(input: ElementKind, name: &str) -> Self {
        let a = flat(&[(4, 32), (8, 1), (2, 16), (2, 8), (2, 128)]);
        let b = flat(&[(4, 2), (8, 16), (2, 1), (2, 8)]);
        Self::new(
            AtomSpec {
                name,
                mnk: (16, 8, 16),
                dtypes: (input, input, ElementKind::F32),
                scope: Scope::Subgroup,
                lanes: 32,
            },
            [&a, &b, &c_m16n8()],
        )
        .expect("the PTX m16n8k16 fragment layouts are bijections")
    }

    /// PTX `mma.sync.aligned.m16n8k8` with tf32 inputs and an f32 accumulator (U57). The operands are `F32` fragments
    /// (`.b32` registers holding tf32 values) and the atom carries the tf32 rounding flag. Fragments (PTX ISA 9.5
    /// 9.7.16.5.7, Figures 75, 78, 80, with `gid = lane / 4`, `tig = lane % 4`): `A` value `i` is row `gid + 8 * (i % 2)`,
    /// column `tig + 4 * (i / 2)`; `B` value `i` is row `tig + 4 * i`, column `gid`; `C`/`D` as every `m16n8` atom. CUTLASS
    /// `SM80_16x8x8_F32TF32TF32F32_TN` (`mma_traits_sm80.hpp`) gives the same maps (a different source and method).
    #[must_use]
    pub fn nvidia_m16n8k8_tf32_f32() -> Self {
        let a = flat(&[(4, 16), (8, 1), (2, 8), (2, 64)]);
        let b = flat(&[(4, 1), (8, 8), (2, 4)]);
        Self::new(
            AtomSpec {
                name: "nvidia.mma.sync.m16n8k8.tf32.f32",
                mnk: (16, 8, 8),
                dtypes: (ElementKind::F32, ElementKind::F32, ElementKind::F32),
                scope: Scope::Subgroup,
                lanes: 32,
            },
            [&a, &b, &c_m16n8()],
        )
        .expect("the PTX m16n8k8 tf32 fragment layouts are bijections")
        .with_tf32_inputs()
        .expect("an F32 atom takes the tf32 flag")
    }

    /// PTX `mma.sync.aligned.m16n8k32` with s8 inputs and an s32 accumulator.
    #[must_use]
    pub fn nvidia_m16n8k32_s8_s32() -> Self {
        let a = flat(&[(4, 64), (8, 1), (4, 16), (2, 8), (2, 256)]);
        let b = flat(&[(4, 4), (8, 32), (4, 1), (2, 16)]);
        Self::new(
            AtomSpec {
                name: "nvidia.mma.sync.m16n8k32.s8.s32",
                mnk: (16, 8, 32),
                dtypes: (ElementKind::I8, ElementKind::I8, ElementKind::I32),
                scope: Scope::Subgroup,
                lanes: 32,
            },
            [&a, &b, &c_m16n8()],
        )
        .expect("the PTX m16n8k32 fragment layouts are bijections")
    }
}
