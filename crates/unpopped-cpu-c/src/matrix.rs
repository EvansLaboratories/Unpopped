// SPDX-License-Identifier: MIT OR Apache-2.0
//! A `Stmt::MatrixLoad` (and `Stmt::MatrixStore`) as serial C (ROADMAP U8b, `docs/options-u8-copy-atoms.md` S2): a **block-level** construct between
//! two thread loops, like an MMA. A thread loop first stores, for each lane that supplies a row (lane `8t + r` of each
//! 32-lane warp, `t < count`), the address of its 8 contiguous `Shared` elements; the construct then walks the warps and
//! gives each lane, per tile, row `l / 4` columns `2 * (l % 4)` and `+ 1` (transposed: rows `2 * (l % 4)` and `+ 1`,
//! column `l / 4`), exactly the oracle's distribution (`oracle/kernel_matrix.rs`; the 8-bit forms are in [`spell`]).
//! Lanes that supply no row never evaluate their address. Bits are moved, so any element type of the shape's width is a
//! fragment.

use unpopped::backend::LowerError;
use unpopped::kernel::Stmt;
use unpopped_vocab::dtype_storage_bits;

use crate::base::{Emitter, ctype, refuse};

/// The C spelling of a shape: lines per tile, fragment elements per lane per tile, and the `(line, position)` of element
/// `e` of lane `l`. Written apart from the oracle's table on purpose: the agreement test compares the two.
fn spell(bits: u32, store: bool, trans: bool) -> (u32, u32, &'static str, &'static str) {
    match (bits, store) {
        (8, false) => (16, 8, "4 * (l % 4) + e % 4", "8 * (e / 4) + l / 4"),
        // `.s8.s4`: the `Shared` array already holds each element sign-extended in a `signed char`
        (4, false) => (8, 4, "l / 4", "4 * (l % 4) + e"),
        (8, true) => (8, 4, "2 * (l % 4) + e % 2", "8 * (e / 2) + l / 4"),
        _ if trans => (8, 2, "2 * (l % 4) + e", "l / 4"),
        _ => (8, 2, "l / 4", "2 * (l % 4) + e"),
    }
}

impl Emitter<'_> {
    /// Spell a `Stmt::MatrixLoad` at block level (the caller is between two thread loops).
    pub(crate) fn matrix_load(&mut self, st: &Stmt) -> Result<(), LowerError> {
        let Stmt::MatrixLoad {
            count,
            trans,
            src,
            dst,
        } = st
        else {
            unreachable!("matrix_load is called for a MatrixLoad");
        };
        let info = self.launch.expect("a launched emitter");
        let nt = info.threads();
        if nt % 32 != 0 {
            return Err(refuse("a matrix load in a block that is not whole warps"));
        }
        let elem = self.k.allocs[*dst as usize].elem;
        let n = self.fresh;
        self.fresh += 1;
        // the place decides the shape (an `I4` source is `.s8.s4`); the pointers have the place's C type
        let from = match src {
            unpopped::kernel::Place::Alloc { alloc, .. } => self.k.allocs[*alloc as usize].elem,
            _ => elem,
        };
        let line_t = ctype(from, "a matrix source")?;
        let (lines, per, row, col) = spell(dtype_storage_bits(from), false, *trans);
        let (supplied, width) = (lines * count, per * count);
        self.line("{");
        self.depth += 1;
        self.line(&format!("const {line_t} *mr{n}[{nt}];"));
        // the address (and its bounds check) is evaluated only by the lanes that supply a row, inside the thread loop
        self.line(&format!("for (int t = 0; t < {nt}; ++t) {{"));
        self.depth += 1;
        self.line(&format!("mr{n}[t] = 0;"));
        self.line(&format!("if ((t % 32) < {supplied}) {{"));
        self.depth += 1;
        let addr = self.address(src)?;
        self.line(&format!("mr{n}[t] = &({addr});"));
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        self.line(&format!(
            "for (int g = 0; g < {nt}; g += 32) for (int l = 0; l < 32; ++l) for (int tt = 0; tt < {count}; ++tt) for (int e = 0; e < {per}; ++e) \
             sh{dst}[(long long)(g + l) * {width} + {per} * tt + e] = mr{n}[g + {lines} * tt + ({row})][{col}];"
        ));
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    /// Spell a `Stmt::MatrixStore` at block level: a thread loop stores the address of each supplying lane's row, then the
    /// construct walks the warps and writes each lane's fragment element to the cell the oracle's `assemble` gives it
    /// (`oracle/kernel_matrix.rs`): row `l / 4` columns `2 * (l % 4)` and `+ 1` of each tile, transposed rows
    /// `2 * (l % 4)` and `+ 1`, column `l / 4`. Lanes that supply no row never evaluate their address.
    pub(crate) fn matrix_store(&mut self, st: &Stmt) -> Result<(), LowerError> {
        let Stmt::MatrixStore {
            count,
            trans,
            dst,
            src,
        } = st
        else {
            unreachable!("matrix_store is called for a MatrixStore");
        };
        let info = self.launch.expect("a launched emitter");
        let nt = info.threads();
        if nt % 32 != 0 {
            return Err(refuse("a matrix store in a block that is not whole warps"));
        }
        let elem = self.k.allocs[*src as usize].elem;
        let t = ctype(elem, "a matrix fragment")?;
        let n = self.fresh;
        self.fresh += 1;
        let (lines, per, row, col) = spell(dtype_storage_bits(elem), true, *trans);
        let (supplied, width) = (lines * count, per * count);
        self.line("{");
        self.depth += 1;
        self.line(&format!("{t} *mr{n}[{nt}];"));
        self.line(&format!("for (int t = 0; t < {nt}; ++t) {{"));
        self.depth += 1;
        self.line(&format!("mr{n}[t] = 0;"));
        self.line(&format!("if ((t % 32) < {supplied}) {{"));
        self.depth += 1;
        let addr = self.address(dst)?;
        self.line(&format!("mr{n}[t] = &({addr});"));
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        self.line(&format!(
            "for (int g = 0; g < {nt}; g += 32) for (int l = 0; l < 32; ++l) for (int tt = 0; tt < {count}; ++tt) for (int e = 0; e < {per}; ++e) \
             mr{n}[g + {lines} * tt + ({row})][{col}] = sh{src}[(long long)(g + l) * {width} + {per} * tt + e];"
        ));
        self.depth -= 1;
        self.line("}");
        Ok(())
    }
}
