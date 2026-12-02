// SPDX-License-Identifier: MIT OR Apache-2.0
//! Finishing a lifted op: provenance, the resource map and the marker rejection (split out of `lib.rs`, ROADMAP U39 slice C2).

use super::*;

/// Stamp how the buffers were found onto a finished lift.
pub(crate) fn finished(mut lifted: Lifted, map: Option<&ResourceMap>) -> Lifted {
    lifted.provenance = if map.is_some() {
        LiftProvenance::Declared
    } else {
        LiftProvenance::Inferred
    };
    lifted.resources = map.cloned();
    lifted
}

/// Refuse the first construct we cannot express in the IR — it belongs in the
/// source language (residue).
pub(crate) fn reject_markers(src: &str, markers: &[&str]) -> Result<(), LiftError> {
    for m in markers {
        if src.contains(m) {
            return Err(LiftError::Inexpressible((*m).to_string()));
        }
    }
    Ok(())
}
