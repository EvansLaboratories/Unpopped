// SPDX-License-Identifier: MIT OR Apache-2.0
//! The memory layout of a C struct as the caller states it (ROADMAP U38d, `docs/options-u38-struct-buffers.md`).

/// One field of a [`StructLayout`]: `count` consecutive elements of the C scalar type `elem` at byte `offset` (an array field has
/// `count > 1`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FieldLayout {
    /// The field's name.
    pub name: String,
    /// Bytes from the start of the struct.
    pub offset: u32,
    /// The C element type (`float`, `uint8_t`, `half`, `int16_t`, ...).
    pub elem: String,
    /// The number of elements (`1` for a scalar field).
    pub count: u32,
}

impl FieldLayout {
    /// A field `name` of `count` elements of `elem` at byte `offset`.
    #[must_use]
    pub fn new(name: impl Into<String>, offset: u32, elem: impl Into<String>, count: u32) -> Self {
        Self {
            name: name.into(),
            offset,
            elem: elem.into(),
            count,
        }
    }
}

/// The memory layout of a C struct, as the CALLER's compiler reports it (`sizeof(S)` and `offsetof(S, f)`, e.g. printed by a
/// compiled harness under `nvcc`). **The walker derives no layout**: it applies this one, after checking it is self-consistent
/// ([`StructLayout::validate`]), and declines by name where the source disagrees with it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct StructLayout {
    /// `sizeof` the struct, in bytes (the stride of an array of them).
    pub size: u32,
    /// Its fields.
    pub fields: Vec<FieldLayout>,
}

impl StructLayout {
    /// A layout of `size` bytes with `fields`.
    #[must_use]
    pub fn new(size: u32, fields: Vec<FieldLayout>) -> Self {
        Self { size, fields }
    }

    /// The bytes `[start, end)` of the field `f`, which must have a whole-byte element type, a positive count and fit in `size`.
    fn field_span(&self, f: &FieldLayout) -> Result<(u64, u64), String> {
        // a vector-typed field (`half2 dm`) is `lanes` consecutive lane elements
        let (elem, lanes) = match crate::kernel_body::vector_type(&f.elem) {
            Some(shape) => shape,
            None => (
                crate::kernel_body::c_type(&f.elem)
                    .map_err(|why| format!("the field `{}` of type `{}`: {why}", f.name, f.elem))?,
                1,
            ),
        };
        let Some(width) =
            crate::kernel_body::pointer::byte_size(elem).map(|w| w * i64::from(lanes))
        else {
            return Err(format!(
                "the field `{}` of type `{}`, which has no whole-byte size",
                f.name, f.elem
            ));
        };
        if f.count == 0 {
            return Err(format!("the field `{}` with a count of 0", f.name));
        }
        let start = u64::from(f.offset);
        let end = start + u64::from(f.count) * u64::try_from(width).unwrap_or(0);
        if end > u64::from(self.size) {
            return Err(format!(
                "the field `{}` ends at byte {end}, past the struct's size {}",
                f.name, self.size
            ));
        }
        Ok((start, end))
    }

    /// Checks the layout is self-consistent: a positive size, named fields without duplicates, a known scalar element type with
    /// a positive count, every field inside `size`, and no two fields overlapping.
    ///
    /// # Errors
    /// The first inconsistency, in words naming the field.
    pub fn validate(&self) -> Result<(), String> {
        if self.size == 0 {
            return Err("a size of 0".to_string());
        }
        let mut spans: Vec<(u64, u64, &str)> = Vec::new();
        for f in &self.fields {
            if f.name.is_empty() {
                return Err("a field with no name".to_string());
            }
            if spans.iter().any(|(_, _, n)| *n == f.name) {
                return Err(format!("the field `{}` twice", f.name));
            }
            let (start, end) = self.field_span(f)?;
            spans.push((start, end, &f.name));
        }
        spans.sort_unstable();
        for pair in spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(format!(
                    "the fields `{}` and `{}` overlap",
                    pair[0].2, pair[1].2
                ));
            }
        }
        Ok(())
    }
}
