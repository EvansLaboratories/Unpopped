// SPDX-License-Identifier: MIT OR Apache-2.0
//! Idiom recognizers: the advisory tuning a kernel's source states (I1, slice 2a).
//!
//! A recognizer reads a choice the author made for one target (an unroll count, a vector width) and reports it as a
//! [`Hint`]. A hint never changes what the kernel means; an emitter may use it or ignore it. The scan is textual and
//! line-based, so it needs no grammar and works for every frontend that spells these the C way.

use unpopped::lift::{Hint, HintKind, Origin};
use unpopped_vocab::TargetId;

/// The vector element counts C-family kernels spell as a type suffix (`float4`, `int2`, `uchar4`).
const VECTOR_BASES: &[&str] = &[
    "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "float", "double", "half",
];

/// One rule [`read_hints`] applies, with a source fixture that exercises it.
///
/// [`RECOGNIZERS`] is the census API: a consumer lists the rules the reader has, and for each one reads its own `fixture`
/// to see what it recognizes. It is not a round trip: no emitter in this tree prints hints, so a fixture proves only
/// that the reader finds what the source states, never that an emitter keeps it.
#[derive(Debug, Clone, Copy)]
pub struct Recognizer {
    /// A stable name for the rule, unique within [`RECOGNIZERS`].
    pub name: &'static str,
    /// What the rule recognizes, in one line.
    pub describes: &'static str,
    /// Source text that triggers the rule and no other.
    pub fixture: &'static str,
    /// The kinds [`read_hints`] reports for `fixture`, in source order.
    pub expected: &'static [HintKind],
}

/// Every rule [`read_hints`] applies, in a fixed order. See [`Recognizer`].
pub const RECOGNIZERS: &[Recognizer] = &[
    Recognizer {
        name: "pragma-unroll-count",
        describes: "`#pragma unroll N` with a literal N above 1",
        fixture: "#pragma unroll 4\nfor (;;) {}\n",
        expected: &[HintKind::Unroll(4)],
    },
    Recognizer {
        name: "vector-type-width",
        describes: "a C-family vector type T2, T3 or T4",
        fixture: "float4 a; int2 b; uchar3 c;\n",
        expected: &[
            HintKind::VecWidth(4),
            HintKind::VecWidth(2),
            HintKind::VecWidth(3),
        ],
    },
];

/// Every tuning choice `src` states, in source order, each tagged as observed for `target`.
///
/// Recognized: `#pragma unroll N` (a literal `N` above 1 gives [`HintKind::Unroll`]; a bare `#pragma unroll` and a count of
/// 0 or 1 state no count and give nothing) and a vector type `T2`/`T3`/`T4` for a C-family base `T` (gives
/// [`HintKind::VecWidth`]). Each hint carries the byte range of the construct.
#[must_use]
pub fn read_hints(src: &str, target: &TargetId) -> Vec<Hint> {
    let mut out = Vec::new();
    let mut line_start = 0;
    for line in src.split_inclusive('\n') {
        let trimmed = line.trim_start();
        let lead = line.len() - trimmed.len();
        if let Some(rest) = trimmed.strip_prefix('#') {
            let mut words = rest.split_whitespace();
            let is_unroll = words.next() == Some("pragma") && words.next() == Some("unroll");
            let count = words.next().and_then(|w| w.parse::<u32>().ok());
            if let Some(n) = count.filter(|&n| is_unroll && n > 1) {
                let start = line_start + lead;
                let end = line_start + line.trim_end().len();
                out.push(
                    Hint::new(HintKind::Unroll(n), *target, Origin::InHouse).with_span(start, end),
                );
            }
        } else {
            vector_types(line, line_start, target, &mut out);
        }
        line_start += line.len();
    }
    out
}

/// Append a [`HintKind::VecWidth`] for each vector type spelled in `line` (which starts at byte `base` of the source).
fn vector_types(line: &str, base: usize, target: &TargetId, out: &mut Vec<Hint>) {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let word = &line[start..i];
        if let Some(width) = vector_width(word) {
            out.push(
                Hint::new(HintKind::VecWidth(width), *target, Origin::InHouse)
                    .with_span(base + start, base + i),
            );
        }
    }
}

/// The element count of a vector type name (`float4` is 4), or `None` for any other word.
fn vector_width(word: &str) -> Option<u32> {
    let (base, digit) = word.split_at(word.len().checked_sub(1)?);
    let width = match digit {
        "2" => 2,
        "3" => 3,
        "4" => 4,
        _ => return None,
    };
    VECTOR_BASES.contains(&base).then_some(width)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target() -> TargetId {
        TargetId::parse("cuda:sm80").expect("a valid cuda token")
    }

    fn kinds(src: &str) -> Vec<HintKind> {
        read_hints(src, &target())
            .into_iter()
            .map(|h| h.kind)
            .collect()
    }

    #[test]
    fn a_counted_unroll_is_a_hint_with_its_span() {
        let src = "void k() {\n  #pragma unroll 4\n  for (;;) {}\n}\n";
        let hints = read_hints(src, &target());
        assert_eq!(hints.len(), 1);
        assert_eq!(hints[0].kind, HintKind::Unroll(4));
        let (s, e) = hints[0].source_span.expect("a span");
        assert_eq!(&src[s..e], "#pragma unroll 4");
    }

    #[test]
    fn a_bare_or_unit_unroll_states_no_count() {
        assert!(kinds("#pragma unroll\n").is_empty());
        assert!(kinds("#pragma unroll 1\n").is_empty());
        assert!(kinds("#pragma unroll 0\n").is_empty());
    }

    #[test]
    fn vector_types_give_their_width_and_lookalikes_give_none() {
        assert_eq!(
            kinds("float4 a; int2 b; uchar3 c;"),
            [
                HintKind::VecWidth(4),
                HintKind::VecWidth(2),
                HintKind::VecWidth(3)
            ]
        );
        assert!(kinds("float5 a; myfloat4 b; float x4;").is_empty());
    }

    #[test]
    fn each_recognizer_fixture_yields_exactly_its_expected_hints_every_time() {
        for r in RECOGNIZERS {
            let first = read_hints(r.fixture, &target());
            let second = read_hints(r.fixture, &target());
            assert!(!first.is_empty(), "{} fixture states nothing", r.name);
            let kinds: Vec<HintKind> = first.iter().map(|h| h.kind).collect();
            assert_eq!(kinds, r.expected, "{}", r.name);
            let spans = |v: &[Hint]| v.iter().map(|h| h.source_span).collect::<Vec<_>>();
            assert_eq!(
                spans(&first),
                spans(&second),
                "{} is not deterministic",
                r.name
            );
        }
    }

    #[test]
    fn recognizer_names_are_unique_and_the_list_covers_every_kind_read_hints_emits() {
        let mut names: Vec<_> = RECOGNIZERS.iter().map(|r| r.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), RECOGNIZERS.len());
        let all = "#pragma unroll 8\nfloat4 v;\n";
        let emitted = read_hints(all, &target()).len();
        let covered: usize = RECOGNIZERS.iter().map(|r| r.expected.len().min(1)).sum();
        assert_eq!(emitted, covered);
    }

    #[test]
    fn spans_index_the_source_across_lines() {
        let src = "a;\nfloat4 v;\n";
        let h = &read_hints(src, &target())[0];
        let (s, e) = h.source_span.expect("a span");
        assert_eq!(&src[s..e], "float4");
    }
}
