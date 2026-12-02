// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tests for the preprocessor `#include` handling (split out of `context.rs`, ROADMAP U39 slice C2).

use super::*;

fn pp(src: &str, inc: &[(&str, &str)]) -> Result<Preprocessed, String> {
    let inc: Vec<(String, String)> = inc
        .iter()
        .map(|(n, t)| ((*n).into(), (*t).into()))
        .collect();
    preprocess(src, &[], &inc)
}

fn lines(p: &Preprocessed) -> Vec<&str> {
    p.text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect()
}

#[test]
fn a_supplied_include_is_spliced_where_the_directive_is_and_by_exact_name() {
    let p = pp("a\n#include \"h.cuh\"\nb\n", &[("h.cuh", "H1\nH2\n")]).unwrap();
    assert_eq!(lines(&p), ["a", "H1", "H2", "b"]);
    // `<h.cuh>` is the same name; a different name is a different file
    assert_eq!(
        lines(&pp("#include <h.cuh>\n", &[("h.cuh", "H\n")]).unwrap()),
        ["H"]
    );
    let p = pp(
        "#include \"h.cuh\"\n",
        &[("x/h.cuh", "H\n"), ("H.cuh", "H\n"), ("h.cu", "H\n")],
    )
    .unwrap();
    assert!(lines(&p).is_empty(), "no near match resolves: {:?}", p.text);
    assert_eq!(p.missing_includes, ["h.cuh"]);
}

#[test]
fn an_unsupplied_quoted_include_is_listed_and_a_system_include_is_not() {
    let p = pp(
        "#include <cuda_fp16.h>\n#include \"mine.cuh\"\n#include \"mine.cuh\"\n",
        &[],
    )
    .unwrap();
    assert_eq!(
        p.missing_includes,
        ["mine.cuh"],
        "named once, and the system header is not"
    );
    // an include in an inactive region is not needed
    let p = pp("#if 0\n#include \"never.cuh\"\n#endif\n", &[]).unwrap();
    assert!(p.missing_includes.is_empty());
}

#[test]
fn a_guarded_or_pragma_once_header_is_spliced_once() {
    let guarded = "#ifndef G\n#define G\nBODY\n#endif\n";
    let p = pp("#include \"g.h\"\n#include \"g.h\"\n", &[("g.h", guarded)]).unwrap();
    assert_eq!(lines(&p), ["BODY"]);
    let once = "#pragma once\nBODY\n";
    let p = pp("#include \"o.h\"\n#include \"o.h\"\n", &[("o.h", once)]).unwrap();
    assert_eq!(lines(&p), ["BODY"]);
    // control: an unguarded header is spliced each time it is included
    let p = pp("#include \"u.h\"\n#include \"u.h\"\n", &[("u.h", "BODY\n")]).unwrap();
    assert_eq!(lines(&p), ["BODY", "BODY"]);
}

#[test]
fn nested_includes_and_the_headers_own_conditionals_and_defines_work() {
    let outer = "#include \"inner.h\"\n#if INNER_VALUE >= 2\nBIG\n#else\nSMALL\n#endif\n";
    let inner = "#define INNER_VALUE 3\nINNER\n";
    let p = pp(
        "#include \"outer.h\"\nMAIN\n",
        &[("outer.h", outer), ("inner.h", inner)],
    )
    .unwrap();
    assert_eq!(lines(&p), ["INNER", "BIG", "MAIN"]);
}

#[test]
fn a_cycle_with_no_guard_and_a_deep_nest_are_named_not_followed_forever() {
    let e = pp(
        "#include \"a.h\"\n",
        &[("a.h", "#include \"b.h\"\n"), ("b.h", "#include \"a.h\"\n")],
    )
    .err()
    .unwrap();
    assert!(
        e.contains("depth limit (16)") && e.contains("a.h -> b.h -> a.h"),
        "{e}"
    );
    // a guarded cycle is fine: the guard stops it
    let a = "#ifndef A\n#define A\n#include \"b.h\"\nA_BODY\n#endif\n";
    let b = "#ifndef B\n#define B\n#include \"a.h\"\nB_BODY\n#endif\n";
    let p = pp("#include \"a.h\"\n", &[("a.h", a), ("b.h", b)]).unwrap();
    assert_eq!(lines(&p), ["B_BODY", "A_BODY"]);
    // a chain of exactly the limit is accepted, one more is not
    let chain = |n: usize| -> Vec<(String, String)> {
        (0..n)
            .map(|i| {
                (
                    format!("h{i}.h"),
                    if i + 1 < n {
                        format!("#include \"h{}.h\"\n", i + 1)
                    } else {
                        "LEAF\n".into()
                    },
                )
            })
            .collect()
    };
    let run = |n: usize| {
        let inc = chain(n);
        preprocess("#include \"h0.h\"\n", &[], &inc)
    };
    assert_eq!(lines(&run(16).unwrap()), ["LEAF"]);
    assert!(run(17).is_err());
}

#[test]
fn the_same_name_with_different_text_is_an_error_and_with_the_same_text_is_not() {
    let e = pp("#include \"h.h\"\n", &[("h.h", "A\n"), ("h.h", "B\n")])
        .err()
        .unwrap();
    assert!(e.contains("supplied twice with different text"), "{e}");
    assert_eq!(
        lines(&pp("#include \"h.h\"\n", &[("h.h", "A\n"), ("h.h", "A\n")]).unwrap()),
        ["A"]
    );
}

#[test]
fn every_output_line_knows_where_it_came_from() {
    let p = pp("m1\n#include \"h.h\"\nm3", &[("h.h", "h1\nh2")]).unwrap();
    let o: Vec<(Option<&str>, usize)> = p.origins.iter().map(|(f, n)| (f.as_deref(), *n)).collect();
    // main line 1, the (blanked) directive line 2, the header's two lines, then main line 3
    assert_eq!(
        o,
        [
            (None, 1),
            (None, 2),
            (Some("h.h"), 1),
            (Some("h.h"), 2),
            (None, 3)
        ]
    );
    assert_eq!(p.text.lines().count(), p.origins.len());
    // a header that lacks a final newline does not glue to the next line
    assert_eq!(lines(&p), ["m1", "h1", "h2", "m3"]);
}

#[test]
fn a_directive_continued_with_a_backslash_is_evaluated_whole_and_the_line_count_is_kept() {
    // FlashInfer's shape: a condition over several physical lines (39 kernels declined on the `\` token)
    let src = "#define A\n#define B 3\n#if defined(A) && \\\n    (B >= 2) && \\\n    !defined(C)\nYES\n#else\nNO\n#endif\nEND\n";
    let p = pp(src, &[]).unwrap();
    assert_eq!(lines(&p), ["YES", "END"]);
    assert_eq!(
        p.text.lines().count(),
        src.lines().count(),
        "every physical line is kept"
    );
    assert_eq!(p.origins.len(), src.lines().count());
    // control: with `C` defined the same condition is false
    let p = pp(&format!("#define C\n{src}"), &[]).unwrap();
    assert_eq!(lines(&p), ["NO", "END"]);
    // a continued `#define` takes its whole body, and the lines after it are not swallowed
    let p = pp("#define N 1 + \\\n  2\nX\n", &[]).unwrap();
    assert_eq!(lines(&p), ["X"]);
    // a trailing backslash on the last line does not read past the end
    let p = pp("#define Q \\", &[]).unwrap();
    assert!(lines(&p).is_empty());
}

#[test]
fn a_source_with_no_supplied_include_is_unchanged() {
    let src = "int a;\n#include \"x.h\"\nint b;";
    let p = pp(src, &[]).unwrap();
    assert_eq!(p.text.len(), src.len(), "offsets are preserved");
    assert_eq!(p.text.lines().count(), 3);
}
