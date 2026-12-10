// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A conversion to `bool` is `!= 0`, by every route C has one.** The walker holds a `bool` as a byte, so a route that
//! converts like any other integer type keeps the low byte: 256 becomes 0 where C says 1, and 5 stays 5.

use unpopped::exec::LaunchShape;
use unpopped::oracle::TypedBuffer;
use unpopped::oracle::kernel_eval::KernelArg;
use unpopped::oracle::kernel_launch::run_launch;
use unpopped_convert::{Frontend, lift_kernel_launched};

fn parse(src: &str) -> Option<tree_sitter::Tree> {
    let mut p = tree_sitter::Parser::new();
    p.set_language(&tree_sitter_cpp::LANGUAGE.into()).ok()?;
    p.parse(src, None)
}

const C: Frontend = Frontend::new("c", "void", &[], "out", "in", parse);

/// Runs `void k(float* out, int n) { <body> }` after `<head>`, and returns `out[0]`.
fn run(head: &str, body: &str, n: i128) -> Result<f64, String> {
    let src = format!("{head}\nvoid k(float* out, int n) {{ {body} }}");
    let k = lift_kernel_launched(&C, &src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1]))
        .map_err(|e| format!("lift: {e:?}"))?;
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_f32(&[1], &[-1.0])),
        KernelArg::Int(n),
    ];
    run_launch(&k, &mut args).map_err(|e| format!("run: {e:?}"))?;
    let KernelArg::Buffer(o) = &args[0] else {
        return Err("no buffer".into());
    };
    Ok(o.to_f64_vec()[0])
}

#[test]
fn every_route_to_bool_gives_one_for_a_nonzero_value() {
    // (route, declarations before the kernel, body); `n` is 256, so a byte truncation gives 0
    let routes: &[(&str, &str, &str)] = &[
        ("declaration", "", "bool b = n; out[0] = (float)b;"),
        ("C cast", "", "out[0] = (float)(bool)n;"),
        ("static_cast", "", "out[0] = (float)static_cast<bool>(n);"),
        ("functional cast", "", "out[0] = (float)bool(n);"),
        (
            "assignment",
            "",
            "bool b = false; b = n; out[0] = (float)b;",
        ),
        (
            "compound assignment",
            "",
            "bool b = false; b += n; out[0] = (float)b;",
        ),
        (
            "const declaration",
            "",
            "const bool b = n; out[0] = (float)b;",
        ),
        (
            "alias",
            "using flag = bool;",
            "flag b = n; out[0] = (float)b;",
        ),
        (
            "helper parameter",
            "float f(bool b) { return (float)b; }",
            "out[0] = f(n);",
        ),
        (
            "helper return",
            "bool f(int x) { return x; }",
            "out[0] = (float)f(n);",
        ),
        (
            "struct field",
            "struct S { bool b; };",
            "S s; s.b = n; out[0] = (float)s.b;",
        ),
        (
            "local array",
            "",
            "bool a[2]; a[0] = n; out[0] = (float)a[0];",
        ),
        (
            "template argument",
            "template <bool B> float f() { return (float)B; }",
            "out[0] = f<256>();",
        ),
        (
            "template default",
            "template <bool B = 256> float f() { return (float)B; }",
            "out[0] = f<>();",
        ),
        (
            "struct brace initialiser",
            "struct S { bool b; };",
            "S s = {n}; out[0] = (float)s.b;",
        ),
        (
            "struct copy then assignment",
            "struct S { bool b; };",
            "S s; S t = s; t.b = n; out[0] = (float)t.b;",
        ),
        (
            "struct array field",
            "struct S { bool a[2]; };",
            "S s; s.a[1] = n; out[0] = (float)s.a[1];",
        ),
        (
            "array initialiser",
            "",
            "bool a[2] = {n, 0}; out[0] = (float)a[0];",
        ),
        (
            "array compound assignment",
            "",
            "bool a[1] = {0}; a[0] += n; out[0] = (float)a[0];",
        ),
        (
            "file-scope constant",
            "constexpr bool kFlag = 256;",
            "out[0] = (float)kFlag;",
        ),
        (
            "reference parameter",
            "void set(bool& b, int x) { b = x; }",
            "bool b = false; set(b, n); out[0] = (float)b;",
        ),
        (
            "const reference parameter",
            "float f(const bool& b) { return (float)b; }",
            "out[0] = f(n);",
        ),
        (
            "lambda return",
            "",
            "auto f = [](int x) -> bool { return x; }; out[0] = (float)f(n);",
        ),
        (
            "return in a loop",
            "bool f(int x) { for (int i = 0; i < 2; i++) { if (i == 1) return x; } return false; }",
            "out[0] = (float)f(n);",
        ),
        (
            "from a float",
            "",
            "float x = (float)n / 512.0f; bool b = false; b = x; out[0] = (float)b;",
        ),
    ];
    let wrong: Vec<String> = routes
        .iter()
        .filter_map(|(route, head, body)| match run(head, body, 256) {
            Ok(1.0) => None,
            got => Some(format!("{route}: want 1, got {got:?}")),
        })
        .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    // control: zero is still false by the routes that take `n`
    for (route, head, body) in routes.iter().filter(|(_, _, body)| body.contains("n")) {
        if !head.starts_with("template") && !head.starts_with("constexpr") {
            assert_eq!(run(head, body, 0), Ok(0.0), "{route}");
        }
    }
}

#[test]
fn a_store_to_a_bool_buffer_writes_one() {
    let src = "void k(bool* out, int n) { out[0] = n; out[1] = false; out[1] += n; }";
    let k = lift_kernel_launched(&C, src, "k", LaunchShape::new([1, 1, 1], [1, 1, 1])).unwrap();
    let mut args = vec![
        KernelArg::Buffer(TypedBuffer::from_u8(&[2], &[7, 7])),
        KernelArg::Int(256),
    ];
    run_launch(&k, &mut args).unwrap();
    let KernelArg::Buffer(o) = &args[0] else {
        panic!("no buffer")
    };
    assert_eq!(o.to_f64_vec(), [1.0, 1.0]);
}
