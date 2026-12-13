// SPDX-License-Identifier: MIT OR Apache-2.0
//! **A conversion to `bool` is `!= 0`, by every route C has one.**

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

/// (route, declarations before the kernel, body); `n` is 256, so a byte truncation gives 0.
const ROUTES: &[(&str, &str, &str)] = &[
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

#[test]
fn every_route_to_bool_gives_one_for_a_nonzero_value() {
    let wrong: Vec<String> = ROUTES
        .iter()
        .filter_map(|(route, head, body)| match run(head, body, 256) {
            Ok(1.0) => None,
            got => Some(format!("{route}: want 1, got {got:?}")),
        })
        .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    // control: zero is still false by the routes that take `n`
    for (route, head, body) in ROUTES.iter().filter(|(_, _, body)| body.contains("n")) {
        if !head.starts_with("template") && !head.starts_with("constexpr") {
            assert_eq!(run(head, body, 0), Ok(0.0), "{route}");
        }
    }
}

#[test]
fn a_store_to_a_bool_buffer_writes_one() {
    let src = "void k(bool* out, int n) { out[0] = n; out[1] = false; out[1] += n; }";
    store_both(src);
    store_both("void k(bool* out, int n) { *out = n; bool* p = out + 1; *p = n; }");
    store_both("void k(bool* out, int n) { *(out + 1) = n; (out)[0] = n; }");
}

/// `out` (two bytes) after `src` runs with `n` = 256: both `bool`s are one.
fn store_both(src: &str) {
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

/// (route, declarations before the kernel, body): a store that goes through a `bool*`.
const POINTER_ROUTES: &[(&str, &str, &str)] = &[
    (
        "address of a local",
        "",
        "bool b = false; bool* p = &b; *p = n; out[0] = (float)b;",
    ),
    (
        "moved array pointer",
        "",
        "bool a[2] = {false, false}; bool* p = a + 1; *p = n; out[0] = (float)a[1];",
    ),
    (
        "indexed element address",
        "",
        "bool a[2] = {false, false}; bool* p = &a[1]; p[0] = n; out[0] = (float)a[1];",
    ),
    (
        "compound",
        "",
        "bool a[2] = {false, false}; bool* p = a; p += 1; *p += n; out[0] = (float)a[1];",
    ),
    (
        "expression indexed",
        "",
        "bool a[2] = {false, false}; (a + 1)[0] = n; out[0] = (float)a[1];",
    ),
    (
        "helper pointer parameter",
        "void set(bool* p, int x) { *p = x; }",
        "bool b = false; set(&b, n); out[0] = (float)b;",
    ),
    (
        "pointer array",
        "",
        "bool x[1] = {false}; bool* a[1] = {x}; *a[0] = n; out[0] = (float)x[0];",
    ),
    (
        "cast to bool*",
        "",
        "unsigned char c[1] = {0}; bool* p = (bool*)c; *p = n; out[0] = (float)c[0];",
    ),
    (
        "reinterpret_cast to bool*",
        "",
        "unsigned char c[1] = {0}; bool* p = reinterpret_cast<bool*>(c); *p = n; out[0] = (float)c[0];",
    ),
    (
        "reference to a pointee",
        "void set(bool& b, int x) { b = x; }",
        "bool b = false; bool* p = &b; set(*p, n); out[0] = (float)b;",
    ),
    (
        "template expression",
        "template <bool B> float f() { return (float)B; }",
        "out[0] = f<128 + 128>();",
    ),
    (
        "template constant",
        "template <bool B> float f() { return (float)B; } constexpr int K = 256;",
        "out[0] = f<K>();",
    ),
    (
        "template default expression",
        "template <bool B = 128 + 128> float f() { return (float)B; }",
        "out[0] = f<>();",
    ),
    (
        "template sizeof",
        "template <bool B> float f() { return (float)B; }",
        "out[0] = f<sizeof(int)>();",
    ),
];

#[test]
fn a_store_through_a_bool_pointer_and_a_bool_template_expression_give_one() {
    let wrong: Vec<String> = POINTER_ROUTES
        .iter()
        .filter_map(|(route, head, body)| match run(head, body, 256) {
            Ok(1.0) => None,
            got => Some(format!("{route}: want 1, got {got:?}")),
        })
        .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    // control: a byte pointer into `bool` storage stores the byte, and the index's own `bool*` read does not decide
    for body in [
        "bool a[1] = {false}; unsigned char* p = (unsigned char*)a; *p = n; out[0] = (float)p[0];",
        "unsigned char c[2] = {0, 0}; bool f = false; bool* q = &f; c[*q] = n; out[0] = (float)c[0];",
        "bool f = false; bool* q = &f; unsigned char c[2] = {0, 0}; unsigned char* p = c; p[*q] = n; out[0] = (float)p[0];",
    ] {
        assert_eq!(run("", body, 5), Ok(5.0), "{body}");
    }
}

/// (route, declarations before the kernel, body): a name whose type is deduced, or comes from a template argument, as `bool`.
const DEDUCED_ROUTES: &[(&str, &str, &str)] = &[
    (
        "auto from literal",
        "",
        "auto b = false; b = n; out[0] = (float)b;",
    ),
    (
        "auto from comparison",
        "",
        "auto b = n < 0; b = n; out[0] = (float)b;",
    ),
    (
        "auto from not",
        "",
        "auto b = !n; b = n; out[0] = (float)b;",
    ),
    (
        "auto from logical",
        "",
        "auto b = n && 0; b = n; out[0] = (float)b;",
    ),
    (
        "auto from bool local",
        "",
        "bool a = false; auto b = a; b = n; out[0] = (float)b;",
    ),
    (
        "auto from element",
        "",
        "bool a[1] = {false}; auto b = a[0]; b = n; out[0] = (float)b;",
    ),
    (
        "auto from deref",
        "",
        "bool a[1] = {false}; bool* p = a; auto b = *p; b = n; out[0] = (float)b;",
    ),
    (
        "auto from pointer index",
        "",
        "bool a[1] = {false}; bool* p = a; auto b = p[0]; b = n; out[0] = (float)b;",
    ),
    (
        "auto from field",
        "struct S { bool f; };",
        "S s; s.f = false; auto b = s.f; b = n; out[0] = (float)b;",
    ),
    (
        "auto from field element",
        "struct S { bool a[2]; };",
        "S s; auto b = s.a[1]; b = n; out[0] = (float)b;",
    ),
    (
        "auto from call",
        "bool f(int x) { return x; }",
        "auto b = f(n); b = n; out[0] = (float)b;",
    ),
    (
        "auto from cast",
        "",
        "auto b = static_cast<bool>(n); b = n; out[0] = (float)b;",
    ),
    (
        "auto from C cast",
        "",
        "auto b = (bool)0; b = n; out[0] = (float)b;",
    ),
    (
        "auto from functional cast",
        "",
        "auto b = bool(n); b = n; out[0] = (float)b;",
    ),
    (
        "auto from ternary",
        "",
        "auto b = n ? false : true; b = n; out[0] = (float)b;",
    ),
    (
        "auto from global",
        "constexpr bool K = false;",
        "auto b = K; b = n; out[0] = (float)b;",
    ),
    (
        "auto then pointer",
        "",
        "auto b = false; bool* p = &b; *p = n; out[0] = (float)b;",
    ),
    (
        "auto parameter of helper",
        "bool f(bool x) { auto y = x; y = 256; return y; } ",
        "out[0] = (float)f(n);",
    ),
    (
        "template explicit",
        "template <class T> float f(T x) { x = 256; return (float)x; }",
        "out[0] = f<bool>(n);",
    ),
    (
        "template local",
        "template <class T> float f(int v) { T x = v; return (float)x; }",
        "out[0] = f<bool>(n);",
    ),
];

#[test]
fn a_name_deduced_as_bool_holds_one() {
    let wrong: Vec<String> = DEDUCED_ROUTES
        .iter()
        .filter_map(|(route, head, body)| match run(head, body, 256) {
            Ok(1.0) => None,
            got => Some(format!("{route}: want 1, got {got:?}")),
        })
        .collect();
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
    // control: an initialiser of any other type keeps that type
    for body in [
        "auto x = n; out[0] = (float)x;",
        "auto x = n + 0; out[0] = (float)x;",
        "bool a = true; auto x = a + 255; out[0] = (float)x;",
        "auto x = n ? 256 : 0; out[0] = (float)x;",
        "bool a = true; auto x = a ? 256 : n; out[0] = (float)x;",
        "bool f = false; bool* q = &f; int c[2] = {256, 0}; int* p = c; auto x = p[*q]; out[0] = (float)x;",
    ] {
        assert_eq!(run("", body, 256), Ok(256.0), "{body}");
    }
}
