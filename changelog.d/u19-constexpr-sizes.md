kind: array sizes from `constexpr` calls (U19)
---
`unpopped-convert`: an array size, or a `const`/`constexpr` integer local, that comes from a `constexpr` function call (`float s[ceildiv(n, 4)]`) is now read as that value (U19).
