kind: explicit specialisation picked for a deduced template call (`unpopped-convert`)
---
The C-family walker inlines the explicit specialisation when a function template is called without `<...>` and one exists for
the deduced types; it declined before. Types with two C++ spellings (`long long`/`long`, `signed char`/`char`) and a
specialisation in another namespace still decline. Verified on the oracle.
