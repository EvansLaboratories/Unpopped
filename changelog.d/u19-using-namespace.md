kind: C-family `using namespace` of a declared namespace lifts
---
A kernel body that opens a namespace the source declares (`using namespace a::b;`) now lifts: the directive changes no lookup the walker does, because a name is found under its one declaration and a name declared in two namespaces declines where it is used. A namespace the source does not declare still declines. Verified by `kernel_body_using_declarations`.
