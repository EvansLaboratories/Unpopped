kind: convert: out-of-class member definitions match any spelling of an integer type (U19)
---
A member defined outside its class template for one type, such as `template <> uint8_t MaxR<uint8_t>::init()`, was matched to a use of the class only when both wrote the type the same way as the matcher does internally. With `uint8_t`, `int64_t`, `uint32_t` and the like it was not found, and `decltype(F::init())` or the call declined. Both sides now use one spelling. Tested by running the lifted kernel for four spelling pairs; the test fails without the change.
