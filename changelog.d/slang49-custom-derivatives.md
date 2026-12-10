kind: `unpopped-autodiff` takes custom derivatives (Slang union row 49)
---
A `CustomDerivative` names, for one function of a module, a forward derivative, a reverse derivative or both. `forward_module_with` and `reverse_module_with` use them for every call of that function and run its body only for its values; a mode with none supplied differentiates the body as before. The functions involved take scalar parameters only, and a derivative with the wrong signature is refused with the new `AutodiffError::CustomDerivative` (`tests/custom_derivatives.rs`).
