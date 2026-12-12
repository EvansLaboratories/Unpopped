kind: additive: custom derivatives of functions with struct parameters (U54)
---
A function given an `unpopped_autodiff::CustomDerivative` may now take struct parameters. A struct counts as its fields, in
order: the derivatives take scalar parameters only. Both modes are checked through the oracle against the derivative of
the body.
