kind: lifts decline a strided layout or rank-changing reshape view
---
- `lift_elementwise_opdef` and the other lifts now decline, with `LiftDecline::UnsupportedForm`, an op whose input has a `View::Layout` or a rank-changing `View::Reshape`: a lifted kernel could read such an input at the wrong elements.
