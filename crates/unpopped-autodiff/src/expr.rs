// SPDX-License-Identifier: MIT OR Apache-2.0
//! The derivative of a scalar expression. `None` means "zero", so that a term that does not depend on a differentiated
//! value is never built (`pow(a, b)` with a constant `b` takes no logarithm of `a`).

use unpopped::ir::{BinaryOp, CastSpec, ScalarExpr as E, UnaryOp};

use crate::{AutodiffError, Tangents, is_integer, variant_name};

type Derivative = Result<Option<E>, AutodiffError>;

fn c(v: f64) -> E {
    E::Const(v)
}

fn add(a: E, b: E) -> E {
    E::Add(Box::new(a), Box::new(b))
}

fn sub(a: E, b: E) -> E {
    E::Sub(Box::new(a), Box::new(b))
}

fn mul(a: E, b: E) -> E {
    E::Mul(Box::new(a), Box::new(b))
}

fn div(a: E, b: E) -> E {
    E::Div(Box::new(a), Box::new(b))
}

fn un(op: UnaryOp, a: E) -> E {
    E::Unary(op, Box::new(a))
}

fn bin(op: BinaryOp, a: E, b: E) -> E {
    E::Binary(op, Box::new(a), Box::new(b))
}

fn select(cond: E, a: E, b: E) -> E {
    E::Select(Box::new(cond), Box::new(a), Box::new(b))
}

fn sum(a: Option<E>, b: Option<E>) -> Option<E> {
    match (a, b) {
        (Some(a), Some(b)) => Some(add(a, b)),
        (a, b) => a.or(b),
    }
}

/// `d * factor`, zero where `d` is.
fn scaled(d: Option<E>, factor: &E) -> Option<E> {
    d.map(|d| mul(d, factor.clone()))
}

/// Either arm's derivative, chosen by `cond`.
fn chosen(cond: E, a: Option<E>, b: Option<E>) -> Option<E> {
    if a.is_none() && b.is_none() {
        return None;
    }
    Some(select(
        cond,
        a.unwrap_or_else(|| c(0.0)),
        b.unwrap_or_else(|| c(0.0)),
    ))
}

impl Tangents {
    pub(crate) fn derivative(&self, e: &E) -> Derivative {
        Ok(match e {
            E::Local(l) => self
                .locals
                .get(*l as usize)
                .copied()
                .flatten()
                .map(E::Local),
            E::Const(_) | E::ConstInt(..) | E::CoordInt(..) | E::Coord(_) | E::Exec(_) => None,
            E::Add(a, b) => sum(self.derivative(a)?, self.derivative(b)?),
            E::Sub(a, b) => match (self.derivative(a)?, self.derivative(b)?) {
                (Some(a), Some(b)) => Some(sub(a, b)),
                (a, b) => a.or_else(|| b.map(|b| un(UnaryOp::Neg, b))),
            },
            E::Mul(a, b) => sum(
                scaled(self.derivative(a)?, b),
                scaled(self.derivative(b)?, a),
            ),
            E::Div(a, b) => self.quotient(e, a, b)?,
            E::Fma(a, b, add_to) => sum(
                sum(
                    scaled(self.derivative(a)?, b),
                    scaled(self.derivative(b)?, a),
                ),
                self.derivative(add_to)?,
            ),
            E::Unary(op, a) => match self.derivative(a)? {
                Some(d) => unary(*op, a, e)?.map(|slope| mul(d, slope)),
                None => None,
            },
            E::Binary(op, a, b) => self.binary(*op, (a, b), e)?,
            E::Select(cond, a, b) => {
                chosen((**cond).clone(), self.derivative(a)?, self.derivative(b)?)
            }
            E::Cast(a, spec) => self.cast(a, *spec)?,
            E::Bitcast(_, to) if is_integer(*to) => None,
            other => return Err(AutodiffError::Unsupported(variant_name(other))),
        })
    }

    /// `(da - q * db) / b`, where `q` is the quotient itself.
    fn quotient(&self, q: &E, a: &E, b: &E) -> Derivative {
        let da = self.derivative(a)?;
        let db = self.derivative(b)?.map(|db| mul(q.clone(), db));
        let top = match (da, db) {
            (Some(a), Some(b)) => Some(sub(a, b)),
            (a, b) => a.or_else(|| b.map(|b| un(UnaryOp::Neg, b))),
        };
        Ok(top.map(|top| div(top, b.clone())))
    }

    fn cast(&self, a: &E, spec: CastSpec) -> Derivative {
        if is_integer(spec.to) {
            return Ok(None);
        }
        match self.derivative(a)? {
            None => Ok(None),
            Some(d) if spec.to == self.compute => Ok(Some(d)),
            Some(_) => Err(AutodiffError::Unsupported(
                "a conversion to another float type".into(),
            )),
        }
    }

    fn binary(&self, op: BinaryOp, (a, b): (&E, &E), whole: &E) -> Derivative {
        use BinaryOp as B;
        if op.is_cmp() || op.is_int_only() {
            return Ok(None);
        }
        let (da, db) = (self.derivative(a)?, self.derivative(b)?);
        if da.is_none() && db.is_none() {
            return Ok(None);
        }
        let first_wins = |cmp| bin(cmp, a.clone(), b.clone());
        Ok(match op {
            B::Max | B::FmaxIeee => chosen(first_wins(B::CmpGe), da, db),
            B::Min | B::FminIeee => chosen(first_wins(B::CmpLe), da, db),
            B::Pow => {
                let lower = bin(B::Pow, a.clone(), sub(b.clone(), c(1.0)));
                let by_base = scaled(da, &mul(b.clone(), lower));
                let by_exponent = scaled(db, &mul(whole.clone(), un(UnaryOp::Log, a.clone())));
                sum(by_base, by_exponent)
            }
            other => return Err(AutodiffError::Unsupported(variant_name(&other))),
        })
    }
}

/// The slope of `op` at `x`, where `y = op(x)`. `None` for a piecewise-constant function.
fn unary(op: UnaryOp, x: &E, y: &E) -> Derivative {
    use UnaryOp as U;
    let x = || x.clone();
    let y = || y.clone();
    let square = || mul(x(), x());
    let over = |bottom: E| div(c(1.0), bottom);
    Ok(Some(match op {
        U::Floor | U::Ceil | U::Round | U::RoundAway | U::Trunc | U::Sign | U::Step => {
            return Ok(None);
        }
        U::Neg => c(-1.0),
        U::Abs => un(U::Sign, x()),
        U::Sqr => mul(c(2.0), x()),
        U::Sqrt => div(c(0.5), y()),
        U::Rsqrt => div(mul(c(-0.5), y()), x()),
        U::Cbrt => over(mul(c(3.0), mul(y(), y()))),
        U::Recip => un(U::Neg, mul(y(), y())),
        U::Exp => y(),
        U::Exp2 => mul(y(), c(std::f64::consts::LN_2)),
        U::Expm1 => add(y(), c(1.0)),
        U::Log => over(x()),
        U::Log2 => over(mul(x(), c(std::f64::consts::LN_2))),
        U::Log10 => over(mul(x(), c(std::f64::consts::LN_10))),
        U::Log1p => over(add(c(1.0), x())),
        U::Sin => un(U::Cos, x()),
        U::Cos => un(U::Neg, un(U::Sin, x())),
        U::Tan => add(c(1.0), mul(y(), y())),
        U::Sinh => un(U::Cosh, x()),
        U::Cosh => un(U::Sinh, x()),
        U::Tanh => sub(c(1.0), mul(y(), y())),
        U::Asin => un(U::Rsqrt, sub(c(1.0), square())),
        U::Acos => un(U::Neg, un(U::Rsqrt, sub(c(1.0), square()))),
        U::Atan => over(add(c(1.0), square())),
        U::Asinh => un(U::Rsqrt, add(square(), c(1.0))),
        U::Acosh => un(U::Rsqrt, sub(square(), c(1.0))),
        U::Atanh => over(sub(c(1.0), square())),
        U::Sigmoid => mul(y(), sub(c(1.0), y())),
        U::Relu => bin(BinaryOp::CmpGt, x(), c(0.0)),
        U::Silu => {
            let s = un(U::Sigmoid, x());
            mul(s.clone(), add(c(1.0), mul(x(), sub(c(1.0), s))))
        }
        U::Erf => gaussian(x()),
        U::Erfc => un(U::Neg, gaussian(x())),
        other => return Err(AutodiffError::Unsupported(variant_name(&other))),
    }))
}

/// The slope of `erf`: `2/sqrt(pi) * exp(-x*x)`.
fn gaussian(x: E) -> E {
    mul(
        c(std::f64::consts::FRAC_2_SQRT_PI),
        un(UnaryOp::Exp, un(UnaryOp::Neg, mul(x.clone(), x))),
    )
}
