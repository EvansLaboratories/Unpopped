// SPDX-License-Identifier: MIT OR Apache-2.0
//! The integer preprocessor-expression evaluator behind `#if` and `#elif` (split out of `context.rs`, ROADMAP U39 slice C2).

use super::Defs;

/// A recursive-descent evaluator of an integer preprocessor expression.
pub(super) struct Expr<'a> {
    t: Vec<String>,
    i: usize,
    defs: &'a Defs,
    /// A `u` literal was read, and a value went below zero: C would compare those as unsigned, which this evaluator does not.
    unsigned: bool,
    negative: bool,
    /// A left shift left `int`'s range: fine in `#if` (64-bit), not the value C gives a macro body of `int` literals.
    pub(super) wide: bool,
}

impl<'a> Expr<'a> {
    pub(super) fn new(src: &str, defs: &'a Defs) -> Self {
        let mut t = Vec::new();
        let cs: Vec<char> = src.chars().collect();
        let mut i = 0;
        while i < cs.len() {
            let c = cs[i];
            if c.is_whitespace() {
                i += 1;
            } else if c.is_ascii_alphanumeric() || c == '_' {
                let j = (i..cs.len())
                    .find(|&j| !(cs[j].is_ascii_alphanumeric() || cs[j] == '_'))
                    .unwrap_or(cs.len());
                t.push(cs[i..j].iter().collect());
                i = j;
            } else {
                let two: String = cs[i..(i + 2).min(cs.len())].iter().collect();
                if matches!(
                    two.as_str(),
                    "&&" | "||" | "==" | "!=" | "<=" | ">=" | "<<" | ">>"
                ) {
                    t.push(two);
                    i += 2;
                } else {
                    t.push(c.to_string());
                    i += 1;
                }
            }
        }
        Self {
            t,
            i: 0,
            defs,
            unsigned: false,
            negative: false,
            wide: false,
        }
    }

    fn peek(&self) -> &str {
        self.t.get(self.i).map_or("", String::as_str)
    }

    fn eat(&mut self, s: &str) -> bool {
        let hit = self.peek() == s;
        if hit {
            self.i += 1;
        }
        hit
    }

    pub(super) fn value(&mut self) -> Result<i64, String> {
        let v = self.or()?;
        if self.i == self.t.len() {
            if self.unsigned && self.negative {
                return Err(
                    "unsigned arithmetic below zero in a preprocessor condition".to_string()
                );
            }
            Ok(v)
        } else {
            Err(format!("the preprocessor condition `{}`", self.t.join(" ")))
        }
    }

    fn or(&mut self) -> Result<i64, String> {
        let mut v = self.and()?;
        while self.eat("||") {
            let r = self.and()?;
            v = i64::from(v != 0 || r != 0);
        }
        Ok(v)
    }

    fn and(&mut self) -> Result<i64, String> {
        let mut v = self.bit_or()?;
        while self.eat("&&") {
            let r = self.bit_or()?;
            v = i64::from(v != 0 && r != 0);
        }
        Ok(v)
    }

    fn bit_or(&mut self) -> Result<i64, String> {
        let mut v = self.bit_xor()?;
        while self.eat("|") {
            v |= self.bit_xor()?;
        }
        Ok(v)
    }

    fn bit_xor(&mut self) -> Result<i64, String> {
        let mut v = self.bit_and()?;
        while self.eat("^") {
            v ^= self.bit_and()?;
        }
        Ok(v)
    }

    fn bit_and(&mut self) -> Result<i64, String> {
        let mut v = self.equality()?;
        while self.eat("&") {
            v &= self.equality()?;
        }
        Ok(v)
    }

    fn shift(&mut self) -> Result<i64, String> {
        let mut v = self.sum()?;
        loop {
            let left = match self.peek() {
                "<<" => true,
                ">>" => false,
                _ => return Ok(v),
            };
            self.i += 1;
            let by = u32::try_from(self.sum()?)
                .ok()
                .filter(|n| *n < 63)
                .ok_or("a shift count out of range in a preprocessor expression")?;
            if left {
                v = v
                    .checked_mul(1i64 << by)
                    .ok_or("an overflow in a preprocessor expression")?;
                self.wide |= i32::try_from(v).is_err();
            } else {
                v >>= by;
            }
        }
    }

    fn equality(&mut self) -> Result<i64, String> {
        let mut v = self.relational()?;
        loop {
            let equal = match self.peek() {
                "==" => true,
                "!=" => false,
                _ => return Ok(v),
            };
            self.i += 1;
            let r = self.relational()?;
            v = i64::from((v == r) == equal);
        }
    }

    fn relational(&mut self) -> Result<i64, String> {
        let mut v = self.shift()?;
        loop {
            let op = self.peek().to_string();
            if !matches!(op.as_str(), "<" | "<=" | ">" | ">=") {
                return Ok(v);
            }
            self.i += 1;
            let r = self.shift()?;
            v = i64::from(match op.as_str() {
                "<" => v < r,
                "<=" => v <= r,
                ">" => v > r,
                _ => v >= r,
            });
        }
    }

    fn sum(&mut self) -> Result<i64, String> {
        let mut v = self.prod()?;
        loop {
            if self.eat("+") {
                v = v
                    .checked_add(self.prod()?)
                    .ok_or("an overflow in a preprocessor expression")?;
            } else if self.eat("-") {
                v = v
                    .checked_sub(self.prod()?)
                    .ok_or("an overflow in a preprocessor expression")?;
                self.negative |= v < 0;
            } else {
                return Ok(v);
            }
        }
    }

    fn prod(&mut self) -> Result<i64, String> {
        let mut v = self.unary()?;
        loop {
            if self.eat("*") {
                v = v
                    .checked_mul(self.unary()?)
                    .ok_or("an overflow in a preprocessor expression")?;
            } else if self.eat("/") {
                let d = self.unary()?;
                v = v
                    .checked_div(d)
                    .ok_or("a division by zero in a preprocessor expression")?;
            } else if self.eat("%") {
                let d = self.unary()?;
                v = v
                    .checked_rem(d)
                    .ok_or("a remainder by zero in a preprocessor expression")?;
            } else {
                break;
            }
        }
        Ok(v)
    }

    fn unary(&mut self) -> Result<i64, String> {
        let v = self.operand()?;
        self.negative |= v < 0;
        Ok(v)
    }

    /// `defined NAME` or `defined(NAME)`, after the `defined` token.
    fn defined(&mut self) -> Result<i64, String> {
        let paren = self.eat("(");
        let name = self.peek().to_string();
        self.i += 1;
        if paren && !self.eat(")") {
            return Err("an unbalanced `defined(`".to_string());
        }
        Ok(i64::from(self.defs.contains_key(&name)))
    }

    fn operand(&mut self) -> Result<i64, String> {
        if self.eat("!") {
            return Ok(i64::from(self.unary()? == 0));
        }
        if self.eat("~") {
            return Ok(!self.unary()?);
        }
        if self.eat("-") {
            return self
                .unary()?
                .checked_neg()
                .ok_or_else(|| "an overflow in a preprocessor expression".to_string());
        }
        if self.eat("(") {
            let v = self.or()?;
            return if self.eat(")") {
                Ok(v)
            } else {
                Err("an unbalanced `(` in a preprocessor condition".to_string())
            };
        }
        let tok = self.peek().to_string();
        self.i += 1;
        if tok == "defined" {
            return self.defined();
        }
        if let Some(n) = c_integer(tok.trim_end_matches(['u', 'U', 'l', 'L'])) {
            self.unsigned |= tok.contains(['u', 'U']);
            return Ok(n);
        }
        if tok
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        {
            // an undefined name is 0, as in C; a defined one the pass cannot evaluate must not be
            return match self.defs.get(&tok) {
                None => Ok(0),
                Some(Some(v)) => Ok(*v),
                Some(None) => Err(format!(
                    "the macro `{tok}`, which has no integer value, in a preprocessor condition"
                )),
            };
        }
        Err(format!("the token `{tok}` in a preprocessor condition"))
    }
}

/// A decimal, hexadecimal or octal literal (a leading `0`, as C reads it), with an optional `-`.
pub(super) fn c_integer(text: &str) -> Option<i64> {
    let digits = text.strip_prefix('-').unwrap_or(text);
    if digits.len() > 1 && digits.starts_with('0') {
        let (body, radix) = match digits.strip_prefix("0x").or(digits.strip_prefix("0X")) {
            Some(hex) if hex.starts_with(|c: char| c.is_ascii_hexdigit()) => (hex, 16),
            _ => (digits, 8),
        };
        let v = i64::from_str_radix(body, radix).ok()?;
        Some(if digits.len() < text.len() { -v } else { v })
    } else {
        text.parse().ok()
    }
}
