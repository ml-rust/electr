//! Zero-dependency double-precision complex arithmetic for AC power and sequence networks.

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use serde::{Deserialize, Serialize};

use crate::error::ElectrError;

/// Double-precision complex number (`re + j*im`) used for phasors, impedances, and admittances.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Complex64 {
    /// Real component.
    pub re: f64,
    /// Imaginary component.
    pub im: f64,
}

impl Complex64 {
    /// Additive identity `0 + j0`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Multiplicative identity `1 + j0`.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    /// Imaginary unit `0 + j1`.
    pub const J: Self = Self { re: 0.0, im: 1.0 };

    /// Constructs a complex number from rectangular components `re + j*im`.
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Constructs a complex number from polar magnitude and phase angle in radians.
    #[must_use]
    pub fn from_polar(mag: f64, angle_rad: f64) -> Self {
        let (sin, cos) = angle_rad.sin_cos();
        Self {
            re: mag * cos,
            im: mag * sin,
        }
    }

    /// Returns `true` if both real and imaginary parts are finite.
    #[must_use]
    pub const fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Returns the Euclidean magnitude `|z| = hypot(re, im)`.
    #[must_use]
    pub fn mag(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Returns the squared magnitude `re^2 + im^2`.
    #[must_use]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Returns the principal phase angle in radians in `[-pi, pi]`.
    #[must_use]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    /// Returns the complex conjugate `re - j*im`.
    #[must_use]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Computes the multiplicative inverse `1 / self`, rejecting zero or non-finite values.
    pub fn inv(self) -> Result<Self, ElectrError> {
        if !self.is_finite() {
            return Err(ElectrError::InvalidParameter(
                "cannot invert non-finite complex number".to_owned(),
            ));
        }
        let scale = self.re.abs().max(self.im.abs());
        if scale <= 0.0 {
            return Err(ElectrError::InvalidParameter(
                "cannot invert zero complex number".to_owned(),
            ));
        }
        // Scale by max(|re|, |im|) so large or subnormal operands avoid overflow/underflow.
        let r = self.re / scale;
        let i = self.im / scale;
        let denom = r * r + i * i;
        let result = Self {
            re: (r / denom) / scale,
            im: (-i / denom) / scale,
        };
        if !result.is_finite() {
            return Err(ElectrError::InvalidParameter(
                "complex inverse overflowed f64 range".to_owned(),
            ));
        }
        Ok(result)
    }

    /// Computes `self / rhs`, rejecting zero divisors and non-finite operands or results.
    pub fn checked_div(self, rhs: Self) -> Result<Self, ElectrError> {
        if !self.is_finite() || !rhs.is_finite() {
            return Err(ElectrError::InvalidParameter(
                "complex division requires finite operands".to_owned(),
            ));
        }
        if rhs.re.abs().max(rhs.im.abs()) <= 0.0 {
            return Err(ElectrError::InvalidParameter(
                "cannot divide complex number by zero".to_owned(),
            ));
        }
        let result = self / rhs;
        if !result.is_finite() {
            return Err(ElectrError::InvalidParameter(
                "complex division overflowed f64 range".to_owned(),
            ));
        }
        Ok(result)
    }
}

impl fmt::Display for Complex64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im.abs() <= 0.0 {
            write!(f, "{} + j0", self.re)
        } else if self.im < 0.0 {
            write!(f, "{} - j{}", self.re, -self.im)
        } else {
            write!(f, "{} + j{}", self.re, self.im)
        }
    }
}

impl Neg for Complex64 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Add for Complex64 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex64 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex64 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Div for Complex64 {
    type Output = Self;

    fn div(self, rhs: Self) -> Self::Output {
        // Smith's algorithm avoids intermediate squaring overflow/underflow.
        if rhs.re.abs() >= rhs.im.abs() {
            let r = rhs.im / rhs.re;
            let denom = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / denom,
                im: (self.im - self.re * r) / denom,
            }
        } else {
            let r = rhs.re / rhs.im;
            let denom = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / denom,
                im: (self.im * r - self.re) / denom,
            }
        }
    }
}

impl Mul<f64> for Complex64 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self::Output {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl Mul<Complex64> for f64 {
    type Output = Complex64;

    fn mul(self, rhs: Complex64) -> Self::Output {
        Complex64 {
            re: self * rhs.re,
            im: self * rhs.im,
        }
    }
}

impl Div<f64> for Complex64 {
    type Output = Self;

    fn div(self, rhs: f64) -> Self::Output {
        Self {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}

impl AddAssign for Complex64 {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl SubAssign for Complex64 {
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl MulAssign for Complex64 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for Complex64 {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4};

    use super::Complex64;
    use crate::error::ElectrError;

    #[test]
    fn polar_rectangular_roundtrip_and_arithmetic() -> Result<(), ElectrError> {
        let a = Complex64::from_polar(2.0, FRAC_PI_3);
        assert!((a.mag() - 2.0).abs() < 1e-12);
        assert!((a.arg() - FRAC_PI_3).abs() < 1e-12);
        assert!((a.re - 1.0).abs() < 1e-12);
        assert!((a.im - 3.0_f64.sqrt()).abs() < 1e-12);

        let b = Complex64::from_polar(4.0, -FRAC_PI_4);
        assert!((b.mag() - 4.0).abs() < 1e-12);
        assert!((b.arg() + FRAC_PI_4).abs() < 1e-12);

        let z1 = Complex64::new(3.0, 4.0);
        let z2 = Complex64::new(1.0, -2.0);
        assert!((z1.mag() - 5.0).abs() < 1e-12);
        assert!((z1.conj().re - 3.0).abs() < 1e-12);
        assert!((z1.conj().im + 4.0).abs() < 1e-12);

        let sum = z1 + z2;
        assert!((sum.re - 4.0).abs() < 1e-12);
        assert!((sum.im - 2.0).abs() < 1e-12);

        let diff = z1 - z2;
        assert!((diff.re - 2.0).abs() < 1e-12);
        assert!((diff.im - 6.0).abs() < 1e-12);

        let prod = z1 * z2;
        // (3 + j4)(1 - j2) = (3 + 8) + j(4 - 6) = 11 - j2
        assert!((prod.re - 11.0).abs() < 1e-12);
        assert!((prod.im + 2.0).abs() < 1e-12);

        let quot = z1 / z2;
        // (3 + j4)/(1 - j2) = (3 - 8 + j(4 + 6)) / 5 = -1 + j2
        assert!((quot.re + 1.0).abs() < 1e-12);
        assert!((quot.im - 2.0).abs() < 1e-12);
        assert!((quot * z2 - z1).mag() < 1e-12);

        let neg = -z1;
        assert!((neg.re + 3.0).abs() < 1e-12);
        assert!((neg.im + 4.0).abs() < 1e-12);

        let inv = z1.inv()?;
        assert!((z1 * inv - Complex64::ONE).mag() < 1e-12);

        let j_inv = Complex64::J.inv()?;
        assert!((j_inv + Complex64::J).mag() < 1e-12);
        assert!((Complex64::J.arg() - FRAC_PI_2).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn zero_and_non_finite_division_rejected() {
        assert!(matches!(
            Complex64::ZERO.inv(),
            Err(ElectrError::InvalidParameter(_))
        ));
        assert!(matches!(
            Complex64::new(-0.0, 0.0).inv(),
            Err(ElectrError::InvalidParameter(_))
        ));
        assert!(matches!(
            Complex64::new(f64::NAN, 1.0).inv(),
            Err(ElectrError::InvalidParameter(_))
        ));
        assert!(matches!(
            Complex64::new(f64::INFINITY, 0.0).inv(),
            Err(ElectrError::InvalidParameter(_))
        ));
        assert!(matches!(
            Complex64::ONE.checked_div(Complex64::ZERO),
            Err(ElectrError::InvalidParameter(_))
        ));
    }

    #[test]
    fn complex_extreme_scale_and_json_roundtrip() -> Result<(), ElectrError> {
        let large = Complex64::new(3e200, 4e200);
        let inv = large.inv()?;
        assert!((inv.re - 0.12e-200).abs() < 1e-212);
        assert!((inv.im + 0.16e-200).abs() < 1e-212);

        let z = Complex64::new(0.25, -1.75);
        let json = serde_json::to_string(&z)?;
        let decoded: Complex64 = serde_json::from_str(&json)?;
        assert!((decoded.re - z.re).abs() < 1e-15);
        assert!((decoded.im - z.im).abs() < 1e-15);
        Ok(())
    }
}
