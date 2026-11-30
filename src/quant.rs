//! Integer-only affine dequantization for int8 / uint8 / int16 tensors.

use crate::fixed::{saturate, Fixed};

/// Affine quantization parameters of an output tensor:
/// `real = (raw - zero_point) * scale`.
///
/// The scale is stored in **Q16.16** so no floating point is ever needed on
/// the target. Compute it once on your PC: `scale_q16 = round(scale * 65536)`.
/// For example a TFLite scale of `0.003921569` (1/255) becomes `257`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantParams {
    /// Scale in Q16.16. Must be strictly positive.
    pub scale_q16: i32,
    /// Zero point of the tensor.
    pub zero_point: i32,
}

impl QuantParams {
    /// Creates quantization parameters from a Q16.16 scale and a zero point.
    pub const fn new(scale_q16: i32, zero_point: i32) -> Self {
        QuantParams {
            scale_q16,
            zero_point,
        }
    }

    /// Creates parameters from a rational scale `num / den`
    /// (e.g. `from_ratio(1, 255, -128)`), rounding to nearest.
    pub const fn from_ratio(num: i32, den: i32, zero_point: i32) -> Self {
        let s = (((num as i64) << 16) + (den as i64) / 2) / den as i64;
        QuantParams {
            scale_q16: saturate(s),
            zero_point,
        }
    }

    /// Dequantizes a raw integer value to Q16.16.
    #[inline]
    pub const fn dequantize(&self, raw: i32) -> Fixed {
        saturate((raw as i64 - self.zero_point as i64) * self.scale_q16 as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::ONE;

    #[test]
    fn dequantize_u8_unit_scale() {
        let q = QuantParams::new(ONE, 0);
        assert_eq!(q.dequantize(3), 3 * ONE);
    }

    #[test]
    fn dequantize_i8_with_zero_point() {
        let q = QuantParams::from_ratio(1, 255, -128);
        assert_eq!(q.scale_q16, 257);
        assert_eq!(q.dequantize(-128), 0);
        let top = q.dequantize(127);
        assert!((top - ONE).abs() < 200, "top = {top}");
    }

    #[test]
    fn saturates() {
        let q = QuantParams::new(i32::MAX, 0);
        assert_eq!(q.dequantize(i32::MAX), i32::MAX);
    }
}
