//! Q16.16 fixed-point helpers.
//!
//! All values of type [`Fixed`] are signed 32-bit integers holding
//! `value * 65536`. Everything here is pure integer arithmetic, so it runs
//! efficiently on cores without a floating point unit (Cortex-M0/M0+/M3,
//! RISC-V `imc`, ...).

/// A Q16.16 fixed-point number (`real = raw / 65536`).
pub type Fixed = i32;

/// Number of fractional bits.
pub const FRAC_BITS: u32 = 16;
/// `1.0` in Q16.16.
pub const ONE: Fixed = 1 << FRAC_BITS;
/// `0.5` in Q16.16.
pub const HALF: Fixed = ONE / 2;

/// Saturates a 64-bit value into the [`Fixed`] range.
#[inline]
pub const fn saturate(v: i64) -> Fixed {
    if v > i32::MAX as i64 {
        i32::MAX
    } else if v < i32::MIN as i64 {
        i32::MIN
    } else {
        v as i32
    }
}

/// Converts an integer to Q16.16.
#[inline]
pub const fn from_int(v: i16) -> Fixed {
    (v as i32) << FRAC_BITS
}

/// Converts a percentage (`0..=100`) to Q16.16, rounding to nearest.
///
/// `from_percent(25)` is exactly `0.25`.
#[inline]
pub const fn from_percent(p: u8) -> Fixed {
    ((p as i32) * ONE + 50) / 100
}

/// Builds the Q16.16 value of `num / den` (truncating). `den` must not be 0.
#[inline]
pub const fn from_ratio(num: i32, den: i32) -> Fixed {
    saturate(((num as i64) << FRAC_BITS) / den as i64)
}

/// Saturating Q16.16 multiplication.
#[inline]
pub const fn mul(a: Fixed, b: Fixed) -> Fixed {
    saturate((a as i64 * b as i64) >> FRAC_BITS)
}

/// Rounds a Q16.16 value held in an `i64` to the nearest `i16`, saturating.
#[inline]
pub const fn round_to_i16(v: i64) -> i16 {
    let r = (v + (1 << (FRAC_BITS - 1))) >> FRAC_BITS;
    if r > i16::MAX as i64 {
        i16::MAX
    } else if r < i16::MIN as i64 {
        i16::MIN
    } else {
        r as i16
    }
}

/// Piecewise-linear sigmoid approximation (PLAN-style), shifts and adds only.
///
/// Input and output are Q16.16. The output is in `0.0..=1.0`, monotonic and
/// symmetric (`sigmoid(-x) == 1 - sigmoid(x)`). Maximum absolute error is
/// about 0.02, which is far below the resolution of an int8 model.
pub fn sigmoid(x: Fixed) -> Fixed {
    let ax = (x as i64).abs();
    let y = if ax >= 5 * ONE as i64 {
        ONE as i64
    } else if ax >= ONE as i64 {
        // min of the two linear segments => continuous and monotonic.
        let mid = (ax >> 3) + 40_960; // 0.125 * |x| + 0.625
        let high = (ax >> 5) + 55_296; // 0.03125 * |x| + 0.84375
        if mid < high {
            mid
        } else {
            high
        }
    } else {
        (ax >> 2) + HALF as i64 // 0.25 * |x| + 0.5
    };
    let y = y as i32;
    if x >= 0 {
        y
    } else {
        ONE - y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_is_exact() {
        assert_eq!(from_percent(25), 16_384);
        assert_eq!(from_percent(100), ONE);
        assert_eq!(from_percent(0), 0);
    }

    #[test]
    fn mul_works() {
        assert_eq!(mul(HALF, HALF), ONE / 4);
        assert_eq!(mul(from_int(3), from_int(4)), from_int(12));
        assert_eq!(mul(i32::MAX, i32::MAX), i32::MAX);
    }

    #[test]
    fn ratio_works() {
        assert_eq!(from_ratio(1, 2), HALF);
        assert_eq!(from_ratio(3, 1), from_int(3));
    }

    #[test]
    fn sigmoid_basic_properties() {
        assert_eq!(sigmoid(0), HALF);
        assert_eq!(sigmoid(from_int(10)), ONE);
        assert_eq!(sigmoid(from_int(-10)), 0);
        let mut prev = sigmoid(from_int(-8));
        let mut x = from_int(-8);
        while x < from_int(8) {
            x += 100;
            let y = sigmoid(x);
            assert!(y >= prev, "not monotonic at {x}");
            prev = y;
        }
        for k in -40..=40 {
            let x = k * 6_553;
            assert_eq!(sigmoid(-x), ONE - sigmoid(x));
        }
    }

    #[test]
    fn sigmoid_is_close_to_reference() {
        // sigmoid(1) = 0.7311, sigmoid(2) = 0.8808, sigmoid(3) = 0.9526
        let cases = [(1, 0.7311), (2, 0.8808), (3, 0.9526)];
        for (x, expect) in cases {
            let got = sigmoid(from_int(x)) as f64 / ONE as f64;
            assert!((got - expect).abs() < 0.025, "x={x} got={got}");
        }
    }

    #[test]
    fn rounding_and_saturation() {
        assert_eq!(round_to_i16(from_int(5) as i64 + 0x7FFF), 5);
        assert_eq!(round_to_i16(from_int(5) as i64 + 0x8000), 6);
        assert_eq!(round_to_i16(i64::MAX / 2), i16::MAX);
        assert_eq!(round_to_i16(i64::MIN / 2), i16::MIN);
    }
}
