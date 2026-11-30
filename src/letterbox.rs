//! Mapping boxes from model-input space back to the original image.

use crate::bbox::BBox;
use crate::detection::Detections;
use crate::fixed::FRAC_BITS;

/// Describes how a source image was resized (keeping aspect ratio) and
/// padded ("letterboxed") to fit the model input.
///
/// All math is integer-only (scale in Q16.16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Letterbox {
    scale_q16: u32,
    pad_x: i32,
    pad_y: i32,
    src_w: i16,
    src_h: i16,
}

impl Letterbox {
    /// Computes the letterbox for a `src` image fitted into a `dst` input.
    ///
    /// Returns `None` if any dimension is zero or larger than 32767.
    pub fn new(src_w: u16, src_h: u16, dst_w: u16, dst_h: u16) -> Option<Self> {
        let max = i16::MAX as u16;
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return None;
        }
        if src_w > max || src_h > max || dst_w > max || dst_h > max {
            return None;
        }
        let sx = ((dst_w as u32) << FRAC_BITS) / src_w as u32;
        let sy = ((dst_h as u32) << FRAC_BITS) / src_h as u32;
        let scale_q16 = if sx < sy { sx } else { sy }.max(1);
        let new_w = ((src_w as u64 * scale_q16 as u64) >> FRAC_BITS) as i32;
        let new_h = ((src_h as u64 * scale_q16 as u64) >> FRAC_BITS) as i32;
        Some(Letterbox {
            scale_q16,
            pad_x: (dst_w as i32 - new_w).max(0) / 2,
            pad_y: (dst_h as i32 - new_h).max(0) / 2,
            src_w: src_w as i16,
            src_h: src_h as i16,
        })
    }

    /// Horizontal padding (pixels) added on the left in model space.
    pub const fn pad_x(&self) -> i32 {
        self.pad_x
    }

    /// Vertical padding (pixels) added on the top in model space.
    pub const fn pad_y(&self) -> i32 {
        self.pad_y
    }

    #[inline]
    fn unmap(&self, v: i16, pad: i32, max: i16) -> i16 {
        let n = ((v as i64 - pad as i64) << FRAC_BITS) + (self.scale_q16 as i64 >> 1);
        let r = n / self.scale_q16 as i64;
        r.clamp(0, max as i64) as i16
    }

    /// Converts a box from model-input coordinates to source-image
    /// coordinates, clamped to the source image.
    pub fn unmap_box(&self, b: BBox) -> BBox {
        BBox {
            x1: self.unmap(b.x1, self.pad_x, self.src_w),
            y1: self.unmap(b.y1, self.pad_y, self.src_h),
            x2: self.unmap(b.x2, self.pad_x, self.src_w),
            y2: self.unmap(b.y2, self.pad_y, self.src_h),
        }
    }

    /// Converts every detection of the list in place.
    pub fn unmap_all<const N: usize>(&self, dets: &mut Detections<N>) {
        for d in dets.as_mut_slice() {
            d.bbox = self.unmap_box(d.bbox);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn landscape_to_square() {
        // 320x240 -> 160x160: scale 0.5, content 160x120, pad_y = 20.
        let lb = Letterbox::new(320, 240, 160, 160).unwrap();
        assert_eq!((lb.pad_x(), lb.pad_y()), (0, 20));
        let b = lb.unmap_box(BBox {
            x1: 40,
            y1: 40,
            x2: 120,
            y2: 100,
        });
        assert_eq!(
            b,
            BBox {
                x1: 80,
                y1: 40,
                x2: 240,
                y2: 160
            }
        );
    }

    #[test]
    fn identity() {
        let lb = Letterbox::new(96, 96, 96, 96).unwrap();
        let b = BBox {
            x1: 3,
            y1: 4,
            x2: 50,
            y2: 60,
        };
        assert_eq!(lb.unmap_box(b), b);
    }

    #[test]
    fn clamps_to_source() {
        let lb = Letterbox::new(100, 50, 100, 100).unwrap();
        let b = lb.unmap_box(BBox {
            x1: 0,
            y1: 0,
            x2: 100,
            y2: 100,
        });
        assert_eq!(
            b,
            BBox {
                x1: 0,
                y1: 0,
                x2: 100,
                y2: 50
            }
        );
    }

    #[test]
    fn rejects_bad_sizes() {
        assert!(Letterbox::new(0, 10, 10, 10).is_none());
        assert!(Letterbox::new(10, 10, 40000, 10).is_none());
    }
}
