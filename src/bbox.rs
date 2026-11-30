//! Integer bounding boxes.

use crate::fixed::{Fixed, FRAC_BITS};

/// An axis-aligned bounding box in integer pixel coordinates.
///
/// The box covers `x1..x2` horizontally and `y1..y2` vertically
/// (`x2`/`y2` exclusive). Coordinates are `i16`, which is plenty for any
/// camera a microcontroller can handle and keeps detections small in RAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BBox {
    /// Left edge.
    pub x1: i16,
    /// Top edge.
    pub y1: i16,
    /// Right edge (exclusive).
    pub x2: i16,
    /// Bottom edge (exclusive).
    pub y2: i16,
}

impl BBox {
    /// An empty box at the origin.
    pub const ZERO: BBox = BBox {
        x1: 0,
        y1: 0,
        x2: 0,
        y2: 0,
    };

    /// Builds a box from two corners. The corners are reordered if needed.
    pub const fn from_corners(xa: i16, ya: i16, xb: i16, yb: i16) -> Self {
        let (x1, x2) = if xa <= xb { (xa, xb) } else { (xb, xa) };
        let (y1, y2) = if ya <= yb { (ya, yb) } else { (yb, ya) };
        BBox { x1, y1, x2, y2 }
    }

    /// Builds a box from its top-left corner and its size (saturating).
    pub const fn from_xywh(x: i16, y: i16, w: u16, h: u16) -> Self {
        BBox {
            x1: x,
            y1: y,
            x2: x.saturating_add(if w > i16::MAX as u16 {
                i16::MAX
            } else {
                w as i16
            }),
            y2: y.saturating_add(if h > i16::MAX as u16 {
                i16::MAX
            } else {
                h as i16
            }),
        }
    }

    /// Width in pixels (never negative).
    #[inline]
    pub const fn width(&self) -> i32 {
        let w = self.x2 as i32 - self.x1 as i32;
        if w > 0 {
            w
        } else {
            0
        }
    }

    /// Height in pixels (never negative).
    #[inline]
    pub const fn height(&self) -> i32 {
        let h = self.y2 as i32 - self.y1 as i32;
        if h > 0 {
            h
        } else {
            0
        }
    }

    /// Area in square pixels.
    #[inline]
    pub const fn area(&self) -> i64 {
        self.width() as i64 * self.height() as i64
    }

    /// `true` if the box has no area.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.width() == 0 || self.height() == 0
    }

    /// Center of the box (integer, rounded toward negative infinity).
    #[inline]
    pub const fn center(&self) -> (i16, i16) {
        (
            ((self.x1 as i32 + self.x2 as i32) >> 1) as i16,
            ((self.y1 as i32 + self.y2 as i32) >> 1) as i16,
        )
    }

    /// Clamps the box to the `0..=width` x `0..=height` rectangle.
    pub const fn clamp(self, width: i16, height: i16) -> Self {
        const fn c(v: i16, max: i16) -> i16 {
            if v < 0 {
                0
            } else if v > max {
                max
            } else {
                v
            }
        }
        BBox {
            x1: c(self.x1, width),
            y1: c(self.y1, height),
            x2: c(self.x2, width),
            y2: c(self.y2, height),
        }
    }

    /// Area of the intersection with `other`.
    pub const fn intersection_area(&self, other: &BBox) -> i64 {
        let x1 = if self.x1 > other.x1 {
            self.x1
        } else {
            other.x1
        };
        let y1 = if self.y1 > other.y1 {
            self.y1
        } else {
            other.y1
        };
        let x2 = if self.x2 < other.x2 {
            self.x2
        } else {
            other.x2
        };
        let y2 = if self.y2 < other.y2 {
            self.y2
        } else {
            other.y2
        };
        let w = x2 as i32 - x1 as i32;
        let h = y2 as i32 - y1 as i32;
        if w > 0 && h > 0 {
            w as i64 * h as i64
        } else {
            0
        }
    }

    /// Area of the union with `other`.
    #[inline]
    pub const fn union_area(&self, other: &BBox) -> i64 {
        self.area() + other.area() - self.intersection_area(other)
    }

    /// Intersection-over-union as a Q16.16 value in `0..=ONE`.
    ///
    /// Uses one integer division. Prefer [`BBox::iou_gt`] in hot loops.
    pub fn iou(&self, other: &BBox) -> Fixed {
        let union = self.union_area(other);
        if union <= 0 {
            return 0;
        }
        ((self.intersection_area(other) << FRAC_BITS) / union) as Fixed
    }

    /// Returns `true` if `IoU(self, other) > threshold` (Q16.16), **without
    /// any division**: `inter * 65536 > threshold * union`.
    pub fn iou_gt(&self, other: &BBox, threshold: Fixed) -> bool {
        let union = self.union_area(other);
        if union <= 0 {
            return false;
        }
        (self.intersection_area(other) << FRAC_BITS) > (threshold as i64) * union
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed::{from_percent, HALF, ONE};

    #[test]
    fn corners_are_reordered() {
        let b = BBox::from_corners(10, 20, 0, 5);
        assert_eq!(
            b,
            BBox {
                x1: 0,
                y1: 5,
                x2: 10,
                y2: 20
            }
        );
    }

    #[test]
    fn size_and_area() {
        let b = BBox::from_xywh(2, 3, 10, 4);
        assert_eq!((b.width(), b.height(), b.area()), (10, 4, 40));
        assert!(BBox::ZERO.is_empty());
        assert_eq!(b.center(), (7, 5));
    }

    #[test]
    fn clamp_works() {
        let b = BBox {
            x1: -5,
            y1: -5,
            x2: 500,
            y2: 50,
        }
        .clamp(100, 80);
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
    fn iou_values() {
        let a = BBox::from_xywh(0, 0, 10, 10);
        assert_eq!(a.iou(&a), ONE);
        assert_eq!(a.iou(&BBox::from_xywh(20, 20, 5, 5)), 0);
        // Half overlap: inter = 50, union = 150 => 1/3
        let b = BBox::from_xywh(5, 0, 10, 10);
        let iou = a.iou(&b);
        assert!((iou - ONE / 3).abs() < 2, "iou = {iou}");
        // 50 x 2 = 100 > 0.3 * 150 = 45 but not > 0.5 * 150
        assert!(a.iou_gt(&b, from_percent(30)));
        assert!(!a.iou_gt(&b, HALF));
    }

    #[test]
    fn extreme_coordinates_do_not_overflow() {
        let a = BBox {
            x1: i16::MIN,
            y1: i16::MIN,
            x2: i16::MAX,
            y2: i16::MAX,
        };
        assert_eq!(a.iou(&a), ONE);
        assert!(!a.iou_gt(&a, ONE));
    }
}
