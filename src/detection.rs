//! Detection records and a fixed-capacity, always-sorted container.

use crate::bbox::BBox;
use crate::fixed::Fixed;

/// One detected object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Detection {
    /// Bounding box in input-image pixel coordinates.
    pub bbox: BBox,
    /// Confidence in Q16.16, `0..=ONE` (use [`Detection::score_percent`]
    /// for a human-friendly value).
    pub score: Fixed,
    /// Index of the best class.
    pub class_id: u16,
}

impl Detection {
    /// An all-zero detection, used to initialise fixed-size arrays.
    pub const ZERO: Detection = Detection {
        bbox: BBox::ZERO,
        score: 0,
        class_id: 0,
    };

    /// Confidence as an integer percentage `0..=100`.
    #[inline]
    pub const fn score_percent(&self) -> u8 {
        let p = ((self.score as i64) * 100 + (1 << 15)) >> 16;
        if p < 0 {
            0
        } else if p > 100 {
            100
        } else {
            p as u8
        }
    }
}

/// A fixed-capacity list of [`Detection`]s, kept **sorted by descending
/// score**. It lives entirely on the stack (or in a `static`), so no
/// allocator is needed.
///
/// When the list is full, inserting a better detection evicts the worst one.
#[derive(Clone, Debug)]
pub struct Detections<const N: usize> {
    pub(crate) items: [Detection; N],
    pub(crate) len: usize,
}

impl<const N: usize> Default for Detections<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> Detections<N> {
    /// Creates an empty list.
    pub const fn new() -> Self {
        Detections {
            items: [Detection::ZERO; N],
            len: 0,
        }
    }

    /// Maximum number of detections that can be stored.
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    /// Number of stored detections.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// `true` if no detection is stored.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Removes every detection.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// The stored detections, best score first.
    #[inline]
    pub fn as_slice(&self) -> &[Detection] {
        &self.items[..self.len]
    }

    /// Iterator over the stored detections, best score first.
    pub fn iter(&self) -> core::slice::Iter<'_, Detection> {
        self.as_slice().iter()
    }

    /// Mutable access to the stored detections. Changing scores through
    /// this slice may break the ordering guarantee.
    pub fn as_mut_slice(&mut self) -> &mut [Detection] {
        &mut self.items[..self.len]
    }

    /// `true` if a detection with this score would be kept by
    /// [`Detections::insert_sorted`]. Lets callers skip expensive work early.
    #[inline]
    pub fn would_accept(&self, score: Fixed) -> bool {
        if N == 0 {
            false
        } else if self.len < N {
            true
        } else {
            score > self.items[N - 1].score
        }
    }

    /// Inserts a detection at its sorted position (stable for equal scores).
    ///
    /// Returns `true` if the detection was kept, `false` if the list was full
    /// and the detection was not better than the worst stored one.
    pub fn insert_sorted(&mut self, det: Detection) -> bool {
        let mut pos = self.len;
        let mut i = 0;
        while i < self.len {
            if self.items[i].score < det.score {
                pos = i;
                break;
            }
            i += 1;
        }
        if self.len == N {
            if pos >= N {
                return false;
            }
            let mut j = N - 1;
            while j > pos {
                self.items[j] = self.items[j - 1];
                j -= 1;
            }
            self.items[pos] = det;
            true
        } else {
            let mut j = self.len;
            while j > pos {
                self.items[j] = self.items[j - 1];
                j -= 1;
            }
            self.items[pos] = det;
            self.len += 1;
            true
        }
    }
}

impl<'a, const N: usize> IntoIterator for &'a Detections<N> {
    type Item = &'a Detection;
    type IntoIter = core::slice::Iter<'a, Detection>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(score: Fixed, class_id: u16) -> Detection {
        Detection {
            bbox: BBox::ZERO,
            score,
            class_id,
        }
    }

    #[test]
    fn stays_sorted_and_evicts_worst() {
        let mut l = Detections::<3>::new();
        assert!(l.insert_sorted(d(10, 0)));
        assert!(l.insert_sorted(d(30, 1)));
        assert!(l.insert_sorted(d(20, 2)));
        assert_eq!(l.len(), 3);
        assert!(!l.would_accept(10));
        assert!(!l.insert_sorted(d(5, 3)));
        assert!(l.insert_sorted(d(25, 4)));
        let scores: [Fixed; 3] = [
            l.as_slice()[0].score,
            l.as_slice()[1].score,
            l.as_slice()[2].score,
        ];
        assert_eq!(scores, [30, 25, 20]);
    }

    #[test]
    fn equal_scores_are_stable() {
        let mut l = Detections::<4>::new();
        l.insert_sorted(d(10, 1));
        l.insert_sorted(d(10, 2));
        assert_eq!(l.as_slice()[0].class_id, 1);
        assert_eq!(l.as_slice()[1].class_id, 2);
    }

    #[test]
    fn zero_capacity_is_safe() {
        let mut l = Detections::<0>::new();
        assert!(!l.would_accept(i32::MAX));
        assert!(!l.insert_sorted(d(1, 0)));
        assert!(l.is_empty());
    }

    #[test]
    fn percent() {
        assert_eq!(d(crate::fixed::from_percent(87), 0).score_percent(), 87);
        assert_eq!(d(i32::MAX, 0).score_percent(), 100);
        assert_eq!(d(-5, 0).score_percent(), 0);
    }
}
