//! Non-maximum suppression, in place, without allocation or division.

use crate::detection::Detections;
use crate::fixed::{self, Fixed};

/// Parameters of [`nms`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NmsConfig {
    /// A box is suppressed when its IoU with a better box is **greater**
    /// than this value (Q16.16). Typical value: 45 %.
    pub iou_threshold: Fixed,
    /// If `true`, boxes only suppress boxes of the same class.
    pub class_aware: bool,
}

impl NmsConfig {
    /// 45 % IoU threshold, class-aware.
    pub const DEFAULT: NmsConfig = NmsConfig {
        iou_threshold: fixed::from_percent(45),
        class_aware: true,
    };
}

impl Default for NmsConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Greedy non-maximum suppression.
///
/// `dets` is already sorted by descending score (guaranteed by
/// [`Detections`]), so a single in-place pass is enough:
/// `O(kept * len)` integer comparisons, no extra memory.
pub fn nms<const N: usize>(dets: &mut Detections<N>, cfg: &NmsConfig) {
    let len = dets.len;
    let mut kept = 0usize;
    for i in 0..len {
        let cand = dets.items[i];
        let mut suppressed = false;
        for k in 0..kept {
            let best = &dets.items[k];
            if (!cfg.class_aware || best.class_id == cand.class_id)
                && best.bbox.iou_gt(&cand.bbox, cfg.iou_threshold)
            {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            dets.items[kept] = cand;
            kept += 1;
        }
    }
    dets.len = kept;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbox::BBox;
    use crate::detection::Detection;
    use crate::fixed::from_percent;

    fn det(x: i16, score: u8, class_id: u16) -> Detection {
        Detection {
            bbox: BBox::from_xywh(x, 0, 10, 10),
            score: from_percent(score),
            class_id,
        }
    }

    #[test]
    fn removes_overlapping_same_class() {
        let mut l = Detections::<8>::new();
        l.insert_sorted(det(0, 90, 0));
        l.insert_sorted(det(1, 80, 0)); // IoU ~0.82 with the first
        l.insert_sorted(det(50, 70, 0)); // far away
        nms(&mut l, &NmsConfig::DEFAULT);
        assert_eq!(l.len(), 2);
        assert_eq!(l.as_slice()[0].score_percent(), 90);
        assert_eq!(l.as_slice()[1].score_percent(), 70);
    }

    #[test]
    fn class_aware_keeps_other_classes() {
        let mut l = Detections::<8>::new();
        l.insert_sorted(det(0, 90, 0));
        l.insert_sorted(det(1, 80, 1));
        let mut a = l.clone();
        nms(&mut l, &NmsConfig::DEFAULT);
        assert_eq!(l.len(), 2);
        nms(
            &mut a,
            &NmsConfig {
                class_aware: false,
                ..NmsConfig::DEFAULT
            },
        );
        assert_eq!(a.len(), 1);
    }

    #[test]
    fn empty_list_is_fine() {
        let mut l = Detections::<4>::new();
        nms(&mut l, &NmsConfig::default());
        assert!(l.is_empty());
    }
}
