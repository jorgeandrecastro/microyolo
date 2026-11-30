//! Decoding of raw YOLO output tensors into [`Detections`].
//!
//! Works directly on quantized `i8` / `u8` / `i16` output buffers, with
//! integer arithmetic only.

use crate::bbox::BBox;
use crate::detection::{Detection, Detections};
use crate::error::Error;
use crate::fixed::{self, Fixed};
use crate::quant::QuantParams;

/// A raw tensor element type accepted by [`decode`].
pub trait RawElem: Copy {
    /// Widens the element to `i32`.
    fn to_i32(self) -> i32;
}

impl RawElem for i8 {
    #[inline]
    fn to_i32(self) -> i32 {
        self as i32
    }
}
impl RawElem for u8 {
    #[inline]
    fn to_i32(self) -> i32 {
        self as i32
    }
}
impl RawElem for i16 {
    #[inline]
    fn to_i32(self) -> i32 {
        self as i32
    }
}

/// Memory layout of the output tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `[num_boxes][channels]`: all values of one box are contiguous
    /// (YOLOv5 style, e.g. `[1, 25200, 85]`).
    BoxMajor,
    /// `[channels][num_boxes]`: all boxes of one channel are contiguous
    /// (Ultralytics YOLOv8/11 style, e.g. `[1, 84, 8400]`).
    ChannelMajor,
}

/// Meaning of the first four values of each box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordFormat {
    /// `cx, cy, w, h` (YOLOv5/v8/v11 default).
    CenterXywh,
    /// `x1, y1, x2, y2`.
    CornersXyxy,
}

/// Unit of the box coordinates produced by the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoordScale {
    /// Coordinates are in `0.0..=1.0`, relative to the input size
    /// (typical for TFLite exports).
    Normalized,
    /// Coordinates are already in input-image pixels (typical for ONNX).
    Pixels,
}

/// How the confidence is stored in the tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreMode {
    /// `4 + num_classes` channels: class scores only (YOLOv8/v11).
    ClassOnly,
    /// `5 + num_classes` channels: objectness at channel 4, then class
    /// scores. Final score = objectness * class score (YOLOv5/v7).
    Objectness,
}

/// Everything [`decode`] needs to know about the model output.
///
/// Start from [`DecodeConfig::yolov8`] or [`DecodeConfig::yolov5`] and adjust
/// the public fields if your export differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeConfig {
    /// Number of candidate boxes (e.g. 8400 for YOLOv8 at 640x640).
    pub num_boxes: usize,
    /// Number of classes.
    pub num_classes: usize,
    /// Tensor layout.
    pub layout: Layout,
    /// Meaning of the four box values.
    pub coord_format: CoordFormat,
    /// Unit of the box values.
    pub coord_scale: CoordScale,
    /// Presence of an objectness channel.
    pub score_mode: ScoreMode,
    /// Model input width in pixels (boxes are clipped to it).
    pub input_width: u16,
    /// Model input height in pixels (boxes are clipped to it).
    pub input_height: u16,
    /// Minimum confidence to keep a box, Q16.16 (see
    /// [`fixed::from_percent`]).
    pub score_threshold: Fixed,
    /// Apply a sigmoid to class/objectness values. Needed only when the
    /// model was exported **without** its final sigmoid (raw logits).
    pub apply_sigmoid: bool,
    /// Quantization parameters of the output tensor.
    pub quant: QuantParams,
}

impl DecodeConfig {
    /// Preset for Ultralytics YOLOv8 / YOLO11 TFLite-style output
    /// `[1, 4 + classes, boxes]` with normalized `cx, cy, w, h`.
    /// Default threshold: 25 %.
    pub const fn yolov8(
        num_boxes: usize,
        num_classes: usize,
        input_width: u16,
        input_height: u16,
        quant: QuantParams,
    ) -> Self {
        DecodeConfig {
            num_boxes,
            num_classes,
            layout: Layout::ChannelMajor,
            coord_format: CoordFormat::CenterXywh,
            coord_scale: CoordScale::Normalized,
            score_mode: ScoreMode::ClassOnly,
            input_width,
            input_height,
            score_threshold: fixed::from_percent(25),
            apply_sigmoid: false,
            quant,
        }
    }

    /// Preset for YOLOv5 / YOLOv7 style output `[1, boxes, 5 + classes]`
    /// with pixel `cx, cy, w, h` and an objectness channel.
    /// Default threshold: 25 %.
    pub const fn yolov5(
        num_boxes: usize,
        num_classes: usize,
        input_width: u16,
        input_height: u16,
        quant: QuantParams,
    ) -> Self {
        DecodeConfig {
            num_boxes,
            num_classes,
            layout: Layout::BoxMajor,
            coord_format: CoordFormat::CenterXywh,
            coord_scale: CoordScale::Pixels,
            score_mode: ScoreMode::Objectness,
            input_width,
            input_height,
            score_threshold: fixed::from_percent(25),
            apply_sigmoid: false,
            quant,
        }
    }

    /// Number of values per box (4 coordinates [+ objectness] + classes).
    pub const fn channels(&self) -> usize {
        4 + match self.score_mode {
            ScoreMode::ClassOnly => 0,
            ScoreMode::Objectness => 1,
        } + self.num_classes
    }

    /// Number of tensor elements the configuration expects.
    pub const fn expected_len(&self) -> usize {
        self.num_boxes * self.channels()
    }

    fn validate(&self) -> Result<(), Error> {
        if self.num_boxes == 0 {
            return Err(Error::InvalidConfig("num_boxes must be > 0"));
        }
        if self.num_classes == 0 || self.num_classes > u16::MAX as usize {
            return Err(Error::InvalidConfig("num_classes must be in 1..=65535"));
        }
        if self.input_width == 0 || self.input_height == 0 {
            return Err(Error::InvalidConfig("input size must be > 0"));
        }
        if self.input_width > i16::MAX as u16 || self.input_height > i16::MAX as u16 {
            return Err(Error::InvalidConfig("input size must be <= 32767"));
        }
        if self.quant.scale_q16 <= 0 {
            return Err(Error::InvalidConfig("quantization scale must be > 0"));
        }
        Ok(())
    }
}

/// Decodes a raw output tensor into `out`.
///
/// For every candidate box the best class is found with plain integer
/// comparisons; only boxes above the threshold are dequantized and converted
/// to pixel coordinates. `out` keeps the best `N` detections sorted by
/// descending score. Call [`nms`](crate::nms::nms) afterwards to remove
/// duplicates.
///
/// `out` is **not** cleared first, so you can decode several tensors
/// (multi-head models) into the same list.
pub fn decode<T: RawElem, const N: usize>(
    cfg: &DecodeConfig,
    data: &[T],
    out: &mut Detections<N>,
) -> Result<(), Error> {
    cfg.validate()?;
    let needed = cfg.expected_len();
    if data.len() < needed {
        return Err(Error::BufferTooSmall {
            needed,
            got: data.len(),
        });
    }

    let channels = cfg.channels();
    let has_obj = cfg.score_mode == ScoreMode::Objectness;
    let cls_off = if has_obj { 5 } else { 4 };
    let q = cfg.quant;
    let thr = cfg.score_threshold;
    let w = cfg.input_width as i16;
    let h = cfg.input_height as i16;

    let idx = |i: usize, c: usize| match cfg.layout {
        Layout::BoxMajor => i * channels + c,
        Layout::ChannelMajor => c * cfg.num_boxes + i,
    };
    let act = |v: Fixed| {
        if cfg.apply_sigmoid {
            fixed::sigmoid(v)
        } else {
            v
        }
    };

    for i in 0..cfg.num_boxes {
        // 1. Objectness (cheap early reject: final score <= objectness).
        let mut obj = fixed::ONE;
        if has_obj {
            obj = act(q.dequantize(data[idx(i, 4)].to_i32()));
            if obj < thr {
                continue;
            }
        }

        // 2. Best class using raw integers only (dequantization and sigmoid
        //    are monotonic, so the argmax is unchanged).
        let mut best_c = 0usize;
        let mut best_raw = data[idx(i, cls_off)].to_i32();
        for c in 1..cfg.num_classes {
            let r = data[idx(i, cls_off + c)].to_i32();
            if r > best_raw {
                best_raw = r;
                best_c = c;
            }
        }
        let mut score = act(q.dequantize(best_raw));
        if has_obj {
            score = fixed::mul(score, obj);
        }
        if score < thr || !out.would_accept(score) {
            continue;
        }

        // 3. Box -> pixel coordinates (Q16.16 in i64, no overflow possible).
        let v = |c: usize| q.dequantize(data[idx(i, c)].to_i32()) as i64;
        let (sx, sy) = match cfg.coord_scale {
            CoordScale::Normalized => (w as i64, h as i64),
            CoordScale::Pixels => (1, 1),
        };
        let (a, b, c, d) = (v(0) * sx, v(1) * sy, v(2) * sx, v(3) * sy);
        let (x1, y1, x2, y2) = match cfg.coord_format {
            CoordFormat::CenterXywh => (a - (c >> 1), b - (d >> 1), a + (c >> 1), b + (d >> 1)),
            CoordFormat::CornersXyxy => (a, b, c, d),
        };
        let bbox = BBox::from_corners(
            fixed::round_to_i16(x1),
            fixed::round_to_i16(y1),
            fixed::round_to_i16(x2),
            fixed::round_to_i16(y2),
        )
        .clamp(w, h);
        if bbox.is_empty() {
            continue;
        }

        out.insert_sorted(Detection {
            bbox,
            score,
            class_id: best_c as u16,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// int8 tensor with scale 1/255 and zero point -128: raw = n - 128.
    fn raw(n: i32) -> i8 {
        (n - 128) as i8
    }

    fn q() -> QuantParams {
        QuantParams::from_ratio(1, 255, -128)
    }

    #[test]
    fn decodes_channel_major_v8() {
        // 3 boxes, 2 classes -> 6 channels, channel-major.
        let mut t = [raw(0); 18];
        let set = |t: &mut [i8; 18], i: usize, vals: [i32; 6]| {
            for (c, n) in vals.iter().enumerate() {
                t[c * 3 + i] = raw(*n);
            }
        };
        // box 0: center (0.5, 0.5) size (0.2, 0.4), class 0 at ~0.90
        set(&mut t, 0, [128, 128, 51, 102, 230, 26]);
        // box 1: same geometry, class 1 at ~0.70
        set(&mut t, 1, [128, 128, 51, 102, 26, 179]);
        // box 2: below threshold
        set(&mut t, 2, [10, 10, 10, 10, 20, 20]);

        let cfg = DecodeConfig::yolov8(3, 2, 100, 100, q());
        let mut out = Detections::<8>::new();
        decode(&cfg, &t, &mut out).unwrap();

        assert_eq!(out.len(), 2);
        let best = out.as_slice()[0];
        assert_eq!(best.class_id, 0);
        assert_eq!(
            best.bbox,
            BBox {
                x1: 40,
                y1: 30,
                x2: 60,
                y2: 70
            }
        );
        assert!(best.score_percent() >= 89 && best.score_percent() <= 91);
        assert_eq!(out.as_slice()[1].class_id, 1);
    }

    #[test]
    fn decodes_box_major_v5_with_objectness() {
        // 2 boxes, 1 class -> 6 channels, box-major, with objectness.
        // u8 tensor, scale 1/100, zero point 0.
        let quant = QuantParams::from_ratio(1, 100, 0);
        let mut t = [0u8; 12];
        // box 0: cx = cy = 1.0, w = h = 0.4, objectness 0.8, class 0.5 -> 0.4
        t[..6].copy_from_slice(&[100, 100, 40, 40, 80, 50]);
        // box 1: obj = 0.1 -> early reject
        t[6..].copy_from_slice(&[100, 100, 40, 40, 10, 99]);
        let mut cfg = DecodeConfig::yolov5(2, 1, 200, 200, quant);
        // Coordinates are normalized (0..1) in this synthetic tensor.
        cfg.coord_scale = CoordScale::Normalized;
        let mut out = Detections::<4>::new();
        decode(&cfg, &t, &mut out).unwrap();
        assert_eq!(out.len(), 1);
        let d = out.as_slice()[0];
        // cx = cy = 1.0 * 200 = 200 (clipped), w = h = 0.4 * 200 = 80
        assert_eq!(
            d.bbox,
            BBox {
                x1: 160,
                y1: 160,
                x2: 200,
                y2: 200
            }
        );
        assert_eq!(d.score_percent(), 40);
    }

    #[test]
    fn rejects_bad_input() {
        let cfg = DecodeConfig::yolov8(10, 2, 64, 64, q());
        let mut out = Detections::<4>::new();
        assert_eq!(
            decode(&cfg, &[0i8; 5], &mut out),
            Err(Error::BufferTooSmall { needed: 60, got: 5 })
        );
        let mut bad = cfg;
        bad.num_classes = 0;
        assert!(matches!(
            decode(&bad, &[0i8; 60], &mut out),
            Err(Error::InvalidConfig(_))
        ));
    }

    #[test]
    fn sigmoid_logits_path() {
        // One box, one class, logit +4 -> sigmoid ~0.98. scale 1/16, zp 0.
        let quant = QuantParams::from_ratio(1, 16, 0);
        let mut cfg = DecodeConfig::yolov8(1, 1, 100, 100, quant);
        cfg.apply_sigmoid = true;
        cfg.coord_format = CoordFormat::CornersXyxy;
        cfg.coord_scale = CoordScale::Pixels;
        // raw coords are logits too in this synthetic test, but they are only
        // scaled: 160/16 = 10 px, 480/16 = 30 px (i16 tensor needed).
        let t = [160i16, 160, 480, 480, 64];
        let mut out = Detections::<2>::new();
        decode(&cfg, &t, &mut out).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out.as_slice()[0].bbox,
            BBox {
                x1: 10,
                y1: 10,
                x2: 30,
                y2: 30
            }
        );
        assert!(out.as_slice()[0].score_percent() >= 95);
    }
}
