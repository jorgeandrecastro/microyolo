//! # microyolo
//!
//! YOLO-style bounding box decoding, scoring and non-maximum suppression for
//! microcontrollers.
//!
//! * `#![no_std]`, no `alloc`, no `unsafe`
//! * **No FPU needed**: everything is integer / Q16.16 fixed-point
//! * Works directly on quantized `i8` / `u8` / `i16` output tensors
//! * Fixed-capacity, always-sorted [`Detections`] list (lives on the stack)
//! * Division-free IoU test, in-place NMS, letterbox un-mapping
//!
//! ## Quick example
//!
//! ```
//! use microyolo::{
//!     decode, fixed, nms, Detections, DecodeConfig, NmsConfig, QuantParams,
//! };
//!
//! // Output tensor of an int8 YOLOv8 model: [4 + classes][boxes].
//! // Scale 1/255, zero point -128 (typical TFLite values).
//! let quant = QuantParams::from_ratio(1, 255, -128);
//! let cfg = DecodeConfig::yolov8(2, 1, 128, 128, quant);
//!
//! let mut tensor = [-128i8; 10]; // 5 channels x 2 boxes, all "zero"
//! // box 0: cx=0.5 cy=0.5 w=0.5 h=0.5 score=0.9
//! for (c, n) in [128, 128, 128, 128, 230].iter().enumerate() {
//!     tensor[c * 2] = (*n - 128) as i8;
//! }
//!
//! let mut dets = Detections::<16>::new();
//! decode(&cfg, &tensor, &mut dets).unwrap();
//! nms(&mut dets, &NmsConfig::default());
//!
//! assert_eq!(dets.len(), 1);
//! let d = dets.as_slice()[0];
//! assert_eq!(d.class_id, 0);
//! assert_eq!((d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2), (32, 32, 96, 96));
//! assert!(d.score >= fixed::from_percent(85));
//! ```
//!
//! ## Precision notes
//!
//! Scales are stored in Q16.16 ([`QuantParams`]); scores are Q16.16
//! ([`fixed::Fixed`]); boxes are `i16` pixels. Input images up to
//! 32767 x 32767 are supported.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bbox;
pub mod decode;
pub mod detection;
pub mod error;
pub mod fixed;
pub mod letterbox;
pub mod nms;
pub mod quant;

pub use bbox::BBox;
pub use decode::{decode, CoordFormat, CoordScale, DecodeConfig, Layout, RawElem, ScoreMode};
pub use detection::{Detection, Detections};
pub use error::Error;
pub use fixed::Fixed;
pub use letterbox::Letterbox;
pub use nms::{nms, NmsConfig};
pub use quant::QuantParams;
