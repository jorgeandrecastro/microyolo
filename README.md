# microyolo

[![CI](https://github.com/jorgeandrecastro/microyolo/actions/workflows/ci.yml/badge.svg)](https://github.com/jorgeandrecastro/microyolo/actions/workflows/ci.yml)
[![Crates.io](https://img.shields.io/crates/v/microyolo.svg)](https://crates.io/crates/microyolo)
[![Docs.rs](https://docs.rs/microyolo/badge.svg)](https://docs.rs/microyolo)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**YOLO-style bounding box decoding, scoring and NMS for microcontrollers.**

`microyolo` turns the raw (quantized) output tensor of a YOLO model into a
clean, sorted list of detections, using **integer arithmetic only**.

- `#![no_std]` — runs on bare metal
- **No allocator** — everything is stack / `static` memory with const-generic capacity
- **No FPU required** — Q16.16 fixed-point, integer sigmoid, division-free IoU test
- **No `unsafe`** (`#![forbid(unsafe_code)]`)
- Works directly on `i8` / `u8` / `i16` quantized tensors (TFLite Micro, ESP-DL, CMSIS-NN, ...)
- Supports YOLOv5 / v7 (objectness) and YOLOv8 / v11 (class-only) output layouts
- Zero dependencies

It is only the **post-processing** part. Running the neural network itself
is up to your inference engine (TFLite Micro, tract, ESP-DL, ...).

## Why?

Most YOLO post-processing code uses `f32`, `Vec` and `sort`. On a Cortex-M0+,
RP2040 or any core without an FPU, float math is emulated in software and
dominates the frame time, and heap allocation is often not an option.
`microyolo` keeps the whole pipeline in integers and only touches the few
boxes that survive the confidence threshold.

## Installation

```toml
[dependencies]
microyolo = "0.1"
```

Minimum supported Rust version: **1.95**.

## Usage

```rust
use microyolo::{decode, nms, DecodeConfig, Detections, Letterbox, NmsConfig, QuantParams};

// 1. Describe the model output (values come from your .tflite file).
//    Scale is converted once to Q16.16: 0.003921569 (= 1/255) -> 257.
let quant = QuantParams::from_ratio(1, 255, -128); // scale = 1/255, zero_point = -128
let cfg = DecodeConfig::yolov8(
    8400,   // number of candidate boxes
    80,     // number of classes
    640, 640, // model input size
    quant,
);

// 2. Run your inference engine, get `output: &[i8]` (shape [84, 8400]).
let output: &[i8] = &[]; // placeholder: your inference engine output
let mut dets = Detections::<32>::new(); // keeps the 32 best boxes

// 3. Decode + NMS. No allocation, no floats.
decode(&cfg, &output, &mut dets).unwrap();
nms(&mut dets, &NmsConfig::default());

// 4. Map back to the camera frame if you letterboxed the image.
let lb = Letterbox::new(320, 240, 640, 640).unwrap();
lb.unmap_all(&mut dets);

for d in &dets {
    // d.class_id, d.score_percent(), d.bbox.{x1,y1,x2,y2}
}
```

Run the host demo:

```sh
cargo run --example decode_demo
```

## Concepts

### Fixed-point

| Item | Type | Meaning |
|------|------|---------|
| Scores, thresholds, IoU | `i32` (`Fixed`) | Q16.16: `real = raw / 65536` |
| Quantization scale | `i32` | Q16.16 (`scale_q16 = round(scale * 65536)`) |
| Box coordinates | `i16` | integer pixels, `x2` / `y2` exclusive |

Helpers live in `microyolo::fixed` (`from_percent(25)`, `from_ratio`, `mul`,
`sigmoid`, ...).

### Output layouts

`DecodeConfig` has presets and public fields so you can adapt it to your export:

| Field | Options |
|-------|---------|
| `layout` | `BoxMajor` `[boxes][channels]` · `ChannelMajor` `[channels][boxes]` |
| `coord_format` | `CenterXywh` · `CornersXyxy` |
| `coord_scale` | `Normalized` (0..1) · `Pixels` |
| `score_mode` | `ClassOnly` (v8/v11) · `Objectness` (v5/v7) |
| `apply_sigmoid` | for models exported with raw logits |

Presets: `DecodeConfig::yolov8(..)` and `DecodeConfig::yolov5(..)`.

> The presets match the most common exports (Ultralytics TFLite for v8/v11,
> original `export.py` for v5). If your model differs, change the fields
> after creating the config.

### Speed tricks

- The best class per box is found with **raw integer comparisons**; dequantization
  and sigmoid are done once, for the winner only.
- Boxes below the threshold are rejected before any coordinate math.
- `Detections<N>` is an insertion-sorted, fixed-capacity list, so no separate
  sort step is needed and low-score boxes are evicted early.
- IoU comparison uses `inter << 16 > threshold * union`: **no division**.
- NMS runs in place in `O(kept * n)`.

## Cross-compiling

The crate has no dependencies and no `std`, so it builds for any target:

```sh
rustup target add thumbv6m-none-eabi
cargo build --release --lib --target thumbv6m-none-eabi
```

CI checks Cortex-M0/M0+, M3, M4F/M7 and RISC-V `imc` targets.

## Limitations

- Post-processing only; no model inference, no image resizing.
- Input sizes up to 32767 × 32767.
- Precision is limited by Q16.16 scales: very small tensor scales
  (below ~1e-4) lose resolution. Typical YOLO int8 scales (≈ 0.004 – 0.1)
  are fine.
- Segmentation masks, keypoints and rotated boxes (OBB) are not supported yet.

## Roadmap

- [ ] `defmt::Format` impls behind a feature
- [ ] Anchor-based decoding for YOLOv3/v4 style heads
- [ ] Batched / multi-head decoding helpers
- [ ] Optional soft-NMS

## Contributing

Pull requests are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.
