# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-30

### Added
- Initial release.
- `no_std`, no-alloc, no-`unsafe`, FPU-free YOLO output decoding.
- Q16.16 fixed-point helpers and a PLAN-style integer sigmoid.
- Integer affine dequantization (`i8`, `u8`, `i16` tensors).
- `DecodeConfig` presets for YOLOv8/YOLO11 and YOLOv5/v7 style outputs,
  box-major and channel-major layouts, objectness or class-only scores.
- Fixed-capacity, always-sorted `Detections<N>` container.
- Division-free IoU test and in-place greedy NMS (class-aware or not).
- `Letterbox` helper to map boxes back to the original image.
