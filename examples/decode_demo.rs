//! Host-side demo: decode a tiny synthetic int8 YOLOv8-style tensor.
//!
//! Run with `cargo run --example decode_demo`.

use microyolo::{decode, fixed, nms, DecodeConfig, Detections, Letterbox, NmsConfig, QuantParams};

fn main() {
    // Model: 160x160 input, 2 classes, 3 candidate boxes.
    // Output tensor layout (YOLOv8): [4 + 2 channels][3 boxes], int8,
    // scale = 1/255, zero_point = -128.
    let quant = QuantParams::from_ratio(1, 255, -128);
    let cfg = DecodeConfig::yolov8(3, 2, 160, 160, quant);

    // raw = n - 128 where n in 0..=255 maps to 0.0..=1.0
    let raw = |n: i32| (n - 128) as i8;
    let mut tensor = [raw(0); 18];
    let mut set = |i: usize, vals: [i32; 6]| {
        for (c, n) in vals.iter().enumerate() {
            tensor[c * 3 + i] = raw(*n);
        }
    };
    set(0, [128, 128, 100, 100, 230, 10]); // strong class-0 detection
    set(1, [130, 128, 100, 100, 200, 10]); // duplicate of the first one
    set(2, [50, 200, 60, 60, 20, 190]); //   class-1 detection

    let mut dets = Detections::<16>::new();
    decode(&cfg, &tensor, &mut dets).expect("valid tensor");
    println!("before NMS: {} detections", dets.len());

    nms(&mut dets, &NmsConfig::default());
    println!("after  NMS: {} detections", dets.len());

    // Suppose the camera frame was 320x240 and letterboxed into 160x160.
    let lb = Letterbox::new(320, 240, 160, 160).expect("valid sizes");
    lb.unmap_all(&mut dets);

    for d in &dets {
        println!(
            "class {} score {:>3}% box ({}, {}) - ({}, {})",
            d.class_id,
            d.score_percent(),
            d.bbox.x1,
            d.bbox.y1,
            d.bbox.x2,
            d.bbox.y2
        );
    }
    assert!(dets.iter().all(|d| d.score >= fixed::from_percent(25)));
}
