//! End-to-end test of the public API: decode -> NMS -> letterbox.

use microyolo::{
    decode, fixed, nms, BBox, DecodeConfig, Detections, Letterbox, NmsConfig, QuantParams,
};

#[test]
fn full_pipeline() {
    let quant = QuantParams::from_ratio(1, 255, -128);
    let cfg = DecodeConfig::yolov8(4, 2, 160, 160, quant);
    let raw = |n: i32| (n - 128) as i8;
    let mut t = [raw(0); 24]; // 6 channels x 4 boxes
    let mut set = |i: usize, v: [i32; 6]| {
        for (c, n) in v.iter().enumerate() {
            t[c * 4 + i] = raw(*n);
        }
    };
    set(0, [128, 128, 100, 100, 230, 10]);
    set(1, [130, 128, 100, 100, 200, 10]); // duplicate
    set(2, [50, 200, 60, 60, 20, 190]);
    set(3, [10, 10, 10, 10, 5, 5]); // below threshold

    let mut dets = Detections::<8>::new();
    decode(&cfg, &t, &mut dets).unwrap();
    assert_eq!(dets.len(), 3);
    nms(&mut dets, &NmsConfig::default());
    assert_eq!(dets.len(), 2);
    assert_eq!(dets.as_slice()[0].class_id, 0);
    assert_eq!(dets.as_slice()[1].class_id, 1);
    assert!(dets.as_slice()[0].score > dets.as_slice()[1].score);

    let lb = Letterbox::new(320, 240, 160, 160).unwrap();
    lb.unmap_all(&mut dets);
    for d in &dets {
        let b: BBox = d.bbox;
        assert!(b.x1 >= 0 && b.x2 <= 320 && b.y1 >= 0 && b.y2 <= 240);
        assert!(d.score >= fixed::from_percent(25));
    }
}

#[test]
fn capacity_limit_keeps_best() {
    let quant = QuantParams::from_ratio(1, 255, -128);
    let cfg = DecodeConfig::yolov8(5, 1, 100, 100, quant);
    let raw = |n: i32| (n - 128) as i8;
    let mut t = [raw(0); 25];
    for i in 0..5 {
        let vals = [128, 128, 20, 20, 100 + 30 * i as i32];
        for (c, n) in vals.iter().enumerate() {
            t[c * 5 + i] = raw(*n);
        }
    }
    let mut dets = Detections::<2>::new();
    decode(&cfg, &t, &mut dets).unwrap();
    assert_eq!(dets.len(), 2);
    assert!(dets.as_slice()[0].score > dets.as_slice()[1].score);
    assert_eq!(dets.as_slice()[0].score_percent(), 86); // n = 220 -> 0.8627
}
