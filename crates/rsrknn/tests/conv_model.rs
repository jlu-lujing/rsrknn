use rsrknn::half::{from_f32, to_f32};
use rsrknn::ops::conv::{conv2d_f16, Conv2dShape, ConvModel};
use rsrknn::Device;

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn pseudo_random(len: usize, seed: u64) -> Vec<u16> {
    const VALS: [f32; 7] = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0];
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push(from_f32(VALS[(s % 7) as usize]));
    }
    out
}

fn check_shape(dev: &Device, s: Conv2dShape) {
    let input16 = pseudo_random(s.in_c * s.in_h * s.in_w, 0x1234 + s.in_c as u64);
    let weight = pseudo_random(s.weight_len(), 0x9e37 + s.out_c as u64);
    let want = conv2d_f16(dev, s, &input16, &weight).expect("conv2d_f16");
    let input32: Vec<f32> = input16.iter().map(|&x| to_f32(x)).collect();
    let mut m = ConvModel::new(dev, s, &weight).expect("ConvModel::new");
    m.fill_from_nchw_f32(&input32, s.in_h, s.in_w, None).expect("fill");
    m.submit(dev).expect("submit");
    let got = m.read_out_f32();
    let mut maxd = 0f32;
    for (g, w) in got.iter().zip(want.iter()) {
        maxd = maxd.max((g - w).abs());
    }
    println!(
        "ConvModel {:?} {:?}: max_diff={maxd}",
        (s.in_c, s.in_h, s.in_w, s.out_c, s.kh, s.kw, s.stride_h, s.groups, s.pad_top),
        (s.out_h(), s.out_w())
    );
    assert!(maxd <= 0.01, "ConvModel mismatch max_diff={maxd}");
}

#[test]
fn conv_model_matches() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    check_shape(&dev, Conv2dShape::valid(16, 8, 8, 16, 1, 1));
    check_shape(&dev, Conv2dShape::valid(64, 8, 8, 32, 1, 1));
    check_shape(&dev, Conv2dShape::valid(32, 14, 14, 16, 3, 3));
    check_shape(&dev, Conv2dShape::valid(16, 8, 8, 32, 3, 3));
    check_shape(&dev, Conv2dShape::valid(32, 14, 14, 48, 3, 3));
    check_shape(
        &dev,
        Conv2dShape {
            groups: 32,
            pad_top: 1,
            pad_left: 1,
            pad_right: 1,
            pad_bottom: 1,
            ..Conv2dShape::valid(32, 14, 14, 32, 3, 3)
        },
    );
    check_shape(
        &dev,
        Conv2dShape {
            stride_h: 2,
            stride_w: 2,
            pad_top: 1,
            pad_left: 1,
            pad_right: 1,
            pad_bottom: 1,
            ..Conv2dShape::valid(3, 224, 224, 32, 3, 3)
        },
    );
    check_shape(
        &dev,
        Conv2dShape {
            groups: 144,
            stride_h: 2,
            stride_w: 2,
            pad_top: 1,
            pad_left: 1,
            pad_right: 1,
            pad_bottom: 1,
            ..Conv2dShape::valid(144, 56, 56, 144, 3, 3)
        },
    );
}
