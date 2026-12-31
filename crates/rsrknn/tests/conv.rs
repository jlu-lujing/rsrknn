use rsrknn::half::{from_f32, to_f32};
use rsrknn::ops::conv::{conv2d_f16, Conv2dShape};
use rsrknn::Device;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn h(x: f32) -> u16 {
    from_f32(x)
}

fn pseudo_random(len: usize, seed: u64) -> Vec<u16> {
    const VALS: [f32; 7] = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0];
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push(h(VALS[(s % 7) as usize]));
    }
    out
}

fn reference(s: &Conv2dShape, input: &[u16], weight: &[u16]) -> Vec<f32> {
    let out_h = s.out_h();
    let out_w = s.out_w();
    let in_per_group = s.in_c / s.groups;
    let out_per_group = s.out_c / s.groups;
    let mut out = vec![0f32; s.out_c * out_h * out_w];
    for oc in 0..s.out_c {
        let g = oc / out_per_group;
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut acc = 0f64;
                for ic in 0..in_per_group {
                    let ic_full = g * in_per_group + ic;
                    for ky in 0..s.kh {
                        let iy = oy * s.stride_h + ky;
                        if iy < s.pad_top || iy >= s.pad_top + s.in_h {
                            continue;
                        }
                        for kx in 0..s.kw {
                            let ix = ox * s.stride_w + kx;
                            if ix < s.pad_left || ix >= s.pad_left + s.in_w {
                                continue;
                            }
                            let iv = to_f32(
                                input[(ic_full * s.in_h + (iy - s.pad_top)) * s.in_w
                                    + (ix - s.pad_left)],
                            ) as f64;
                            let wv = to_f32(
                                weight[((oc * in_per_group + ic) * s.kh + ky) * s.kw + kx],
                            ) as f64;
                            acc += iv * wv;
                        }
                    }
                }
                out[(oc * out_h + oy) * out_w + ox] = acc as f32;
            }
        }
    }
    out
}

fn check(dev: &Device, s: Conv2dShape, atol: f32) {
    let input = pseudo_random(s.in_c * s.in_h * s.in_w, 0x1234_5678 + s.in_c as u64);
    let weight = pseudo_random(s.weight_len(), 0x9e37_79b9 + s.out_c as u64);
    let got = conv2d_f16(dev, s, &input, &weight).expect("conv2d_f16");
    let want = reference(&s, &input, &weight);
    let mut max_diff = 0f32;
    for (g, w) in got.iter().zip(want.iter()) {
        max_diff = max_diff.max((g - w).abs());
    }
    println!(
        "conv in={}x{}x{} oc={} k={}x{}: max_diff={max_diff} got[..4]={:?} want[..4]={:?}",
        s.in_c,
        s.in_h,
        s.in_w,
        s.out_c,
        s.kh,
        s.kw,
        &got[..4.min(got.len())],
        &want[..4.min(want.len())]
    );
    if max_diff > atol {
        let out_h = s.out_h();
        let out_w = s.out_w();
        let mut per_ch = vec![0usize; s.out_c];
        let mut first_bad = Vec::new();
        for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            if (g - w).abs() > atol {
                let c = idx / (out_h * out_w);
                per_ch[c] += 1;
                if first_bad.len() < 12 {
                    let rem = idx % (out_h * out_w);
                    first_bad.push((c, rem / out_w, rem % out_w, *g, *w));
                }
            }
        }
        println!("  out_h={out_h} out_w={out_w} per_ch_bad={per_ch:?} first_bad={first_bad:?}");
        panic!("conv {:?}: max_diff={max_diff} > atol={atol}", s);
    }
}

#[test]
fn conv_1x1_fp32_out() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    check(
        &dev,
        Conv2dShape::valid(16, 8, 8, 16, 1, 1),
        0.05,
    );
    check(
        &dev,
        Conv2dShape::valid(64, 8, 8, 32, 1, 1),
        0.05,
    );
}

#[test]
fn conv_3x3_fp16_out() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    check(
        &dev,
        Conv2dShape::valid(32, 14, 14, 16, 3, 3),
        0.3,
    );
    check(
        &dev,
        Conv2dShape::valid(16, 8, 8, 32, 3, 3),
        0.3,
    );
}

#[test]
fn conv_more_shapes() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    // 48 output channels -> three 16-channel tiles
    check(
        &dev,
        Conv2dShape::valid(32, 14, 14, 48, 3, 3),
        0.5,
    );
    // larger kernels / non-square kernels
    check(
        &dev,
        Conv2dShape::valid(16, 10, 10, 16, 5, 5),
        0.5,
    );
    check(
        &dev,
        Conv2dShape::valid(16, 10, 12, 16, 3, 5),
        0.5,
    );
    // 1x1 with 64 input channels and 16 output channels
    check(
        &dev,
        Conv2dShape::valid(64, 8, 8, 16, 1, 1),
        0.05,
    );
}

#[test]
fn conv_nhwc_small_channels() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    check(
        &dev,
        Conv2dShape::valid(4, 8, 8, 16, 3, 3),
        0.3,
    );
}

fn check_shape(dev: &Device, s: Conv2dShape, atol: f32) {
    check(dev, s, atol);
}

#[test]
fn conv_stride_and_padding() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    // stride 2, same padding 3x3 (MobileNet style)
    check_shape(
        &dev,
        Conv2dShape { stride_h: 2, stride_w: 2, pad_top: 1, pad_right: 1, pad_bottom: 1, pad_left: 1,
                      ..Conv2dShape::valid(32, 14, 14, 16, 3, 3) },
        0.5,
    );
    check_shape(
        &dev,
        Conv2dShape { pad_top: 1, pad_right: 1, pad_bottom: 1, pad_left: 1,
                      ..Conv2dShape::valid(16, 8, 8, 16, 3, 3) },
        0.5,
    );
    // asymmetric padding
    check_shape(
        &dev,
        Conv2dShape { pad_top: 2, pad_right: 1, pad_bottom: 0, pad_left: 1, stride_h: 2, stride_w: 1,
                      ..Conv2dShape::valid(32, 10, 9, 16, 5, 3) },
        0.8,
    );
}

#[test]
fn conv_depthwise() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    // depthwise 3x3 stride 1 same padding, 32 channels
    let s = Conv2dShape {
        groups: 32,
        pad_top: 1, pad_right: 1, pad_bottom: 1, pad_left: 1,
        ..Conv2dShape::valid(32, 14, 14, 32, 3, 3)
    };
    check(&dev, s, 0.5);
    // depthwise stride 2
    let s2 = Conv2dShape {
        groups: 32,
        stride_h: 2, stride_w: 2,
        pad_top: 1, pad_right: 1, pad_bottom: 1, pad_left: 1,
        ..Conv2dShape::valid(32, 14, 14, 32, 3, 3)
    };
    check(&dev, s2, 0.5);
    // depthwise 5x5
    let s3 = Conv2dShape {
        groups: 16,
        pad_top: 2, pad_right: 2, pad_bottom: 2, pad_left: 2,
        ..Conv2dShape::valid(16, 10, 10, 16, 5, 5)
    };
    check(&dev, s3, 0.5);
}

#[test]
fn conv_big_shapes() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    let mk = |ic, ih, iw, oc, k, st, p| Conv2dShape { stride_h: st, stride_w: st, pad_top: p, pad_left: p, pad_bottom: p, pad_right: p, ..Conv2dShape::valid(ic, ih, iw, oc, k, k) };
    check(&dev, mk(4, 224, 224, 32, 3, 2, 1), 0.5);
    check(&dev, mk(8, 224, 224, 32, 3, 2, 1), 0.5);
    check(&dev, mk(3, 112, 112, 32, 3, 1, 1), 0.5);
    check(&dev, mk(3, 64, 64, 32, 3, 1, 1), 0.5);
    check(&dev, mk(3, 224, 224, 32, 3, 2, 1), 0.5);
}

#[test]
fn conv_tiny_shapes() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    // Non-spatial 1x1 convs with fewer than four rows/cols exercise the
    // negative (28-bit two's complement) CNA surface stride below 4 rows.
    for h in 1..=4usize {
        for w in 1..=4usize {
            check(&dev, Conv2dShape::valid(32, h, w, 32, 1, 1), 0.05);
        }
    }
    // Tiny spatial 3x3 padded shapes as well.
    let mut s = Conv2dShape::valid(32, 3, 3, 32, 3, 3);
    s.pad_top = 1;
    s.pad_left = 1;
    s.pad_bottom = 1;
    s.pad_right = 1;
    check(&dev, s, 0.3);
}
