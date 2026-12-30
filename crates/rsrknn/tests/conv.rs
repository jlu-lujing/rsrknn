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
    let out_h = s.in_h - s.kh + 1;
    let out_w = s.in_w - s.kw + 1;
    let mut out = vec![0f32; s.out_c * out_h * out_w];
    for oc in 0..s.out_c {
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut acc = 0f64;
                for ic in 0..s.in_c {
                    for ky in 0..s.kh {
                        for kx in 0..s.kw {
                            let iv = to_f32(input[(ic * s.in_h + oy + ky) * s.in_w + ox + kx]) as f64;
                            let wv = to_f32(
                                weight[((oc * s.in_c + ic) * s.kh + ky) * s.kw + kx],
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
    let weight = pseudo_random(s.out_c * s.in_c * s.kh * s.kw, 0x9e37_79b9 + s.out_c as u64);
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
        let out_h = s.in_h - s.kh + 1;
        let out_w = s.in_w - s.kw + 1;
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
        Conv2dShape {
            in_c: 16,
            in_h: 8,
            in_w: 8,
            out_c: 16,
            kh: 1,
            kw: 1,
        },
        0.05,
    );
    check(
        &dev,
        Conv2dShape {
            in_c: 64,
            in_h: 8,
            in_w: 8,
            out_c: 32,
            kh: 1,
            kw: 1,
        },
        0.05,
    );
}

#[test]
fn conv_3x3_fp16_out() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    check(
        &dev,
        Conv2dShape {
            in_c: 32,
            in_h: 14,
            in_w: 14,
            out_c: 16,
            kh: 3,
            kw: 3,
        },
        0.3,
    );
    check(
        &dev,
        Conv2dShape {
            in_c: 16,
            in_h: 8,
            in_w: 8,
            out_c: 32,
            kh: 3,
            kw: 3,
        },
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
        Conv2dShape { in_c: 32, in_h: 14, in_w: 14, out_c: 48, kh: 3, kw: 3 },
        0.5,
    );
    // larger kernels / non-square kernels
    check(
        &dev,
        Conv2dShape { in_c: 16, in_h: 10, in_w: 10, out_c: 16, kh: 5, kw: 5 },
        0.5,
    );
    check(
        &dev,
        Conv2dShape { in_c: 16, in_h: 10, in_w: 12, out_c: 16, kh: 3, kw: 5 },
        0.5,
    );
    // 1x1 with 64 input channels and 16 output channels
    check(
        &dev,
        Conv2dShape { in_c: 64, in_h: 8, in_w: 8, out_c: 16, kh: 1, kw: 1 },
        0.05,
    );
}

#[test]
fn conv_nhwc_small_channels() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    check(
        &dev,
        Conv2dShape {
            in_c: 4,
            in_h: 8,
            in_w: 8,
            out_c: 16,
            kh: 3,
            kw: 3,
        },
        0.3,
    );
}
