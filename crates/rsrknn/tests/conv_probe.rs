use rsrknn::half::from_f32;
use rsrknn::ops::conv::{conv2d_f16, Conv2dShape};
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

fn reference(s: &Conv2dShape, input: &[u16], weight: &[u16]) -> Vec<f32> {
    use rsrknn::half::to_f32;
    let out_h = s.out_h();
    let out_w = s.out_w();
    let mut out = vec![0f32; s.out_c * out_h * out_w];
    for oc in 0..s.out_c {
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut acc = 0f64;
                for ic in 0..s.in_c {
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
                            let iv = to_f32(input[(ic * s.in_h + (iy - s.pad_top)) * s.in_w + (ix - s.pad_left)]) as f64;
                            let wv = to_f32(weight[((oc * s.in_c + ic) * s.kh + ky) * s.kw + kx]) as f64;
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

#[test]
fn nhwc_grain_budget() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    for ic in [3usize, 4] {
        let s = Conv2dShape {
            stride_h: 2,
            stride_w: 2,
            pad_top: 1,
            pad_right: 1,
            pad_bottom: 1,
            pad_left: 1,
            ..Conv2dShape::valid(ic, 224, 224, 32, 3, 3)
        };
        let input = pseudo_random(s.in_c * s.in_h * s.in_w, 0x1111 + ic as u64);
        let weight = pseudo_random(s.weight_len(), 0x2222);
        match conv2d_f16(&dev, s, &input, &weight) {
            Ok(got) => {
                let want = reference(&s, &input, &weight);
                let mut maxd = 0f32;
                for (g, w) in got.iter().zip(want.iter()) {
                    maxd = maxd.max((g - w).abs());
                }
                println!("ic={ic}: max_diff={maxd}");
            }
            Err(e) => println!("ic={ic}: ERR {e}"),
        }
    }
}
