//! Tests for the DPU epilogue fusion (BS ALU bias via DPU RDMA + BN ReLU/RELUX).

use rsrknn::half::from_f32;
use rsrknn::ops::conv::{conv2d_f16, Conv2dShape, ConvModel};
use rsrknn::Device;

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn pr(len: usize, seed: u64) -> Vec<u16> {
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

fn mk_pad(ic: usize, ih: usize, iw: usize, oc: usize, k: usize, pad: usize) -> Conv2dShape {
    Conv2dShape {
        pad_top: pad,
        pad_left: pad,
        pad_bottom: pad,
        pad_right: pad,
        ..Conv2dShape::valid(ic, ih, iw, oc, k, k)
    }
}

/// Run a ConvModel with DPU bias (+ optional relu6) and compare against the
/// generic conv2d_f16 reference with CPU bias/clamp.
fn check(dev: &Device, s: Conv2dShape, relux: Option<f32>, name: &str) -> Vec<f32> {
    let ih = s.in_h;
    let iw = s.in_w;
    let mut input32 = vec![0f32; s.in_c * ih * iw];
    for (i, v) in input32.iter_mut().enumerate() {
        *v = ((i % 17) as f32 - 8.0) * 0.35;
    }
    let input16: Vec<u16> = input32.iter().map(|&x| from_f32(x)).collect();
    let weight = pr(s.weight_len(), 0x1234);
    let bias: Vec<f32> = (0..s.out_c).map(|i| (i as f32 - 16.0) * 0.1).collect();
    let base = conv2d_f16(dev, s, &input16, &weight).unwrap();
    let oh = s.out_h();
    let ow = s.out_w();
    let mut want = base.clone();
    for c in 0..s.out_c {
        for i in 0..oh * ow {
            let v = want[c * oh * ow + i] + bias[c];
            want[c * oh * ow + i] = match relux {
                Some(hi) => v.clamp(0.0, hi),
                None => v,
            };
        }
    }
    let mut m = ConvModel::new_fused(dev, s, &weight, Some(&bias), relux).unwrap();
    m.fill_from_nchw_f32(&input32, ih, iw, None).unwrap();
    m.submit(dev).unwrap();
    let got = m.read_out_f32();
    let mut maxd = 0f32;
    for (a, b) in got.iter().zip(want.iter()) {
        maxd = maxd.max((a - b).abs());
    }
    eprintln!("{name}: max_diff={maxd}");
    assert!(maxd < 0.02, "{name} failed: max_diff {maxd}");
    got
}

#[test]
fn dpu_epilogue_matrix() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    // 1x1 pointwise (various channel counts, bias-only and relu6)
    check(&dev, mk_pad(32, 14, 14, 32, 1, 0), Some(6.0), "pw32");
    check(&dev, mk_pad(32, 14, 14, 32, 1, 0), None, "pw32-norelu");
    check(&dev, mk_pad(16, 14, 14, 24, 1, 0), Some(6.0), "pw16-24");
    check(&dev, mk_pad(24, 14, 14, 16, 1, 0), None, "pw24-16");
    check(&dev, mk_pad(64, 7, 7, 48, 1, 0), Some(6.0), "pw64-48");
    check(&dev, mk_pad(96, 7, 7, 160, 1, 0), Some(6.0), "pw96-160");
    // spatial 3x3 (NHWC 3-channel stem, dense, stride 2)
    check(&dev, mk_pad(3, 112, 112, 32, 3, 1), Some(6.0), "stem");
    check(&dev, mk_pad(16, 56, 56, 32, 3, 1), Some(6.0), "3x3-56");
    let mut s2 = mk_pad(3, 56, 56, 32, 3, 1);
    s2.stride_h = 2;
    s2.stride_w = 2;
    check(&dev, s2, Some(6.0), "3x3-s2");
    // multi-tile / multi-channel-block
    check(&dev, mk_pad(32, 56, 56, 32, 1, 0), Some(6.0), "2tiles-1blk");
    check(&dev, mk_pad(32, 56, 56, 64, 1, 0), Some(6.0), "2tiles-2blk");
    check(&dev, mk_pad(32, 84, 84, 96, 1, 0), Some(6.0), "3tiles-3blk");
    // depthwise
    let mut dw = mk_pad(32, 14, 14, 32, 3, 1);
    dw.groups = 32;
    check(&dev, dw, Some(6.0), "dw3x3");
}

#[test]
fn dpu_repeat_and_sequence() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    // Same model submitted repeatedly (guards RDMA state across submits).
    let s = Conv2dShape::valid(32, 14, 14, 64, 1, 1);
    let weight = pr(s.weight_len(), 0x1234);
    let bias: Vec<f32> = (0..64).map(|c| (c + 1) as f32).collect();
    let input32 = vec![0.5f32; 32 * 14 * 14];
    let mut m = ConvModel::new_fused(&dev, s, &weight, Some(&bias), None).unwrap();
    let mut first: Option<Vec<f32>> = None;
    for r in 0..3 {
        m.fill_from_nchw_f32(&input32, 14, 14, None).unwrap();
        m.submit(&dev).unwrap();
        let got = m.read_out_f32();
        if let Some(f) = &first {
            let mut maxd = 0f32;
            for (a, b) in got.iter().zip(f.iter()) {
                maxd = maxd.max((a - b).abs());
            }
            assert!(maxd < 1e-3, "repeat {r} differs: {maxd}");
        } else {
            first = Some(got);
        }
    }
    // Consecutive different models (multi-tile x multi-block, then other shape).
    check(&dev, mk_pad(32, 56, 56, 64, 1, 0), Some(6.0), "seq-2tiles-2blk");
    check(&dev, mk_pad(24, 14, 14, 16, 1, 0), None, "seq-pw24-16");
    check(&dev, mk_pad(32, 56, 56, 64, 1, 0), Some(6.0), "seq-2tiles-2blk-again");
}
