//! Tests for zero-copy conv chaining (conv B reads producer A's output buffer).

use rsrknn::half::from_f32;
use rsrknn::ops::conv::{conv2d_f16, Conv2dShape, ConvModel, DirectInput};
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

fn check_pair(dev: &Device, sa: Conv2dShape, sb: Conv2dShape, name: &str) {
    let h = sa.in_h;
    let w = sa.in_w;
    let mut input32 = vec![0f32; sa.in_c * h * w];
    for (i, v) in input32.iter_mut().enumerate() {
        *v = ((i % 17) as f32 - 8.0) * 0.35;
    }
    let input16: Vec<u16> = input32.iter().map(|&x| from_f32(x)).collect();
    let wa = pr(sa.weight_len(), 0x1111);
    let ba: Vec<f32> = (0..sa.out_c).map(|i| (i as f32 - 8.0) * 0.1).collect();
    let wb = pr(sb.weight_len(), 0x2222);
    let bb: Vec<f32> = (0..sb.out_c).map(|i| (i as f32 - 8.0) * 0.1).collect();

    // A: fused conv with relu6
    let mut a = ConvModel::new_fused(dev, sa, &wa, Some(&ba), Some(6.0)).unwrap();
    a.fill_from_nchw_f32(&input32, h, w, None).unwrap();
    a.submit(dev).unwrap();
    let aout = a.read_out_f32();

    // Reference B input: A's output in NCHW fp16 (exactly representable)
    let aout16: Vec<u16> = aout.iter().map(|&x| from_f32(x)).collect();
    let bref_base = conv2d_f16(dev, sb, &aout16, &wb).unwrap();
    let oh = sb.out_h();
    let ow = sb.out_w();
    let mut want = bref_base.clone();
    for c in 0..sb.out_c {
        for i in 0..oh * ow {
            want[c * oh * ow + i] = (want[c * oh * ow + i] + bb[c]).clamp(0.0, 6.0);
        }
    }

    // B: direct input from A's buffer
    let mut b = ConvModel::new_fused_direct(
        dev,
        sb,
        &wb,
        Some(&bb),
        Some(6.0),
        Some(DirectInput {
            dma: a.out_dma(),
            plane_stride_atoms: a.out_ws(),
        }),
    )
    .unwrap();
    b.submit(dev).unwrap();
    let got = b.read_out_f32();
    let mut maxd = 0f32;
    for (x, y) in got.iter().zip(want.iter()) {
        maxd = maxd.max((x - y).abs());
    }
    eprintln!("{name}: max_diff={maxd}");
    assert!(maxd < 0.03, "{name} failed: max_diff {maxd}");
}

#[test]
fn direct_input_cases() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    // 7x7 (producer plane stride 52 atoms != 49)
    check_pair(
        &dev,
        Conv2dShape::valid(32, 7, 7, 64, 1, 1),
        Conv2dShape::valid(64, 7, 7, 32, 1, 1),
        "7x7",
    );
    // 14x14
    check_pair(
        &dev,
        Conv2dShape::valid(32, 14, 14, 64, 1, 1),
        Conv2dShape::valid(64, 14, 14, 32, 1, 1),
        "14x14",
    );
    // 56x56 -> consumer has 2 row tiles
    check_pair(
        &dev,
        Conv2dShape::valid(32, 56, 56, 64, 1, 1),
        Conv2dShape::valid(64, 56, 56, 32, 1, 1),
        "56x56-2tiles",
    );
    // in_c=24 / out_c=24 (padded channel atoms)
    check_pair(
        &dev,
        Conv2dShape::valid(32, 14, 14, 24, 1, 1),
        Conv2dShape::valid(24, 14, 14, 32, 1, 1),
        "in24",
    );
    // 112x112 4 tiles
    check_pair(
        &dev,
        Conv2dShape::valid(16, 112, 112, 32, 1, 1),
        Conv2dShape::valid(32, 112, 112, 16, 1, 1),
        "112x112-4tiles",
    );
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

/// Producer = 1x1 fused conv (bias+relu6); consumer = conv reading the
/// producer's output directly (hardware CNA padding for spatial convs).
fn check_spatial(
    dev: &Device,
    h: usize,
    w: usize,
    sb: Conv2dShape,
    bias_b: Option<&[f32]>,
    relux_b: Option<f32>,
    name: &str,
) {
    let sa = Conv2dShape::valid(sb.in_c, h, w, sb.in_c, 1, 1);
    let mut input32 = vec![0f32; sa.in_c * h * w];
    for (i, v) in input32.iter_mut().enumerate() {
        *v = ((i % 17) as f32 - 8.0) * 0.35;
    }
    let input16: Vec<u16> = input32.iter().map(|&x| from_f32(x)).collect();
    let wa = pr(sa.weight_len(), 0x3333);
    let ba: Vec<f32> = (0..sa.out_c).map(|i| (i as f32 - 8.0) * 0.1).collect();
    let wb = pr(sb.weight_len(), 0x4444);
    let mut a = ConvModel::new_fused(dev, sa, &wa, Some(&ba), Some(6.0)).unwrap();
    a.fill_from_nchw_f32(&input32, h, w, None).unwrap();
    a.submit(dev).unwrap();
    let aout = a.read_out_f32();
    let _ = input16;
    let aout16: Vec<u16> = aout.iter().map(|&x| from_f32(x)).collect();
    let bref_base = conv2d_f16(dev, sb, &aout16, &wb).unwrap();
    let oh = sb.out_h();
    let ow = sb.out_w();
    let mut want = bref_base.clone();
    for c in 0..sb.out_c {
        for i in 0..oh * ow {
            let mut v = want[c * oh * ow + i];
            if let Some(b) = bias_b {
                v += b[c];
            }
            if let Some(hi) = relux_b {
                v = v.clamp(0.0, hi);
            }
            want[c * oh * ow + i] = v;
        }
    }
    let mut b = ConvModel::new_fused_direct(
        dev,
        sb,
        &wb,
        bias_b,
        relux_b,
        Some(DirectInput {
            dma: a.out_dma(),
            plane_stride_atoms: a.out_ws(),
        }),
    )
    .unwrap();
    b.submit(dev).unwrap();
    let got = b.read_out_f32();
    let mut maxd = 0f32;
    for (x, y) in got.iter().zip(want.iter()) {
        maxd = maxd.max((x - y).abs());
    }
    eprintln!("{name}: max_diff={maxd}");
    assert!(maxd < 0.04, "{name} failed: max_diff {maxd}");
}

#[test]
fn direct_input_spatial_hwpad() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let bb: Vec<f32> = (0..32).map(|i| (i as f32 - 8.0) * 0.1).collect();
    // depthwise 3x3 pad1 stride1 (bias + relu6)
    let mut dw = mk_pad(32, 28, 14, 32, 3, 1);
    dw.groups = 32;
    check_spatial(&dev, 28, 14, dw, Some(&bb), Some(6.0), "dw3x3-pad1-bias-relu6");
    // depthwise clamp-only (no bias)
    check_spatial(&dev, 28, 14, dw, None, Some(6.0), "dw3x3-pad1-clamp-only");
    // depthwise stride 2 (28 rows -> 14)
    let mut dw2 = mk_pad(32, 28, 14, 32, 3, 1);
    dw2.groups = 32;
    dw2.stride_h = 2;
    dw2.stride_w = 2;
    check_spatial(&dev, 28, 14, dw2, Some(&bb), Some(6.0), "dw3x3-s2-pad1");
    // dense 3x3 pad1 (single tile)
    check_spatial(&dev, 28, 14, mk_pad(32, 28, 14, 32, 3, 1), Some(&bb), Some(6.0), "dense3x3-pad1");
    // multi-tile spatial (56x56 -> 2 row tiles of 28) for dw and dense
    let mut dw56 = mk_pad(32, 56, 56, 32, 3, 1);
    dw56.groups = 32;
    check_spatial(&dev, 56, 56, dw56, Some(&bb), Some(6.0), "dw3x3-56x56");
    check_spatial(&dev, 56, 56, mk_pad(32, 56, 56, 32, 3, 1), None, Some(6.0), "dense3x3-56x56");
    // dense stride 2
    let mut ds2 = mk_pad(32, 56, 56, 32, 3, 1);
    ds2.stride_h = 2;
    ds2.stride_w = 2;
    check_spatial(&dev, 56, 56, ds2, Some(&bb), Some(6.0), "dense3x3-s2-56x56");
    // 4 row tiles (112 rows)
    let mut dw112 = mk_pad(32, 112, 112, 32, 3, 1);
    dw112.groups = 32;
    check_spatial(&dev, 112, 112, dw112, Some(&bb), Some(6.0), "dw3x3-112x112");
    // 5x5 pad2 dense
    check_spatial(&dev, 28, 14, mk_pad(32, 28, 14, 32, 5, 2), Some(&bb), Some(6.0), "dense5x5-pad2");
    // 144 channels (not a multiple of 32): consumer wants 20 aligned planes
    // while a non-dw producer only has 18 logical planes + 2 spare zero planes.
    let bb144: Vec<f32> = (0..144).map(|i| (i as f32 - 72.0) * 0.02).collect();
    let mut dw144 = mk_pad(144, 14, 14, 144, 3, 1);
    dw144.groups = 144;
    check_spatial(&dev, 14, 14, dw144, Some(&bb144), Some(6.0), "dw3x3-144ch");
    check_spatial(&dev, 14, 14, mk_pad(144, 14, 14, 144, 3, 1), Some(&bb144), Some(6.0), "dense3x3-144ch");
}
