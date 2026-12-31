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

#[cfg(test)]
mod ew_add_hw {
    use super::*;
    use rsrknn::ops::conv::DpuAdd;

    /// Residual add fused into a conv's DPU EW stage (ERDMA operand).
    /// HW-validated on RK3588 (t62) across plane strides, multi-channel blocks
    /// and row-tiled tasks: EW_BASE = dma + P*16, EW_SURF_STRIDE = P and
    /// SURF_NOTCH/EW_SURF_NOTCH = 2*P - tile_atoms (P = out_ws plane stride,
    /// tile_atoms = task out_h*out_w), see `make_conv2d_regs_fused`.
    fn check_one(dev: &Device, s: Conv2dShape, name: &str) {
        let oh = s.out_h();
        let ow = s.out_w();
        // Residual: zero-conv output plus a constant per-channel bias, with
        // the same output geometry as the conv (independent of conv padding).
        let s_res = Conv2dShape::valid(16, s.out_h(), s.out_w(), s.out_c, 1, 1);
        let zero_w = vec![0u16; s_res.weight_len()];
        // Distinct per-channel constants kept small so the fp16 rounding of the
        // final add stays well below the check tolerance (a shifted plane still
        // gives a clearly different value: channels 8 apart differ by 5 mod 7).
        let rb: Vec<f32> = (0..s.out_c)
            .map(|c| ((c * 5) % 7) as f32 * 0.25 - 0.75)
            .collect();
        let mut res = ConvModel::new_fused(dev, s_res, &zero_w, Some(&rb), None).unwrap();
        res.fill_from_nchw_f32(&vec![0.0f32; 16 * s.in_h * s.in_w], s.in_h, s.in_w, None)
            .unwrap();
        res.submit(dev).unwrap();
        let res_out = res.read_out_f32();

        let input32: Vec<f32> = (0..s.in_c * s.in_h * s.in_w)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.15)
            .collect();
        let input16: Vec<u16> = input32.iter().map(|&x| from_f32(x)).collect();
        let weight = pr(s.weight_len(), 0x4321);
        let bias: Vec<f32> = (0..s.out_c).map(|i| (i as f32 - 12.0) * 0.05).collect();
        let base = conv2d_f16(dev, s, &input16, &weight).unwrap();
        let mut want = base.clone();
        for c in 0..s.out_c {
            for i in 0..oh * ow {
                want[c * oh * ow + i] += bias[c] + res_out[c * oh * ow + i];
            }
        }
        let mut m = ConvModel::new_fused_direct_add(
            dev,
            s,
            &weight,
            Some(&bias),
            None,
            None,
            Some(DpuAdd {
                dma: res.out_dma(),
                plane_stride_atoms: res.out_ws(),
            }),
        )
        .unwrap();
        m.fill_from_nchw_f32(&input32, s.in_h, s.in_w, None).unwrap();
        m.submit(dev).unwrap();
        let got = m.read_out_f32();
        let mut maxd = 0f32;
        for (a, b) in got.iter().zip(want.iter()) {
            maxd = maxd.max((a - b).abs());
        }
        eprintln!("{name}: max_diff={maxd}");
        assert!(maxd < 0.05, "{name}: max_diff {maxd}");
    }

    #[test]
    fn dpu_fused_add_validated_shapes() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dev = Device::open_default().unwrap();
        // Unpadded plane strides (tile_atoms == plane_stride) and one plane.
        check_one(&dev, Conv2dShape::valid(32, 8, 8, 32, 1, 1), "ew-add-8x8");
        check_one(&dev, Conv2dShape::valid(32, 6, 6, 96, 1, 1), "ew-add-6x6-96c");
        check_one(&dev, Conv2dShape::valid(32, 8, 16, 32, 1, 1), "ew-add-8x16");
        // Padded plane strides (atom count not a multiple of 4): P=52/28.
        check_one(&dev, Conv2dShape::valid(32, 7, 7, 32, 1, 1), "ew-add-7x7");
        check_one(&dev, Conv2dShape::valid(32, 5, 5, 32, 1, 1), "ew-add-5x5");
        // Multi-channel blocks: 2 blocks (partial tail 40ch) and 5 blocks (144ch).
        check_one(&dev, Conv2dShape::valid(32, 7, 7, 40, 1, 1), "ew-add-7x7-40c");
        check_one(&dev, Conv2dShape::valid(32, 7, 7, 144, 1, 1), "ew-add-7x7-144c");
        // Row-tiled tasks (5+5+4 rows) with P=196: notch = 2*196 - tile_atoms.
        check_one(&dev, Conv2dShape::valid(32, 14, 14, 32, 1, 1), "ew-add-14x14-tiled");
        // Row tiles + 2 channel blocks (4 tasks) and 3 row tiles of 16.
        check_one(&dev, Conv2dShape::valid(32, 8, 8, 64, 1, 1), "ew-add-8x8-64c-tiled");
        check_one(&dev, Conv2dShape::valid(32, 16, 16, 32, 1, 1), "ew-add-16x16-tiled");
        // Tiny 3x3 output (non-spatial width_stride=12, notch=15).
        check_one(&dev, Conv2dShape::valid(32, 3, 3, 32, 1, 1), "ew-add-3x3");
        // Spatial dense convs: 3x3 padded and stride-2 stem.
        check_one(&dev, mk_pad(32, 14, 14, 32, 3, 1), "ew-add-3x3conv");
        let mut s2 = mk_pad(3, 224, 224, 32, 3, 1);
        s2.stride_h = 2;
        s2.stride_w = 2;
        check_one(&dev, s2, "ew-add-stem-s2");
    }
}


