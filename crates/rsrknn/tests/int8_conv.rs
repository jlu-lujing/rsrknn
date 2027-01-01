//! Int8 direct Conv2D (W8A8, on-chip requant) correctness vs the host model.

use rsrknn::ops::conv::Conv2dShape;
use rsrknn::ops::conv_i8::{conv2d_dw_i8, conv2d_i8, conv2d_i8_with, out_cvt_pair, prepare_chained_i8_job, requant_i8, ConvI8Model, I8EwAdd, I8Quant};
use rsrknn::ioctl::{RKNPU_MEM_CACHEABLE, RKNPU_MEM_IOMMU, RKNPU_MEM_NON_CONTIGUOUS};
use rsrknn::Device;

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn rand_i8(len: usize, seed: u64, lo: i32, hi: i32) -> Vec<i8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let v = lo + (s % (hi - lo + 1) as u64) as i32;
        out.push(v as i8);
    }
    out
}

fn rand_i32(len: usize, seed: u64, lo: i32, hi: i32) -> Vec<i32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let v = lo + (s % (hi - lo + 1) as u64) as i32;
        out.push(v);
    }
    out
}

fn host_model(
    s: &Conv2dShape,
    input: &[i8],
    weight: &[i8],
    bias: &[i32],
    q: &I8Quant,
) -> Vec<i8> {
    let oh = s.out_h();
    let ow = s.out_w();
    let (mul, shift) = out_cvt_pair((q.in_scale * q.w_scale) / q.out_scale);
    let mut out = vec![0i8; s.out_c * oh * ow];
    let g_size = s.in_c / s.groups;
    let out_per_group = s.out_c / s.groups;
    for oc in 0..s.out_c {
        let g = oc / out_per_group;
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = bias[oc] as i64;
                for icl in 0..g_size {
                    let ic = g * g_size + icl;
                    for ky in 0..s.kh {
                        let iy = oy as isize * s.stride_h as isize + ky as isize
                            - s.pad_top as isize;
                        if iy < 0 || iy >= s.in_h as isize {
                            continue;
                        }
                        for kx in 0..s.kw {
                            let ix = ox as isize * s.stride_w as isize + kx as isize
                                - s.pad_left as isize;
                            if ix < 0 || ix >= s.in_w as isize {
                                continue;
                            }
                            let xv = input
                                [(ic * s.in_h + iy as usize) * s.in_w + ix as usize]
                                as i64
                                - q.in_zp as i64;
                            let wv = weight
                                [((oc * g_size + icl) * s.kh + ky) * s.kw + kx]
                                as i64
                                - q.w_zp as i64;
                            acc += xv * wv;
                        }
                    }
                }
                out[(oc * oh + oy) * ow + ox] =
                    requant_i8(acc, mul, shift, q.out_zp);
            }
        }
    }
    out
}

fn check(dev: &Device, s: Conv2dShape, q: I8Quant, name: &str) {
    let k = s.in_c * s.kh * s.kw;
    let input = rand_i8(s.in_c * s.in_h * s.in_w, 0x1234 + k as u64, -70, 70);
    let weight = rand_i8(s.weight_len(), 0x9e37 + s.out_c as u64, -60, 60);
    let bias = rand_i32(s.out_c, 0xabcd + s.in_h as u64, -4000, 4000);
    let want = host_model(&s, &input, &weight, &bias, &q);
    let got = conv2d_i8(dev, &s, &input, &weight, &bias, &q).expect("conv2d_i8");
    let mut bad = 0usize;
    let mut maxd = 0i32;
    let mut first = None;
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let d = (*g as i32 - *w as i32).abs();
        if d != 0 {
            bad += 1;
            maxd = maxd.max(d);
            if first.is_none() {
                first = Some((i, *g, *w));
            }
        }
    }
    println!(
        "{name}: {}x{}x{}->{} k{} s{} p{} icp={} ocp={} bad={bad} maxd={maxd} first={:?}",
        s.in_c, s.in_h, s.in_w, s.out_c, s.kh, s.stride_h, s.pad_top,
        (s.in_c + 31) / 32 * 32, (s.out_c + 31) / 32 * 32,
        first
    );
    assert_eq!(bad, 0, "{name}: {bad} mismatches (maxd {maxd})");
}

fn q(in_zp: i32, w_zp: i32, out_zp: i32, conv_scale: f32) -> I8Quant {
    let in_scale = 0.05f32;
    let out_scale = 0.1f32;
    let w_scale = conv_scale * out_scale / in_scale;
    I8Quant { in_zp, w_zp, out_zp, in_scale, w_scale, out_scale }
}

fn mk(ic: usize, ih: usize, iw: usize, oc: usize, k: usize, s: usize, pad: usize) -> Conv2dShape {
    Conv2dShape {
        stride_h: s,
        stride_w: s,
        pad_top: pad,
        pad_left: pad,
        pad_bottom: pad,
        pad_right: pad,
        ..Conv2dShape::valid(ic, ih, iw, oc, k, k)
    }
}

#[test]
fn conv_i8_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    // Standard symmetric-weight, asymmetric-activation cases.
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    check(&dev, mk(64, 10, 12, 64, 3, 1, 1), q(23, 0, 5, scale(64.0 * 9.0)), "k3p1");
    check(&dev, mk(40, 20, 20, 48, 3, 1, 1), q(7, 0, -9, scale(40.0 * 9.0)), "IC40 OC48 pad");
    check(&dev, mk(3, 64, 64, 32, 3, 2, 1), q(0, 0, -128, scale(3.0 * 9.0)), "stem IC3 s2");
    check(&dev, mk(3, 16, 16, 12, 2, 2, 0), q(0, 0, -128, scale(3.0 * 4.0)), "k2 s2 stem");
    check(&dev, mk(32, 8, 8, 16, 1, 1, 0), q(-5, 0, 3, scale(32.0)), "1x1 OC16 pad");
    check(&dev, mk(16, 16, 16, 32, 5, 2, 2), q(1, 0, 127, scale(16.0 * 25.0)), "k5 s2");
    check(&dev, mk(64, 6, 10, 64, 3, 1, 1), q(37, 0, -20, scale(64.0 * 9.0)), "zp37");
    check(&dev, mk(64, 9, 7, 64, 3, 2, 1), q(-128, 0, 127, scale(64.0 * 9.0)), "zp-128");
    // Asymmetric weight zero points (padded input channels use 0 halo, border in_zp).
    check(&dev, mk(40, 20, 20, 48, 3, 1, 1), q(7, 12, -9, scale(40.0 * 9.0)), "IC40 wzp12");
    check(&dev, mk(64, 10, 12, 64, 3, 1, 1), q(23, -37, 5, scale(64.0 * 9.0)), "k3p1 wzp-37");
}

#[test]
fn conv_dw_i8_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    let dw = |c: usize, ih: usize, iw: usize, k: usize, s: usize, pad: usize| Conv2dShape {
        groups: c,
        ..mk(c, ih, iw, c, k, s, pad)
    };
    for (name, s) in [
        ("dw64 k1", dw(64, 8, 8, 1, 1, 0)),
        ("dw64 k3p1", dw(64, 8, 8, 3, 1, 1)),
        ("dw96 k3p1 pad128", dw(96, 8, 8, 3, 1, 1)),
        ("dw64 9x7 s2", dw(64, 9, 7, 3, 2, 1)),
        ("dw128 7x5", dw(128, 7, 5, 3, 1, 1)),
        ("dw64 k5", dw(64, 6, 10, 5, 1, 2)),
    ] {
        let k = s.kh * s.kw;
        let input = rand_i8(s.in_c * s.in_h * s.in_w, 0x2222 + k as u64, -70, 70);
        let weight = rand_i8(s.out_c * k, 0x3333 + s.out_c as u64, -60, 60);
        let bias = rand_i32(s.out_c, 0x4444 + s.in_h as u64, -4000, 4000);
        let q = q(7, 0, -20, scale(k as f64));
        let want = host_model(&s, &input, &weight, &bias, &q);
        let got = conv2d_dw_i8(&dev, &s, &input, &weight, &bias, &q).expect("conv2d_dw_i8");
        let mut bad = 0usize;
        let mut maxd = 0i32;
        let mut first = None;
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let d = (*g as i32 - *w as i32).abs();
            if d != 0 {
                bad += 1;
                maxd = maxd.max(d);
                if first.is_none() { first = Some((i, *g, *w)); }
            }
        }
        println!("{name}: bad={bad} maxd={maxd} first={first:?}");
        assert_eq!(bad, 0, "{name}: {bad} mismatches maxd {maxd}");
    }
    // asymmetric weight zero point and in_zp
    for (name, s, izp, wzp, ozp) in [
        ("dw64 wzp12", dw(64, 8, 8, 3, 1, 1), 23, 12, 5),
        ("dw128 wzp-37", dw(128, 6, 10, 3, 1, 1), -5, -37, -128),
    ] {
        let k = s.kh * s.kw;
        let input = rand_i8(s.in_c * s.in_h * s.in_w, 0x5555 + izp as u64, -70, 70);
        let weight = rand_i8(s.out_c * k, 0x6666 + wzp as u64, -60, 60);
        let bias = rand_i32(s.out_c, 0x7777, -4000, 4000);
        let q = q(izp, wzp, ozp, scale(k as f64));
        let want = host_model(&s, &input, &weight, &bias, &q);
        let got = conv2d_dw_i8(&dev, &s, &input, &weight, &bias, &q).expect("conv2d_dw_i8");
        let bad = got.iter().zip(want.iter()).filter(|(g, w)| g != w).count();
        println!("{name}: bad={bad}");
        assert_eq!(bad, 0, "{name}: {bad} mismatches");
    }
}

#[test]
fn conv_i8_hw_pad_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    for (name, s, izp, ozp) in [
        ("hwpad k3p1 64", mk(64, 10, 12, 64, 3, 1, 1), 23, 5),
        ("hwpad k3p1", mk(60, 10, 12, 48, 3, 1, 1), 23, 5),
        ("hwpad stem s2", mk(3, 64, 64, 32, 3, 2, 1), 0, -128),
        ("hwpad k5 s2", mk(16, 16, 16, 32, 5, 2, 2), 1, 127),
        ("hwpad 1x1", mk(32, 8, 8, 16, 1, 1, 0), -5, 3),
    ] {
        let k = s.in_c * s.kh * s.kw;
        let input = rand_i8(s.in_c * s.in_h * s.in_w, 0x8888 + k as u64, -70, 70);
        let weight = rand_i8(s.weight_len(), 0x9999, -60, 60);
        let bias = rand_i32(s.out_c, 0xaaaa, -4000, 4000);
        let q = q(izp, 0, ozp, scale(k as f64));
        let want = host_model(&s, &input, &weight, &bias, &q);
        let got = conv2d_i8_with(&dev, &s, &input, &weight, &bias, &q, true).expect("hwpad");
        let mut bad = 0usize;
        let mut shown = 0usize;
        let oh = s.out_h();
        let ow = s.out_w();
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w {
                bad += 1;
                if shown < 6 {
                    let c = i / (oh * ow);
                    let r = (i / ow) % oh;
                    let x = i % ow;
                    println!("  mismatch c={c} y={r} x={x} got={g} want={w}");
                    shown += 1;
                }
            }
        }
        println!("{name}: bad={bad}");
        assert_eq!(bad, 0, "{name}: {bad} mismatches");
    }
}


use rsrknn::ops::conv_i8::DirectInputI8;

fn deq_input(_s: &Conv2dShape, x: &[i8], q: &I8Quant) -> Vec<f32> {
    x.iter()
        .map(|&v| (v as f32 - q.in_zp as f32) * q.in_scale)
        .collect()
}

fn check_model(dev: &Device, s: Conv2dShape, q: I8Quant, name: &str) {
    let k = s.in_c * s.kh * s.kw;
    let xq = rand_i8(s.in_c * s.in_h * s.in_w, 0x1234 + k as u64, -70, 70);
    let weight = rand_i8(s.weight_len(), 0x9e37 + s.out_c as u64, -60, 60);
    let bias = rand_i32(s.out_c, 0xabcd + s.in_h as u64, -4000, 4000);
    let want = host_model(&s, &xq, &weight, &bias, &q);
    let xf = deq_input(&s, &xq, &q);
    let mut m = ConvI8Model::new(dev, &s, &weight, &bias, q, None).expect("model new");
    m.fill_from_nchw_f32(&xf, s.in_h, s.in_w).expect("fill");
    m.submit(dev).expect("submit");
    let got = m.read_out_nchw_i8();
    let bad = got.iter().zip(want.iter()).filter(|(g, w)| g != w).count();
    println!(
        "{name}: tasks={} bad={bad} out_c1_alloc={} out_ws={}",
        m.n_tasks(), m.out_c1_alloc, m.out_ws
    );
    assert_eq!(bad, 0, "{name}: {bad} mismatches");
}

#[test]
fn conv_i8_model_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    // Tiny single task
    check_model(&dev, mk(64, 10, 12, 64, 3, 1, 1), q(23, 0, 5, scale(64.0 * 9.0)), "m-k3p1");
    // 56x56 row-tiled 3-core single block (24 channels padded to 32)
    check_model(&dev, mk(144, 56, 56, 24, 1, 1, 0), q(7, 0, -128, scale(144.0)), "m-56x56-24");
    // 7x7 channel blocks (960 -> 2 blocks of 480)
    check_model(&dev, mk(160, 7, 7, 960, 1, 1, 0), q(3, 0, -20, scale(160.0)), "m-960");
    // 7x7 1280 channels -> 4 blocks -> 3-core
    check_model(&dev, mk(320, 7, 7, 1280, 1, 1, 0), q(3, 0, -20, scale(320.0)), "m-1280");
    // Depthwise chunked 96 -> 64 + 32 (padded 64)
    let dw96 = Conv2dShape { groups: 96, ..mk(96, 56, 56, 96, 3, 1, 1) };
    check_model(&dev, dw96, q(7, 0, -20, scale(9.0)), "m-dw96");
    // Depthwise 112x112 row-tiled (3-core)
    let dw32 = Conv2dShape { groups: 32, ..mk(32, 112, 112, 32, 3, 1, 1) };
    check_model(&dev, dw32, q(0, 0, -128, scale(9.0)), "m-dw32-112");
    let dw64k1 = Conv2dShape { groups: 64, ..mk(64, 16, 16, 64, 1, 1, 0) };
    check_model(&dev, dw64k1, q(4, 0, -128, scale(1.0)), "m-dw64-k1");
    // Dense compact k3 with padded-to-16 input and real output channels
    check_model(&dev, mk(3, 64, 64, 32, 3, 2, 1), q(0, 0, -128, scale(3.0 * 9.0)), "m-stem3");
    // Dense compact k1/k3 with padded-to-16 input, real output rows and
    // the 3-plane tail padding workaround.
    check_model(&dev, mk(40, 12, 12, 32, 1, 1, 0), q(7, 0, -9, scale(40.0)), "m-k1-ic40");
    check_model(&dev, mk(112, 12, 12, 32, 1, 1, 0), q(7, 0, -9, scale(112.0)), "m-k1-ic112");
    check_model(&dev, mk(40, 12, 12, 48, 3, 1, 1), q(7, 0, -9, scale(40.0 * 9.0)), "m-k3-ic40-oc48");
    let dw48 = Conv2dShape { groups: 48, ..mk(48, 12, 12, 48, 3, 1, 1) };
    check_model(&dev, dw48, q(7, 0, -20, scale(9.0)), "m-dw48");
    let dw112 = Conv2dShape { groups: 112, ..mk(112, 12, 12, 112, 3, 1, 1) };
    check_model(&dev, dw112, q(7, 0, -20, scale(9.0)), "m-dw112");
    // Depthwise 14x14x576 whole plane fits chunks of 576?
    let dw576 = Conv2dShape { groups: 576, ..mk(576, 14, 14, 576, 3, 1, 1) };
    check_model(&dev, dw576, q(0, 0, -128, scale(9.0)), "m-dw576");
}

#[test]
fn conv_i8_model_direct_chain() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    let s1 = mk(64, 14, 14, 32, 1, 1, 0);
    let s2 = mk(32, 14, 14, 64, 3, 1, 1);
    let q1 = q(7, 0, -128, scale(64.0));
    let q2 = q(-2, 0, -10, scale(32.0 * 9.0));
    let w1 = rand_i8(s1.weight_len(), 0x1111, -60, 60);
    let b1 = rand_i32(s1.out_c, 0x2222, -3000, 3000);
    let w2 = rand_i8(s2.weight_len(), 0x3333, -60, 60);
    let b2 = rand_i32(s2.out_c, 0x4444, -3000, 3000);
    let xq = rand_i8(s1.in_c * s1.in_h * s1.in_w, 0x5555, -70, 70);
    let xf = deq_input(&s1, &xq, &q1);
    let want1 = host_model(&s1, &xq, &w1, &b1, &q1);
    let want2 = host_model(&s2, &want1, &w2, &b2, &q2);
    let mut m1 = ConvI8Model::new(&dev, &s1, &w1, &b1, q1, None).unwrap();
    m1.fill_from_nchw_f32(&xf, s1.in_h, s1.in_w).unwrap();
    m1.submit_with_sync(&dev, false).unwrap();
    let direct = DirectInputI8 {
        dma: m1.out_dma(),
        plane_stride_atoms: m1.out_ws(),
        planes_avail: m1.out_c1_alloc(),
    };
    let m2 = ConvI8Model::new(&dev, &s2, &w2, &b2, q2, Some(direct)).unwrap();
    m2.submit_with_sync(&dev, true).unwrap();
    let got2 = m2.read_out_nchw_i8();
    let bad = got2.iter().zip(want2.iter()).filter(|(g, w)| g != w).count();
    println!("direct chain bad={bad}");
    assert_eq!(bad, 0);
}

#[test]
fn conv_i8_direct_stride2_pad() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    let s1 = mk(64, 16, 16, 64, 1, 1, 0);
    let s2 = mk(64, 16, 16, 64, 3, 2, 1);
    let q1 = q(7, 0, -128, scale(64.0));
    let q2 = q(-2, 0, -10, scale(64.0 * 9.0));
    let w1 = rand_i8(s1.weight_len(), 0x1111, -60, 60);
    let b1 = rand_i32(s1.out_c, 0x2222, -3000, 3000);
    let w2 = rand_i8(s2.weight_len(), 0x3333, -60, 60);
    let b2 = rand_i32(s2.out_c, 0x4444, -3000, 3000);
    let xq = rand_i8(s1.in_c * s1.in_h * s1.in_w, 0x5555, -70, 70);
    let xf = deq_input(&s1, &xq, &q1);
    let want1 = host_model(&s1, &xq, &w1, &b1, &q1);
    let want2 = host_model(&s2, &want1, &w2, &b2, &q2);
    let mut m1 = ConvI8Model::new(&dev, &s1, &w1, &b1, q1, None).unwrap();
    m1.fill_from_nchw_f32(&xf, s1.in_h, s1.in_w).unwrap();
    m1.submit_with_sync(&dev, false).unwrap();
    let direct = DirectInputI8 {
        dma: m1.out_dma(),
        plane_stride_atoms: m1.out_ws(),
        planes_avail: m1.out_c1_alloc(),
    };
    let m2 = ConvI8Model::new(&dev, &s2, &w2, &b2, q2, Some(direct)).unwrap();
    m2.submit_with_sync(&dev, true).unwrap();
    let got2 = m2.read_out_nchw_i8();
    let bad = got2.iter().zip(want2.iter()).filter(|(g, w)| g != w).count();
    println!("direct stride2 pad bad={bad}");
    assert_eq!(bad, 0);
}

#[test]
fn conv_i8_chained_models_one_submit() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    // Both layers pointwise with identical 3-way row bands: layer 2 only
    // reads rows produced on the same core by layer 1 (no cross-core halo).
    let s1 = mk(64, 12, 12, 64, 1, 1, 0);
    let s2 = mk(64, 12, 12, 64, 1, 1, 0);
    let q1 = q(7, 0, -20, scale(64.0));
    let q2 = q(-5, 0, 13, scale(64.0));
    let w1 = rand_i8(s1.weight_len(), 0x1111, -60, 60);
    let b1 = rand_i32(s1.out_c, 0x2222, -3000, 3000);
    let w2 = rand_i8(s2.weight_len(), 0x3333, -60, 60);
    let b2 = rand_i32(s2.out_c, 0x4444, -3000, 3000);
    let xq = rand_i8(s1.in_c * s1.in_h * s1.in_w, 0x5555, -70, 70);
    let xf = deq_input(&s1, &xq, &q1);
    let want1 = host_model(&s1, &xq, &w1, &b1, &q1);
    let want2 = host_model(&s2, &want1, &w2, &b2, &q2);
    let mut m1 = ConvI8Model::new_with_plan(
        &dev, &s1, &w1, &b1, q1, None, None, Some(3), false, None, false, None, false, None, false,
    )
    .unwrap();
    let d = DirectInputI8 {
        dma: m1.out_dma(),
        plane_stride_atoms: m1.out_ws(),
        planes_avail: m1.out_c1_alloc(),
    };
    let m2 = ConvI8Model::new_with_plan(
        &dev, &s2, &w2, &b2, q2, None, Some(d), Some(3), false, None, false, None, false, None, false,
    )
    .unwrap();
    m1.fill_from_nchw_f32(&xf, s1.in_h, s1.in_w).unwrap();
    let mut ms = vec![m1, m2];
    let job = prepare_chained_i8_job(&dev, &mut ms, &[0, 1]).unwrap();
    job.submit(&dev).unwrap();
    ms[1].sync_out_cache().unwrap();
    let got2 = ms[1].read_out_nchw_i8();
    let bad = got2.iter().zip(want2.iter()).filter(|(g, w)| g != w).count();
    println!("safe chained bad={bad}");
    assert_eq!(bad, 0);
}

#[test]
fn conv_i8_ew_add_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let s = mk(32, 14, 14, 32, 1, 1, 0);
    let q = I8Quant {
        in_zp: 7,
        w_zp: 0,
        out_zp: -5,
        in_scale: 0.01,
        w_scale: 0.1,
        out_scale: 1.0,
    };
    let skip_zp = -9i32;
    let skip_scale = 0.5f32;
    let weight = rand_i8(s.weight_len(), 0x1111, -60, 60);
    let bias = rand_i32(s.out_c, 0x2222, -3000, 3000);
    let xq = rand_i8(s.in_c * s.in_h * s.in_w, 0x3333, -70, 70);
    let skipq = rand_i8(s.out_c * s.out_h() * s.out_w(), 0x4444, -70, 70);
    let h = s.out_h();
    let w = s.out_w();
    let planes = (s.out_c + 15) / 16;
    let mut sbuf = dev
        .alloc(
            planes * h * w * 16,
            RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU,
        )
        .unwrap();
    for x in sbuf.as_mut_slice().iter_mut() {
        *x = 0;
    }
    for c in 0..s.out_c {
        for p in 0..h * w {
            let v = skipq[c * h * w + p] as u8;
            let off = ((c / 16) * h * w + p) * 16 + (c % 16);
            sbuf.as_mut_slice()[off] = v;
        }
    }
    sbuf.sync_to_device().unwrap();
    let ew = I8EwAdd {
        dma: sbuf.dma_addr(),
        plane_stride_atoms: h * w,
        skip_zp,
        skip_scale,
        relu_before: false,
    };
    let mut model = ConvI8Model::new_with_scales_ew(
        &dev, &s, &weight, &bias, q, None, None, Some(ew),
    )
    .unwrap();
    let xf = deq_input(&s, &xq, &q);
    model.fill_from_nchw_f32(&xf, s.in_h, s.in_w).unwrap();
    model.submit_with_sync(&dev, true).unwrap();
    let got = model.read_out_nchw_i8();
    let mut bad = 0usize;
    for oc in 0..s.out_c {
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = bias[oc] as i64;
                for ic in 0..s.in_c {
                    let xv = xq[(ic * s.in_h + oy) * s.in_w + ox] as i64 - q.in_zp as i64;
                    acc += xv * weight[oc * s.in_c + ic] as i64;
                }
                let sv = skipq[(oc * h + oy) * w + ox] as i64 - skip_zp as i64;
                let real = acc as f64 * (q.in_scale * q.w_scale) as f64
                    + sv as f64 * skip_scale as f64;
                let ideal = (real / q.out_scale as f64 + q.out_zp as f64)
                    .round()
                    .clamp(-128.0, 127.0) as i8;
                if got[(oc * h + oy) * w + ox] != ideal {
                    bad += 1;
                }
            }
        }
    }
    println!("ew add bad={bad}");
    assert_eq!(bad, 0);
}

#[test]
fn conv_i8_argb_stem_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    let s = mk(3, 64, 64, 32, 3, 2, 1);
    let qq = q(0, 0, -128, scale(3.0 * 9.0));
    let xq = rand_i8(s.in_c * s.in_h * s.in_w, 0x3333, -70, 70);
    let weight = rand_i8(s.weight_len(), 0x1111, -60, 60);
    let bias = rand_i32(s.out_c, 0x2222, -3000, 3000);
    let want = host_model(&s, &xq, &weight, &bias, &qq);
    let xf = deq_input(&s, &xq, &qq);
    let mut m = ConvI8Model::new_with_plan(
        &dev, &s, &weight, &bias, qq, None, None, None, false, None, true, None, false, None, false,
    ).unwrap();
    m.fill_from_nchw_f32(&xf, s.in_h, s.in_w).unwrap();
    m.submit(&dev).unwrap();
    let got = m.read_out_nchw_i8();
    let bad = got.iter().zip(want.iter()).filter(|(a,b)| a != b).count();
    let first = got.iter().zip(want.iter()).enumerate().find(|(_,(a,b))| a != b).map(|(i,(a,b))| (i%s.out_w(), (i/s.out_w())%s.out_h(), i/(s.out_w()*s.out_h()), *a, *b));
    println!("argb stem bad={bad} first={first:?}");
    assert_eq!(bad, 0);
}


#[test]
fn conv_i8_argb_k2_640_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let s = mk(3, 640, 640, 12, 2, 2, 0);
    let qq = I8Quant { in_zp: -1, w_zp: 0, out_zp: -1, in_scale: 2.0/255.0, w_scale: 1.0/127.0, out_scale: 2.0/255.0 };
    let xq = rand_i8(s.in_c * s.in_h * s.in_w, 0x3333, -128, 127);
    let weight = rand_i8(s.weight_len(), 0x1111, -60, 60);
    let bias = rand_i32(s.out_c, 0x2222, -3000, 3000);
    let want = host_model(&s, &xq, &weight, &bias, &qq);
    let xf = deq_input(&s, &xq, &qq);
    let mut m = ConvI8Model::new_with_plan(
        &dev, &s, &weight, &bias, qq, None, None, None, false, None, true, None, false, None, false,
    ).unwrap();
    println!("tasks={}", m.n_tasks());
    m.fill_from_nchw_f32(&xf, s.in_h, s.in_w).unwrap();
    m.submit(&dev).unwrap();
    let got = m.read_out_nchw_i8();
    let bad = got.iter().zip(want.iter()).filter(|(a,b)| a != b).count();
    let first = got.iter().zip(want.iter()).enumerate().find(|(_,(a,b))| a != b);
    println!("argb k2 640 bad={bad} first={first:?}");
    assert_eq!(bad, 0);
}

#[test]
fn conv_i8_argb_k2_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let scale = |k: f64| (60.0 / (k.sqrt() * 3364.0)) as f32;
    let s = mk(3, 64, 64, 12, 2, 2, 0);
    let qq = q(0, 0, -128, scale(3.0 * 4.0));
    let xq = rand_i8(s.in_c * s.in_h * s.in_w, 0x3333, -70, 70);
    let weight = rand_i8(s.weight_len(), 0x1111, -60, 60);
    let bias = rand_i32(s.out_c, 0x2222, -3000, 3000);
    let want = host_model(&s, &xq, &weight, &bias, &qq);
    let xf = deq_input(&s, &xq, &qq);
    let mut m = ConvI8Model::new_with_plan(
        &dev, &s, &weight, &bias, qq, None, None, None, false, None, true, None, false, None, false,
    ).unwrap();
    m.fill_from_nchw_f32(&xf, s.in_h, s.in_w).unwrap();
    m.submit(&dev).unwrap();
    let got = m.read_out_nchw_i8();
    let bad = got.iter().zip(want.iter()).filter(|(a,b)| a != b).count();
    println!("argb k2 bad={bad}");
    assert_eq!(bad, 0);
}

#[test]
fn conv_i8_ew_add_relu_matches_host() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    let s = mk(32, 14, 14, 32, 1, 1, 0);
    let q = I8Quant {
        in_zp: 7,
        w_zp: 0,
        out_zp: -5,
        in_scale: 0.01,
        w_scale: 0.1,
        out_scale: 1.0,
    };
    let skip_zp = -9i32;
    let skip_scale = 0.5f32;
    let weight = rand_i8(s.weight_len(), 0x1111, -60, 60);
    let bias = rand_i32(s.out_c, 0x2222, -3000, 3000);
    let xq = rand_i8(s.in_c * s.in_h * s.in_w, 0x3333, -70, 70);
    let skipq = rand_i8(s.out_c * s.out_h() * s.out_w(), 0x4444, -70, 70);
    let h = s.out_h();
    let w = s.out_w();
    let planes = (s.out_c + 15) / 16;
    let mut sbuf = dev
        .alloc(
            planes * h * w * 16,
            RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU,
        )
        .unwrap();
    for x in sbuf.as_mut_slice().iter_mut() {
        *x = 0;
    }
    for c in 0..s.out_c {
        for p in 0..h * w {
            let v = skipq[c * h * w + p] as u8;
            let off = ((c / 16) * h * w + p) * 16 + (c % 16);
            sbuf.as_mut_slice()[off] = v;
        }
    }
    sbuf.sync_to_device().unwrap();
    let ew = I8EwAdd {
        dma: sbuf.dma_addr(),
        plane_stride_atoms: h * w,
        skip_zp,
        skip_scale,
        relu_before: true,
    };
    let mut model = ConvI8Model::new_with_scales_ew(
        &dev, &s, &weight, &bias, q, None, None, Some(ew),
    )
    .unwrap();
    let xf = deq_input(&s, &xq, &q);
    model.fill_from_nchw_f32(&xf, s.in_h, s.in_w).unwrap();
    model.submit_with_sync(&dev, true).unwrap();
    let got = model.read_out_nchw_i8();
    let mut bad = 0usize;
    for oc in 0..s.out_c {
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = bias[oc] as i64;
                for ic in 0..s.in_c {
                    let xv = xq[(ic * s.in_h + oy) * s.in_w + ox] as i64 - q.in_zp as i64;
                    acc += xv * weight[oc * s.in_c + ic] as i64;
                }
                let conv_real = acc as f64 * (q.in_scale * q.w_scale) as f64;
                let relu_real = conv_real.max(0.0);
                let sv = skipq[(oc * h + oy) * w + ox] as i64 - skip_zp as i64;
                let real = relu_real + sv as f64 * skip_scale as f64;
                let v = real / q.out_scale as f64 + q.out_zp as f64;
                let ideal = (v + 0.5).floor().clamp(-128.0, 127.0) as i8;
                let d = (got[(oc * h + oy) * w + ox] as i32 - ideal as i32).abs();
                if d > 1 {
                    if bad < 8 {
                        println!(
                            "mismatch oc={oc} y={oy} x={ox} got={} ideal={} d={d} acc={} relu={} sv={}",
                            got[(oc * h + oy) * w + ox], ideal, acc, relu_real, sv
                        );
                    }
                    bad += 1;
                }
            }
        }
    }
    println!("ew add relu bad={bad}");
    assert_eq!(bad, 0);
}

#[test]
fn zz_batch_submit_matches_single() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();
    if dev.driver_version().unwrap_or(0) < 909 {
        return;
    }
    let s = mk(16, 12, 4, 96, 1, 1, 0);
    let qq = q(0, 0, 0, 0.01);
    let w = rand_i8(s.weight_len(), 7, -60, 60);
    let b: Vec<i32> = rand_i32(s.out_c, 9, -500, 500);
    let x: Vec<f32> = (0..s.in_c * s.in_h * s.in_w)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
        .collect();
    let mut m = ConvI8Model::new_with_plan(
        &dev, &s, &w, &b, qq, None, None, Some(3), false, None, false, None, false, None, false,
    )
    .unwrap();
    m.fill_from_nchw_f32(&x, s.in_h, s.in_w).unwrap();
    m.submit_with_sync(&dev, true).unwrap();
    let want = m.read_out_nchw_i8();
    let phase = m.make_submit(true);
    let mut phases = [phase, phase];
    dev.submit_batch(&mut phases, 6000).unwrap();
    m.sync_out_cache().unwrap();
    let got = m.read_out_nchw_i8();
    assert_eq!(got, want);
}
