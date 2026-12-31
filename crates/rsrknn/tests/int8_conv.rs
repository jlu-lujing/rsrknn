//! Int8 direct Conv2D (W8A8, on-chip requant) correctness vs the host model.

use rsrknn::ops::conv::Conv2dShape;
use rsrknn::ops::conv_i8::{conv2d_dw_i8, conv2d_i8, conv2d_i8_with, out_cvt_pair, requant_i8, I8Quant};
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

