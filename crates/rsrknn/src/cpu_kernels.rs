//! Fast CPU fallback kernels for the generic (non-fast-plan) executor.

use std::io;

#[derive(Clone, Copy)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Max,
    Div,
}

#[inline(always)]
fn scalar_bin(op: BinOp, x: f32, y: f32) -> f32 {
    match op {
        BinOp::Add => x + y,
        BinOp::Sub => x - y,
        BinOp::Mul => x * y,
        BinOp::Max => x.max(y),
        BinOp::Div => x / y,
    }
}


/// Fast f32 exp with range reduction + degree-6 polynomial (~1e-7 rel).
#[inline(always)]
pub(crate) fn fast_exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * 1.442_695_1_f32).round();
    let r = x - n * 0.693_147_2_f32;
    let mut p = 1.0_f32 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    let ni = n as i32;
    if ni > 127 {
        f32::INFINITY
    } else if ni < -126 {
        0.0
    } else {
        p * f32::from_bits(((ni + 127) as u32) << 23)
    }
}

pub(crate) fn sigmoid_slice(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let one = vdupq_n_f32(1.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let v = vld1q_f32(p.add(i));
            let e = exp_vec(vnegq_f32(v));
            let r = vdivq_f32(one, vaddq_f32(one, e));
            vst1q_f32(q.add(i), r);
            i += 4;
        }
        while i < n {
            *q.add(i) = 1.0 / (1.0 + fast_exp(-*p.add(i)));
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = 1.0 / (1.0 + fast_exp(-v));
    }
    out
}

pub(crate) fn exp_slice(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            vst1q_f32(q.add(i), exp_vec(vld1q_f32(p.add(i))));
            i += 4;
        }
        while i < n {
            *q.add(i) = fast_exp(*p.add(i));
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = fast_exp(v);
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp_vec(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
    let x = vminq_f32(
        vmaxq_f32(x, vdupq_n_f32(-87.0)),
        vdupq_n_f32(88.0),
    );
    let n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.442_695_1)));
    let r = vfmaq_f32(x, n, vdupq_n_f32(-0.693_147_2));
    let mut p = vdupq_n_f32(1.0 / 720.0);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
    let ni = vcvtq_s32_f32(n);
    let bits = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    let scale = vreinterpretq_f32_s32(bits);
    vmulq_f32(p, scale)
    }
}

/// A&S 7.1.25 rational approximation (`(1 + poly(|x|))^-16`), max abs error
/// about 2.6e-7 in f64 and ~2e-6 in f32, with no exp() call.
pub(crate) fn erf_slice(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let one = vdupq_n_f32(1.0);
        let sign_mask = vdupq_n_u32(0x8000_0000);
        let c0 = vdupq_n_f32(0.000_043_063_8);
        let c1 = vdupq_n_f32(0.000_276_567_2);
        let c2 = vdupq_n_f32(0.000_152_014_3);
        let c3 = vdupq_n_f32(0.009_270_527_2);
        let c4 = vdupq_n_f32(0.042_282_012_3);
        let c5 = vdupq_n_f32(0.070_523_078_4);
        let mut i = 0usize;
        while i + 4 <= n {
            let vx = vld1q_f32(p.add(i));
            let ax = vabsq_f32(vx);
            let sign = vandq_u32(vreinterpretq_u32_f32(vx), sign_mask);
            let mut poly = vfmaq_f32(c1, c0, ax);
            poly = vfmaq_f32(c2, poly, ax);
            poly = vfmaq_f32(c3, poly, ax);
            poly = vfmaq_f32(c4, poly, ax);
            poly = vfmaq_f32(c5, poly, ax);
            poly = vfmaq_f32(one, poly, ax);
            let p2 = vmulq_f32(poly, poly);
            let p4 = vmulq_f32(p2, p2);
            let p8 = vmulq_f32(p4, p4);
            let p16 = vmulq_f32(p8, p8);
            let res = vsubq_f32(one, vdivq_f32(one, p16));
            let signed = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(res), sign));
            vst1q_f32(q.add(i), signed);
            i += 4;
        }
        while i < n {
            *q.add(i) = erf_scalar(*p.add(i));
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = erf_scalar(v);
    }
    out
}

#[inline(always)]
fn erf_scalar(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let t = x.abs();
    let mut p = 0.000_043_063_8f32;
    p = 0.000_276_567_2 + p * t;
    p = 0.000_152_014_3 + p * t;
    p = 0.009_270_527_2 + p * t;
    p = 0.042_282_012_3 + p * t;
    p = 0.070_523_078_4 + p * t;
    p = 1.0 + p * t;
    let p2 = p * p;
    let p4 = p2 * p2;
    let p8 = p4 * p4;
    let p16 = p8 * p8;
    sign * (1.0 - 1.0 / p16)
}

#[inline]
fn softmax_row_inplace(row: &mut [f32]) {
    let n = row.len();
    if n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let p = row.as_mut_ptr();
        // Max reduction over 4 independent vectors to hide latency.
        let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
        let mut m1 = m0;
        let mut m2 = m0;
        let mut m3 = m0;
        let mut i = 0usize;
        while i + 16 <= n {
            m0 = vmaxq_f32(m0, vld1q_f32(p.add(i)));
            m1 = vmaxq_f32(m1, vld1q_f32(p.add(i + 4)));
            m2 = vmaxq_f32(m2, vld1q_f32(p.add(i + 8)));
            m3 = vmaxq_f32(m3, vld1q_f32(p.add(i + 12)));
            i += 16;
        }
        m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
        let mut m = vmaxvq_f32(m0);
        while i + 4 <= n {
            m = m.max(vmaxvq_f32(vld1q_f32(p.add(i))));
            i += 4;
        }
        while i < n {
            let v = *p.add(i);
            if v > m {
                m = v;
            }
            i += 1;
        }
        // Exponentials (4 independent polynomial chains per iteration).
        let mv = vdupq_n_f32(m);
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = s0;
        let mut s2 = s0;
        let mut s3 = s0;
        i = 0;
        while i + 16 <= n {
            let e0 = exp_vec(vsubq_f32(vld1q_f32(p.add(i)), mv));
            let e1 = exp_vec(vsubq_f32(vld1q_f32(p.add(i + 4)), mv));
            let e2 = exp_vec(vsubq_f32(vld1q_f32(p.add(i + 8)), mv));
            let e3 = exp_vec(vsubq_f32(vld1q_f32(p.add(i + 12)), mv));
            vst1q_f32(p.add(i), e0);
            vst1q_f32(p.add(i + 4), e1);
            vst1q_f32(p.add(i + 8), e2);
            vst1q_f32(p.add(i + 12), e3);
            s0 = vaddq_f32(s0, e0);
            s1 = vaddq_f32(s1, e1);
            s2 = vaddq_f32(s2, e2);
            s3 = vaddq_f32(s3, e3);
            i += 16;
        }
        s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
        let mut sum = vaddvq_f32(s0);
        while i + 4 <= n {
            let e = exp_vec(vsubq_f32(vld1q_f32(p.add(i)), mv));
            vst1q_f32(p.add(i), e);
            sum += vaddvq_f32(e);
            i += 4;
        }
        while i < n {
            let e = fast_exp(*p.add(i) - m);
            *p.add(i) = e;
            sum += e;
            i += 1;
        }
        let inv = 1.0 / sum;
        let iv = vdupq_n_f32(inv);
        let mut j = 0usize;
        while j + 16 <= n {
            vst1q_f32(p.add(j), vmulq_f32(vld1q_f32(p.add(j)), iv));
            vst1q_f32(p.add(j + 4), vmulq_f32(vld1q_f32(p.add(j + 4)), iv));
            vst1q_f32(p.add(j + 8), vmulq_f32(vld1q_f32(p.add(j + 8)), iv));
            vst1q_f32(p.add(j + 12), vmulq_f32(vld1q_f32(p.add(j + 12)), iv));
            j += 16;
        }
        while j + 4 <= n {
            vst1q_f32(p.add(j), vmulq_f32(vld1q_f32(p.add(j)), iv));
            j += 4;
        }
        while j < n {
            *p.add(j) *= inv;
            j += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut m = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0f32;
        for v in row.iter_mut() {
            let e = fast_exp(*v - m);
            *v = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

pub(crate) fn softmax_last(x: &[f32], rows: usize, n: usize) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(rows * n);
    unsafe {
        out.set_len(rows * n);
    }
    if n == 0 {
        return out;
    }
    for r in 0..rows {
        let src = &x[r * n..(r + 1) * n];
        let dst = &mut out[r * n..(r + 1) * n];
        dst.copy_from_slice(src);
        softmax_row_inplace(dst);
    }
    out
}

/// Scalar reference attention (also used on non-aarch64 hosts).
#[allow(clippy::too_many_arguments)]
fn attention_scalar(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    batch: usize,
    sq: usize,
    sk: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    head_major: bool,
    scores: &mut [f32],
) {
    let hid = heads * head_dim;
    for bi in 0..batch {
        let qb = &q[bi * sq * hid..(bi + 1) * sq * hid];
        let kb = &k[bi * sk * hid..(bi + 1) * sk * hid];
        let vb = &v[bi * sk * hid..(bi + 1) * sk * hid];
        let ob = &mut out[bi * sq * hid..(bi + 1) * sq * hid];
        for h in 0..heads {
            let ho = h * head_dim;
            let (kh, vh): (&[f32], &[f32]) = if head_major {
                (
                    &k[h * sk * head_dim..(h + 1) * sk * head_dim],
                    &v[h * sk * head_dim..(h + 1) * sk * head_dim],
                )
            } else {
                (kb, vb)
            };
            let kstride = if head_major { head_dim } else { hid };
            let kbase = if head_major { 0 } else { ho };
            for s in 0..sq {
                let qrow = &qb[s * hid + ho..s * hid + ho + head_dim];
                let srow = &mut scores[s * sk..(s + 1) * sk];
                for t in 0..sk {
                    let krow = &kh[t * kstride + kbase..t * kstride + kbase + head_dim];
                    let mut acc = 0f32;
                    for d in 0..head_dim {
                        acc += (qrow[d] * scale) * krow[d];
                    }
                    srow[t] = acc;
                }
                softmax_row_inplace(srow);
            }
            for s in 0..sq {
                let srow = &scores[s * sk..(s + 1) * sk];
                let orow = &mut ob[s * hid + ho..s * hid + ho + head_dim];
                for c in 0..head_dim {
                    let mut acc = 0f32;
                    for t in 0..sk {
                        acc += srow[t] * vh[t * kstride + kbase + c];
                    }
                    orow[c] = acc;
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_neon(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    batch: usize,
    sq: usize,
    sk: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    head_major: bool,
    scores: &mut [f32],
) {
    unsafe {

    use std::arch::aarch64::*;
    let hid = heads * head_dim;
    const NB: usize = 16;
    let mut qh = vec![0f32; sq * head_dim];
    let mut kt = vec![0f32; head_dim * NB];
    let kb_rows = (4096 / head_dim.max(1)).clamp(1, 64);
    let mut vtmp = vec![0f32; kb_rows * head_dim];
    let qhp = qh.as_mut_ptr();
    let ktp = kt.as_mut_ptr();
    let vtp = vtmp.as_mut_ptr();
    let scp = scores.as_mut_ptr();
    let outp = out.as_mut_ptr();
    for bi in 0..batch {
        let qb = q.as_ptr().add(bi * sq * hid);
        let kb = k.as_ptr().add(bi * sk * hid);
        let vb = v.as_ptr().add(bi * sk * hid);
        let ob = outp.add(bi * sq * hid);
        for h in 0..heads {
            let ho = h * head_dim;
            // K/V are either row-major [seq][heads*dim] or pre-permuted to
            // head-major [heads][seq][dim] during the MatMul readout.
            let (kbase, vbase, kstride, vstride, kho) = if head_major {
                (
                    kb.add(h * sk * head_dim),
                    vb.add(h * sk * head_dim),
                    head_dim,
                    head_dim,
                    0usize,
                )
            } else {
                (kb, vb, hid, hid, ho)
            };
            let scv = vdupq_n_f32(scale);
            for s in 0..sq {
                let src = qb.add(s * hid + ho);
                let dst = qhp.add(s * head_dim);
                let mut d = 0usize;
                while d + 4 <= head_dim {
                    vst1q_f32(dst.add(d), vmulq_f32(vld1q_f32(src.add(d)), scv));
                    d += 4;
                }
                while d < head_dim {
                    *dst.add(d) = *src.add(d) * scale;
                    d += 1;
                }
            }
            // QK^T, transposing NB key rows at a time into L1-resident kt.
            let mut t0 = 0usize;
            while t0 < sk {
                let nb = NB.min(sk - t0);
                let n4 = nb / 4 * 4;
                let mut tj = 0usize;
                while tj < n4 {
                    let mut d0 = 0usize;
                    while d0 + 4 <= head_dim {
                        let r0 = vld1q_f32(kbase.add((t0 + tj) * kstride + kho + d0));
                        let r1 = vld1q_f32(kbase.add((t0 + tj + 1) * kstride + kho + d0));
                        let r2 = vld1q_f32(kbase.add((t0 + tj + 2) * kstride + kho + d0));
                        let r3 = vld1q_f32(kbase.add((t0 + tj + 3) * kstride + kho + d0));
                        let (o0, o1, o2, o3) = transpose4x4_f32(r0, r1, r2, r3);
                        vst1q_f32(ktp.add(d0 * NB + tj), o0);
                        vst1q_f32(ktp.add((d0 + 1) * NB + tj), o1);
                        vst1q_f32(ktp.add((d0 + 2) * NB + tj), o2);
                        vst1q_f32(ktp.add((d0 + 3) * NB + tj), o3);
                        d0 += 4;
                    }
                    while d0 < head_dim {
                        for r in 0..4 {
                            *ktp.add(d0 * NB + tj + r) =
                                *kbase.add((t0 + tj + r) * kstride + kho + d0);
                        }
                        d0 += 1;
                    }
                    tj += 4;
                }
                while tj < nb {
                    for d in 0..head_dim {
                        *ktp.add(d * NB + tj) =
                            *kbase.add((t0 + tj) * kstride + kho + d);
                    }
                    tj += 1;
                }
                // scores[:, t0..t0+nb] = qh * kt
                let mut i0 = 0usize;
                while i0 + 4 <= sq {
                    let mut j = 0usize;
                    while j + 8 <= nb {
                        let mut c00 = vdupq_n_f32(0.0);
                        let mut c01 = c00;
                        let mut c10 = c00;
                        let mut c11 = c00;
                        let mut c20 = c00;
                        let mut c21 = c00;
                        let mut c30 = c00;
                        let mut c31 = c00;
                        let a0 = qhp.add(i0 * head_dim);
                        let a1 = a0.add(head_dim);
                        let a2 = a0.add(2 * head_dim);
                        let a3 = a0.add(3 * head_dim);
                        let mut kk = 0usize;
                        while kk < head_dim {
                            let bp = ktp.add(kk * NB + j);
                            let b0 = vld1q_f32(bp);
                            let b1 = vld1q_f32(bp.add(4));
                            let av0 = *a0.add(kk);
                            let av1 = *a1.add(kk);
                            let av2 = *a2.add(kk);
                            let av3 = *a3.add(kk);
                            c00 = vfmaq_n_f32(c00, b0, av0);
                            c01 = vfmaq_n_f32(c01, b1, av0);
                            c10 = vfmaq_n_f32(c10, b0, av1);
                            c11 = vfmaq_n_f32(c11, b1, av1);
                            c20 = vfmaq_n_f32(c20, b0, av2);
                            c21 = vfmaq_n_f32(c21, b1, av2);
                            c30 = vfmaq_n_f32(c30, b0, av3);
                            c31 = vfmaq_n_f32(c31, b1, av3);
                            kk += 1;
                        }
                        let d0 = scp.add(i0 * sk + t0 + j);
                        vst1q_f32(d0, c00);
                        vst1q_f32(d0.add(4), c01);
                        let d1 = d0.add(sk);
                        vst1q_f32(d1, c10);
                        vst1q_f32(d1.add(4), c11);
                        let d2 = d1.add(sk);
                        vst1q_f32(d2, c20);
                        vst1q_f32(d2.add(4), c21);
                        let d3 = d2.add(sk);
                        vst1q_f32(d3, c30);
                        vst1q_f32(d3.add(4), c31);
                        j += 8;
                    }
                    while j < nb {
                        for r in 0..4 {
                            let mut acc = 0f32;
                            let ap = qhp.add((i0 + r) * head_dim);
                            for kk in 0..head_dim {
                                acc += *ap.add(kk) * *ktp.add(kk * NB + j);
                            }
                            *scp.add((i0 + r) * sk + t0 + j) = acc;
                        }
                        j += 1;
                    }
                    i0 += 4;
                }
                while i0 < sq {
                    for j in 0..nb {
                        let mut acc = 0f32;
                        let ap = qhp.add(i0 * head_dim);
                        for kk in 0..head_dim {
                            acc += *ap.add(kk) * *ktp.add(kk * NB + j);
                        }
                        *scp.add(i0 * sk + t0 + j) = acc;
                    }
                    i0 += 1;
                }
                t0 += NB;
            }
            // Softmax each query row in place.
            for s in 0..sq {
                let row = std::slice::from_raw_parts_mut(scp.add(s * sk), sk);
                softmax_row_inplace(row);
            }
            // PV: tile k into L1-resident V blocks to avoid strided-B cache
            // conflicts when V is laid out [seq][heads][dim].
            let mut pc = 0usize;
            while pc < sk {
                let nrows = kb_rows.min(sk - pc);
                let vsrc = if head_major {
                    vbase.add(pc * vstride)
                } else {
                    for r in 0..nrows {
                        let src = vbase.add((pc + r) * vstride + ho);
                        let dst = vtp.add(r * head_dim);
                        let mut c = 0usize;
                        while c + 8 <= head_dim {
                            vst1q_f32(dst.add(c), vld1q_f32(src.add(c)));
                            vst1q_f32(dst.add(c + 4), vld1q_f32(src.add(c + 4)));
                            c += 8;
                        }
                        while c + 4 <= head_dim {
                            vst1q_f32(dst.add(c), vld1q_f32(src.add(c)));
                            c += 4;
                        }
                        while c < head_dim {
                            *dst.add(c) = *src.add(c);
                            c += 1;
                        }
                    }
                    vtp
                };
                let first = pc == 0;
                let jend = head_dim / 8 * 8;
                let mut j0 = 0usize;
                while j0 < jend {
                    let mut i0 = 0usize;
                    while i0 + 4 <= sq {
                        let o0 = ob.add((i0 + 0) * hid + ho + j0);
                        let o1 = o0.add(hid);
                        let o2 = o1.add(hid);
                        let o3 = o2.add(hid);
                        let mut c00;
                        let mut c01;
                        let mut c10;
                        let mut c11;
                        let mut c20;
                        let mut c21;
                        let mut c30;
                        let mut c31;
                        if first {
                            c00 = vdupq_n_f32(0.0);
                            c01 = c00;
                            c10 = c00;
                            c11 = c00;
                            c20 = c00;
                            c21 = c00;
                            c30 = c00;
                            c31 = c00;
                        } else {
                            c00 = vld1q_f32(o0);
                            c01 = vld1q_f32(o0.add(4));
                            c10 = vld1q_f32(o1);
                            c11 = vld1q_f32(o1.add(4));
                            c20 = vld1q_f32(o2);
                            c21 = vld1q_f32(o2.add(4));
                            c30 = vld1q_f32(o3);
                            c31 = vld1q_f32(o3.add(4));
                        }
                        let a0 = scp.add((i0 + 0) * sk + pc);
                        let a1 = a0.add(sk);
                        let a2 = a1.add(sk);
                        let a3 = a2.add(sk);
                        let mut kk = 0usize;
                        while kk < nrows {
                            let bp = vsrc.add(kk * head_dim + j0);
                            let b0 = vld1q_f32(bp);
                            let b1 = vld1q_f32(bp.add(4));
                            let av0 = *a0.add(kk);
                            let av1 = *a1.add(kk);
                            let av2 = *a2.add(kk);
                            let av3 = *a3.add(kk);
                            c00 = vfmaq_n_f32(c00, b0, av0);
                            c01 = vfmaq_n_f32(c01, b1, av0);
                            c10 = vfmaq_n_f32(c10, b0, av1);
                            c11 = vfmaq_n_f32(c11, b1, av1);
                            c20 = vfmaq_n_f32(c20, b0, av2);
                            c21 = vfmaq_n_f32(c21, b1, av2);
                            c30 = vfmaq_n_f32(c30, b0, av3);
                            c31 = vfmaq_n_f32(c31, b1, av3);
                            kk += 1;
                        }
                        vst1q_f32(o0, c00);
                        vst1q_f32(o0.add(4), c01);
                        vst1q_f32(o1, c10);
                        vst1q_f32(o1.add(4), c11);
                        vst1q_f32(o2, c20);
                        vst1q_f32(o2.add(4), c21);
                        vst1q_f32(o3, c30);
                        vst1q_f32(o3.add(4), c31);
                        i0 += 4;
                    }
                    while i0 < sq {
                        let orow = ob.add(i0 * hid + ho + j0);
                        let ap = scp.add(i0 * sk + pc);
                        for cc in 0..8 {
                            let mut acc = if first { 0.0 } else { *orow.add(cc) };
                            for kk in 0..nrows {
                                acc += *ap.add(kk) * *vsrc.add(kk * head_dim + j0 + cc);
                            }
                            *orow.add(cc) = acc;
                        }
                        i0 += 1;
                    }
                    j0 += 8;
                }
                // Column tail (head_dim not a multiple of 8).
                let mut j = jend;
                while j < head_dim {
                    for s in 0..sq {
                        let mut acc = if first {
                            0.0
                        } else {
                            *ob.add(s * hid + ho + j)
                        };
                        let ap = scp.add(s * sk + pc);
                        for kk in 0..nrows {
                            acc += *ap.add(kk) * *vsrc.add(kk * head_dim + j);
                        }
                        *ob.add(s * hid + ho + j) = acc;
                    }
                    j += 1;
                }
                pc += nrows;
            }
        }
    }
    }
}

/// Fused multi-head attention: q/k/v are row-major `[batch][seq][heads*dim]`
/// and `out` has the same `[batch][sq][heads*dim]` layout. Scaling is applied
/// once to q (combined q/k scale).
pub(crate) fn attention_f32(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    batch: usize,
    sq: usize,
    sk: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
    head_major: bool,
) {
    let hid = heads * head_dim;
    if batch == 0 || sq == 0 || heads == 0 || head_dim == 0 {
        return;
    }
    if sk == 0 {
        out.fill(0.0);
        return;
    }
    debug_assert_eq!(q.len(), batch * sq * hid);
    debug_assert_eq!(k.len(), batch * sk * hid);
    debug_assert_eq!(v.len(), batch * sk * hid);
    debug_assert_eq!(out.len(), batch * sq * hid);
    let mut scores = vec![0f32; sq * sk];
    #[cfg(target_arch = "aarch64")]
    if head_dim % 4 == 0 {
        unsafe {
            attention_neon(
                q, k, v, out, batch, sq, sk, heads, head_dim, scale, head_major,
                &mut scores,
            );
        }
        return;
    }
    attention_scalar(
        q, k, v, out, batch, sq, sk, heads, head_dim, scale, head_major, &mut scores,
    );
}

#[cfg(target_arch = "aarch64")]
macro_rules! vbin {
    (Add, $a:expr, $b:expr) => {
        std::arch::aarch64::vaddq_f32($a, $b)
    };
    (Sub, $a:expr, $b:expr) => {
        std::arch::aarch64::vsubq_f32($a, $b)
    };
    (Mul, $a:expr, $b:expr) => {
        std::arch::aarch64::vmulq_f32($a, $b)
    };
    (Max, $a:expr, $b:expr) => {
        std::arch::aarch64::vmaxq_f32($a, $b)
    };
    (Div, $a:expr, $b:expr) => {
        std::arch::aarch64::vdivq_f32($a, $b)
    };
}

pub(crate) fn binary_same(op: BinOp, a: &[f32], b: &[f32], o: &mut [f32]) {
    let n = o.len();
    debug_assert!(a.len() == n && b.len() == n);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let op_ptr = o.as_mut_ptr();
        macro_rules! same_arm {
            ($tag:ident) => {{
                let mut i = 0usize;
                while i + 16 <= n {
                    let a0 = vld1q_f32(ap.add(i));
                    let a1 = vld1q_f32(ap.add(i + 4));
                    let a2 = vld1q_f32(ap.add(i + 8));
                    let a3 = vld1q_f32(ap.add(i + 12));
                    let b0 = vld1q_f32(bp.add(i));
                    let b1 = vld1q_f32(bp.add(i + 4));
                    let b2 = vld1q_f32(bp.add(i + 8));
                    let b3 = vld1q_f32(bp.add(i + 12));
                    vst1q_f32(op_ptr.add(i), vbin!($tag, a0, b0));
                    vst1q_f32(op_ptr.add(i + 4), vbin!($tag, a1, b1));
                    vst1q_f32(op_ptr.add(i + 8), vbin!($tag, a2, b2));
                    vst1q_f32(op_ptr.add(i + 12), vbin!($tag, a3, b3));
                    i += 16;
                }
                while i + 4 <= n {
                    vst1q_f32(
                        op_ptr.add(i),
                        vbin!($tag, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))),
                    );
                    i += 4;
                }
                while i < n {
                    *op_ptr.add(i) = scalar_bin(op, *ap.add(i), *bp.add(i));
                    i += 1;
                }
            }};
        }
        match op {
            BinOp::Add => same_arm!(Add),
            BinOp::Sub => same_arm!(Sub),
            BinOp::Mul => same_arm!(Mul),
            BinOp::Max => same_arm!(Max),
            BinOp::Div => same_arm!(Div),
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    match op {
        BinOp::Add => {
            for i in 0..n {
                o[i] = a[i] + b[i];
            }
        }
        BinOp::Sub => {
            for i in 0..n {
                o[i] = a[i] - b[i];
            }
        }
        BinOp::Mul => {
            for i in 0..n {
                o[i] = a[i] * b[i];
            }
        }
        BinOp::Max => {
            for i in 0..n {
                o[i] = a[i].max(b[i]);
            }
        }
        BinOp::Div => {
            for i in 0..n {
                o[i] = a[i] / b[i];
            }
        }
    }
}

pub(crate) fn binary_scalar_right(op: BinOp, a: &[f32], s: f32, o: &mut [f32]) {
    let n = o.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ap = a.as_ptr();
        let op_ptr = o.as_mut_ptr();
        let sv = vdupq_n_f32(s);
        macro_rules! sr_arm {
            ($tag:ident) => {{
                let mut i = 0usize;
                while i + 16 <= n {
                    let a0 = vld1q_f32(ap.add(i));
                    let a1 = vld1q_f32(ap.add(i + 4));
                    let a2 = vld1q_f32(ap.add(i + 8));
                    let a3 = vld1q_f32(ap.add(i + 12));
                    vst1q_f32(op_ptr.add(i), vbin!($tag, a0, sv));
                    vst1q_f32(op_ptr.add(i + 4), vbin!($tag, a1, sv));
                    vst1q_f32(op_ptr.add(i + 8), vbin!($tag, a2, sv));
                    vst1q_f32(op_ptr.add(i + 12), vbin!($tag, a3, sv));
                    i += 16;
                }
                while i + 4 <= n {
                    vst1q_f32(op_ptr.add(i), vbin!($tag, vld1q_f32(ap.add(i)), sv));
                    i += 4;
                }
                while i < n {
                    *op_ptr.add(i) = scalar_bin(op, *ap.add(i), s);
                    i += 1;
                }
            }};
        }
        match op {
            BinOp::Add => sr_arm!(Add),
            BinOp::Sub => sr_arm!(Sub),
            BinOp::Mul => sr_arm!(Mul),
            BinOp::Max => sr_arm!(Max),
            BinOp::Div => sr_arm!(Div),
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        o[i] = scalar_bin(op, a[i], s);
    }
}

pub(crate) fn binary_scalar_left(op: BinOp, s: f32, b: &[f32], o: &mut [f32]) {
    let n = o.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let bp = b.as_ptr();
        let op_ptr = o.as_mut_ptr();
        let sv = vdupq_n_f32(s);
        macro_rules! sl_arm {
            ($tag:ident) => {{
                let mut i = 0usize;
                while i + 16 <= n {
                    let b0 = vld1q_f32(bp.add(i));
                    let b1 = vld1q_f32(bp.add(i + 4));
                    let b2 = vld1q_f32(bp.add(i + 8));
                    let b3 = vld1q_f32(bp.add(i + 12));
                    vst1q_f32(op_ptr.add(i), vbin!($tag, sv, b0));
                    vst1q_f32(op_ptr.add(i + 4), vbin!($tag, sv, b1));
                    vst1q_f32(op_ptr.add(i + 8), vbin!($tag, sv, b2));
                    vst1q_f32(op_ptr.add(i + 12), vbin!($tag, sv, b3));
                    i += 16;
                }
                while i + 4 <= n {
                    vst1q_f32(op_ptr.add(i), vbin!($tag, sv, vld1q_f32(bp.add(i))));
                    i += 4;
                }
                while i < n {
                    *op_ptr.add(i) = scalar_bin(op, s, *bp.add(i));
                    i += 1;
                }
            }};
        }
        match op {
            BinOp::Add => sl_arm!(Add),
            BinOp::Sub => sl_arm!(Sub),
            BinOp::Mul => sl_arm!(Mul),
            BinOp::Max => sl_arm!(Max),
            BinOp::Div => sl_arm!(Div),
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        o[i] = scalar_bin(op, s, b[i]);
    }
}

fn broadcast_strides(dims: &[usize], out: &[usize]) -> Vec<usize> {
    let rank = out.len();
    let pad = rank.saturating_sub(dims.len());
    let mut st = vec![0usize; rank];
    let mut s = 1usize;
    for i in (0..rank).rev() {
        let d = if i < pad { 1 } else { dims[i - pad] };
        st[i] = if d == 1 { 0 } else { s };
        s *= d;
    }
    st
}

/// Numpy-style broadcast binary op with a fast path for contiguous rows in the
/// innermost dimension (the common case for NCHW tensors).
pub(crate) fn binary_broadcast(
    op: BinOp,
    a: &[f32],
    ad: &[usize],
    b: &[f32],
    bd: &[usize],
) -> io::Result<Vec<f32>> {
    if ad == bd {
        let n = a.len();
        let mut out = vec![0f32; n];
        if a.len() == b.len() {
            match op {
                BinOp::Add => binary_same(op, a, b, &mut out),
                _ => binary_same(op, a, b, &mut out),
            }
            return Ok(out);
        }
    }
    if b.len() == 1 {
        let total: usize = ad.iter().product();
        let mut out = vec![0f32; total];
        binary_scalar_right(op, a, b[0], &mut out);
        return Ok(out);
    }
    if a.len() == 1 {
        let total: usize = bd.iter().product();
        let mut out = vec![0f32; total];
        binary_scalar_left(op, a[0], b, &mut out);
        return Ok(out);
    }
    let rank = ad.len().max(bd.len());
    let mut ai = vec![1usize; rank];
    let mut bi = vec![1usize; rank];
    ai[rank - ad.len()..].copy_from_slice(ad);
    bi[rank - bd.len()..].copy_from_slice(bd);
    let mut od = vec![1usize; rank];
    for i in 0..rank {
        if ai[i] != bi[i] && ai[i] != 1 && bi[i] != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "incompatible broadcast dims",
            ));
        }
        od[i] = ai[i].max(bi[i]);
    }
    let total: usize = od.iter().product();
    if total == 0 {
        return Ok(Vec::new());
    }
    if rank == 0 {
        return Ok(vec![scalar_bin(op, a[0], b[0])]);
    }
    let ast = broadcast_strides(ad, &od);
    let bst = broadcast_strides(bd, &od);
    let last = rank - 1;
    let inner = od[last];
    let outer: usize = od[..last].iter().product();
    let a_inner = ast[last] != 0;
    let b_inner = bst[last] != 0;
    let mut out = vec![0f32; total];
    let mut cnt = vec![0usize; last];
    let mut a_off = 0usize;
    let mut b_off = 0usize;
    for o in 0..outer {
        let od_slice = &mut out[o * inner..(o + 1) * inner];
        match (a_inner, b_inner) {
            (true, true) => binary_same(
                op,
                &a[a_off..a_off + inner],
                &b[b_off..b_off + inner],
                od_slice,
            ),
            (true, false) => binary_scalar_right(op, &a[a_off..a_off + inner], b[b_off], od_slice),
            (false, true) => binary_scalar_left(op, a[a_off], &b[b_off..b_off + inner], od_slice),
            (false, false) => {
                let v = scalar_bin(op, a[a_off], b[b_off]);
                for x in od_slice.iter_mut() { *x = v; }
            }
        }
        for d in (0..last).rev() {
            cnt[d] += 1;
            a_off += ast[d];
            b_off += bst[d];
            if cnt[d] < od[d] {
                break;
            }
            cnt[d] = 0;
            a_off -= od[d] * ast[d];
            b_off -= od[d] * bst[d];
        }
    }
    Ok(out)
}

pub(crate) fn square_slice(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = vld1q_f32(p.add(i));
            let v1 = vld1q_f32(p.add(i + 4));
            let v2 = vld1q_f32(p.add(i + 8));
            let v3 = vld1q_f32(p.add(i + 12));
            vst1q_f32(q.add(i), vmulq_f32(v0, v0));
            vst1q_f32(q.add(i + 4), vmulq_f32(v1, v1));
            vst1q_f32(q.add(i + 8), vmulq_f32(v2, v2));
            vst1q_f32(q.add(i + 12), vmulq_f32(v3, v3));
            i += 16;
        }
        while i + 4 <= n {
            let v = vld1q_f32(p.add(i));
            vst1q_f32(q.add(i), vmulq_f32(v, v));
            i += 4;
        }
        while i < n {
            *q.add(i) = *p.add(i) * *p.add(i);
            i += 1;
        }
        return out;
    }
    #[allow(unreachable_code)]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v * v;
    }
    out
}

/// Elementwise square root.
#[allow(dead_code)]
pub(crate) fn sqrt_slice(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            vst1q_f32(q.add(i), vsqrtq_f32(vld1q_f32(p.add(i))));
            vst1q_f32(q.add(i + 4), vsqrtq_f32(vld1q_f32(p.add(i + 4))));
            vst1q_f32(q.add(i + 8), vsqrtq_f32(vld1q_f32(p.add(i + 8))));
            vst1q_f32(q.add(i + 12), vsqrtq_f32(vld1q_f32(p.add(i + 12))));
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(q.add(i), vsqrtq_f32(vld1q_f32(p.add(i))));
            i += 4;
        }
        while i < n {
            *q.add(i) = (*p.add(i)).sqrt();
            i += 1;
        }
        return out;
    }
    #[allow(unreachable_code)]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v.sqrt();
    }
    out
}

pub(crate) fn clip_slice(x: &[f32], lo: f32, hi: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let lov = vdupq_n_f32(lo);
        let hiv = vdupq_n_f32(hi);
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = vminq_f32(vmaxq_f32(vld1q_f32(p.add(i)), lov), hiv);
            let v1 = vminq_f32(vmaxq_f32(vld1q_f32(p.add(i + 4)), lov), hiv);
            let v2 = vminq_f32(vmaxq_f32(vld1q_f32(p.add(i + 8)), lov), hiv);
            let v3 = vminq_f32(vmaxq_f32(vld1q_f32(p.add(i + 12)), lov), hiv);
            vst1q_f32(q.add(i), v0);
            vst1q_f32(q.add(i + 4), v1);
            vst1q_f32(q.add(i + 8), v2);
            vst1q_f32(q.add(i + 12), v3);
            i += 16;
        }
        while i + 4 <= n {
            let v = vminq_f32(vmaxq_f32(vld1q_f32(p.add(i)), lov), hiv);
            vst1q_f32(q.add(i), v);
            i += 4;
        }
        while i < n {
            *q.add(i) = (*p.add(i)).clamp(lo, hi);
            i += 1;
        }
        return out;
    }
    #[allow(unreachable_code)]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v.clamp(lo, hi);
    }
    out
}

/// Fused Paddle HardSwish block:
/// `y = ((x * mul_in + add_in) * clamp(x * mul_in + add_in + shift, lo, hi) / div) * mul_out + add_out`.
/// Evaluated with the same per-operation fp32 rounding order as the unfused
/// scalar ops (reciprocal multiply for the constant divisor).
#[allow(clippy::too_many_arguments)]
pub(crate) fn hardswish_affine(
    x: &[f32],
    mul_in: f32,
    add_in: f32,
    shift: f32,
    lo: f32,
    hi: f32,
    div: f32,
    mul_out: f32,
    add_out: f32,
) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![0f32; n];
    let inv_div = 1.0 / div;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let va = vdupq_n_f32(mul_in);
        let vb = vdupq_n_f32(add_in);
        let vs = vdupq_n_f32(shift);
        let vlo = vdupq_n_f32(lo);
        let vhi = vdupq_n_f32(hi);
        let vinv = vdupq_n_f32(inv_div);
        let vc = vdupq_n_f32(mul_out);
        let vd = vdupq_n_f32(add_out);
        let mut i = 0usize;
        while i + 16 <= n {
            let x0 = vld1q_f32(p.add(i));
            let x1 = vld1q_f32(p.add(i + 4));
            let x2 = vld1q_f32(p.add(i + 8));
            let x3 = vld1q_f32(p.add(i + 12));
            let v0 = vaddq_f32(vmulq_f32(x0, va), vb);
            let v1 = vaddq_f32(vmulq_f32(x1, va), vb);
            let v2 = vaddq_f32(vmulq_f32(x2, va), vb);
            let v3 = vaddq_f32(vmulq_f32(x3, va), vb);
            let t0 = vminq_f32(vmaxq_f32(vaddq_f32(v0, vs), vlo), vhi);
            let t1 = vminq_f32(vmaxq_f32(vaddq_f32(v1, vs), vlo), vhi);
            let t2 = vminq_f32(vmaxq_f32(vaddq_f32(v2, vs), vlo), vhi);
            let t3 = vminq_f32(vmaxq_f32(vaddq_f32(v3, vs), vlo), vhi);
            let r0 = vaddq_f32(vmulq_f32(vmulq_f32(vmulq_f32(v0, t0), vinv), vc), vd);
            let r1 = vaddq_f32(vmulq_f32(vmulq_f32(vmulq_f32(v1, t1), vinv), vc), vd);
            let r2 = vaddq_f32(vmulq_f32(vmulq_f32(vmulq_f32(v2, t2), vinv), vc), vd);
            let r3 = vaddq_f32(vmulq_f32(vmulq_f32(vmulq_f32(v3, t3), vinv), vc), vd);
            vst1q_f32(q.add(i), r0);
            vst1q_f32(q.add(i + 4), r1);
            vst1q_f32(q.add(i + 8), r2);
            vst1q_f32(q.add(i + 12), r3);
            i += 16;
        }
        while i + 4 <= n {
            let v = vaddq_f32(vmulq_f32(vld1q_f32(p.add(i)), va), vb);
            let t = vminq_f32(vmaxq_f32(vaddq_f32(v, vs), vlo), vhi);
            let r = vaddq_f32(vmulq_f32(vmulq_f32(vmulq_f32(v, t), vinv), vc), vd);
            vst1q_f32(q.add(i), r);
            i += 4;
        }
        while i < n {
            let v = *p.add(i) * mul_in + add_in;
            let t = (v + shift).clamp(lo, hi);
            *q.add(i) = ((v * t) * inv_div) * mul_out + add_out;
            i += 1;
        }
        return out;
    }
    #[allow(unreachable_code)]
    for (o, &xv) in out.iter_mut().zip(x.iter()) {
        let v = xv * mul_in + add_in;
        let t = (v + shift).clamp(lo, hi);
        *o = ((v * t) * inv_div) * mul_out + add_out;
    }
    out
}

/// Constant-zero ONNX Pad with contiguous inner-dimension row copies.
pub(crate) fn pad_zero_f32(
    x: &[f32],
    dims: &[usize],
    pads: &[usize],
    out_dims: &[usize],
) -> Vec<f32> {
    let rank = dims.len();
    let total_out: usize = out_dims.iter().product();
    let mut out = vec![0f32; total_out];
    if rank == 0 || x.is_empty() {
        return out;
    }
    let outer = dims[..rank - 1].iter().product::<usize>().max(1);
    let inner = dims[rank - 1];
    let inner_pad = pads[rank - 1];
    let mut src_st = vec![1usize; rank];
    let mut dst_st = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        src_st[i] = src_st[i + 1] * dims[i + 1];
        dst_st[i] = dst_st[i + 1] * out_dims[i + 1];
    }
    if rank == 1 {
        out[inner_pad..inner_pad + inner].copy_from_slice(x);
        return out;
    }
    let mut cnt = vec![0usize; rank - 1];
    for _ in 0..outer {
        let mut sb = 0usize;
        let mut db = inner_pad;
        for d in 0..rank - 1 {
            sb += cnt[d] * src_st[d];
            db += (cnt[d] + pads[d]) * dst_st[d];
        }
        out[db..db + inner].copy_from_slice(&x[sb..sb + inner]);
        for d in (0..rank - 1).rev() {
            cnt[d] += 1;
            if cnt[d] < dims[d] {
                break;
            }
            cnt[d] = 0;
        }
    }
    out
}

pub(crate) fn leaky_relu(x: &[f32], alpha: f32) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![0f32; n];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let z = vdupq_n_f32(0.0);
        let av = vdupq_n_f32(alpha);
        macro_rules! lr {
            ($v:expr) => {
                vaddq_f32(vmaxq_f32($v, z), vmulq_f32(vminq_f32($v, z), av))
            };
        }
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = vld1q_f32(p.add(i));
            let v1 = vld1q_f32(p.add(i + 4));
            let v2 = vld1q_f32(p.add(i + 8));
            let v3 = vld1q_f32(p.add(i + 12));
            vst1q_f32(q.add(i), lr!(v0));
            vst1q_f32(q.add(i + 4), lr!(v1));
            vst1q_f32(q.add(i + 8), lr!(v2));
            vst1q_f32(q.add(i + 12), lr!(v3));
            i += 16;
        }
        while i + 4 <= n {
            let v = vld1q_f32(p.add(i));
            vst1q_f32(q.add(i), lr!(v));
            i += 4;
        }
        while i < n {
            let v = *p.add(i);
            *q.add(i) = v.max(0.0) + alpha * v.min(0.0);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v.max(0.0) + alpha * v.min(0.0);
    }
    out
}

pub(crate) fn leaky_relu_inplace(x: &mut [f32], alpha: f32) {
    let n = x.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let p = x.as_mut_ptr();
        let z = vdupq_n_f32(0.0);
        let av = vdupq_n_f32(alpha);
        let mut i = 0usize;
        while i + 16 <= n {
            let v0 = vld1q_f32(p.add(i));
            let v1 = vld1q_f32(p.add(i + 4));
            let v2 = vld1q_f32(p.add(i + 8));
            let v3 = vld1q_f32(p.add(i + 12));
            vst1q_f32(p.add(i), vbslq_f32(vcltq_f32(v0, z), vmulq_f32(v0, av), v0));
            vst1q_f32(p.add(i + 4), vbslq_f32(vcltq_f32(v1, z), vmulq_f32(v1, av), v1));
            vst1q_f32(p.add(i + 8), vbslq_f32(vcltq_f32(v2, z), vmulq_f32(v2, av), v2));
            vst1q_f32(p.add(i + 12), vbslq_f32(vcltq_f32(v3, z), vmulq_f32(v3, av), v3));
            i += 16;
        }
        while i + 4 <= n {
            let v = vld1q_f32(p.add(i));
            vst1q_f32(p.add(i), vbslq_f32(vcltq_f32(v, z), vmulq_f32(v, av), v));
            i += 4;
        }
        while i < n {
            let v = *p.add(i);
            if v < 0.0 {
                *p.add(i) = v * alpha;
            }
            i += 1;
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= alpha;
        }
    }
}

/// Add `A (m x k) * B (k x n)` into `C (m x n)`.
pub(crate) fn matmul_f32_add(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        matmul_f32_add_neon(a, b, c, m, k, n);
    }
    #[cfg(not(target_arch = "aarch64"))]
    matmul_f32_add_portable(a, b, c, m, k, n);
}

/// Batched contiguous `C[b] += A[b] (m x k) * B[b] (k x n)`.
#[allow(dead_code)]
pub(crate) fn matmul_f32_batched(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!(a.len(), batch * m * k);
    debug_assert_eq!(b.len(), batch * k * n);
    debug_assert_eq!(c.len(), batch * m * n);
    if batch == 0 || m == 0 || n == 0 || k == 0 {
        return;
    }
    let aik = m * k;
    let bkn = k * n;
    let cmn = m * n;
    if batch == 1 {
        matmul_f32_add(a, b, c, m, k, n);
        return;
    }
    for bi in 0..batch {
        matmul_f32_add(
            &a[bi * aik..(bi + 1) * aik],
            &b[bi * bkn..(bi + 1) * bkn],
            &mut c[bi * cmn..(bi + 1) * cmn],
            m,
            k,
            n,
        );
    }
}

#[cfg(target_arch = "aarch64")]
macro_rules! small_m_kernel {
    ($name:ident, $mr:literal, $nv:literal) => {
        unsafe fn $name(a: *const f32, b: *const f32, c: *mut f32, k: usize, n: usize) {
            use std::arch::aarch64::*;
            unsafe {
                let nb = $nv * 4;
                let mut j = 0usize;
                while j + nb <= n {
                    let mut acc = [[vdupq_n_f32(0.0); $nv]; $mr];
                    for r in 0..$mr {
                        for v in 0..$nv {
                            acc[r][v] = vld1q_f32(c.add(r * n + j + v * 4));
                        }
                    }
                    let mut kk = 0usize;
                    while kk < k {
                        let mut av = [0f32; $mr];
                        for r in 0..$mr {
                            av[r] = *a.add(r * k + kk);
                        }
                        let bp = b.add(kk * n + j);
                        for v in 0..$nv {
                            let bv = vld1q_f32(bp.add(v * 4));
                            for r in 0..$mr {
                                acc[r][v] = vfmaq_n_f32(acc[r][v], bv, av[r]);
                            }
                        }
                        kk += 1;
                    }
                    for r in 0..$mr {
                        for v in 0..$nv {
                            vst1q_f32(c.add(r * n + j + v * 4), acc[r][v]);
                        }
                    }
                    j += nb;
                }
                while j + 4 <= n {
                    let mut lo = [vdupq_n_f32(0.0); $mr];
                    let mut hi = [vdupq_n_f32(0.0); $mr];
                    for r in 0..$mr {
                        lo[r] = vld1q_f32(c.add(r * n + j));
                    }
                    let mut kk = 0usize;
                    while kk + 2 <= k {
                        let b0 = vld1q_f32(b.add(kk * n + j));
                        let b1 = vld1q_f32(b.add((kk + 1) * n + j));
                        for r in 0..$mr {
                            lo[r] = vfmaq_n_f32(lo[r], b0, *a.add(r * k + kk));
                            hi[r] = vfmaq_n_f32(hi[r], b1, *a.add(r * k + kk + 1));
                        }
                        kk += 2;
                    }
                    for r in 0..$mr {
                        let mut acc = vaddq_f32(lo[r], hi[r]);
                        if kk < k {
                            let bv = vld1q_f32(b.add(kk * n + j));
                            acc = vfmaq_n_f32(acc, bv, *a.add(r * k + kk));
                        }
                        vst1q_f32(c.add(r * n + j), acc);
                    }
                    j += 4;
                }
                while j < n {
                    for r in 0..$mr {
                        let mut s = *c.add(r * n + j);
                        let mut kk = 0usize;
                        while kk < k {
                            s += *a.add(r * k + kk) * *b.add(kk * n + j);
                            kk += 1;
                        }
                        *c.add(r * n + j) = s;
                    }
                    j += 1;
                }
            }
        }
    };
}

#[cfg(target_arch = "aarch64")]
small_m_kernel!(gemm_small_m1, 1, 8);
#[cfg(target_arch = "aarch64")]
small_m_kernel!(gemm_small_m2, 2, 4);
#[cfg(target_arch = "aarch64")]
small_m_kernel!(gemm_small_m3, 3, 4);

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn gemm_tile_4x16(
    ap: *const f32,
    bp: *const f32,
    cp: *mut f32,
    k_stride: usize,
    n: usize,
    k0: usize,
    k1: usize,
) {
    use std::arch::aarch64::*;
    unsafe {
        let cp0 = cp;
        let cp1 = cp.add(n);
        let cp2 = cp.add(2 * n);
        let cp3 = cp.add(3 * n);
        let mut c00 = vld1q_f32(cp0);
        let mut c01 = vld1q_f32(cp0.add(4));
        let mut c02 = vld1q_f32(cp0.add(8));
        let mut c03 = vld1q_f32(cp0.add(12));
        let mut c10 = vld1q_f32(cp1);
        let mut c11 = vld1q_f32(cp1.add(4));
        let mut c12 = vld1q_f32(cp1.add(8));
        let mut c13 = vld1q_f32(cp1.add(12));
        let mut c20 = vld1q_f32(cp2);
        let mut c21 = vld1q_f32(cp2.add(4));
        let mut c22 = vld1q_f32(cp2.add(8));
        let mut c23 = vld1q_f32(cp2.add(12));
        let mut c30 = vld1q_f32(cp3);
        let mut c31 = vld1q_f32(cp3.add(4));
        let mut c32 = vld1q_f32(cp3.add(8));
        let mut c33 = vld1q_f32(cp3.add(12));
        let mut kk = k0;
        while kk < k1 {
            let bpk = bp.add(kk * n);
            let av0 = *ap.add(kk);
            let av1 = *ap.add(k_stride + kk);
            let av2 = *ap.add(2 * k_stride + kk);
            let av3 = *ap.add(3 * k_stride + kk);
            let b0 = vld1q_f32(bpk);
            c00 = vfmaq_n_f32(c00, b0, av0);
            c10 = vfmaq_n_f32(c10, b0, av1);
            c20 = vfmaq_n_f32(c20, b0, av2);
            c30 = vfmaq_n_f32(c30, b0, av3);
            let b1 = vld1q_f32(bpk.add(4));
            c01 = vfmaq_n_f32(c01, b1, av0);
            c11 = vfmaq_n_f32(c11, b1, av1);
            c21 = vfmaq_n_f32(c21, b1, av2);
            c31 = vfmaq_n_f32(c31, b1, av3);
            let b2 = vld1q_f32(bpk.add(8));
            c02 = vfmaq_n_f32(c02, b2, av0);
            c12 = vfmaq_n_f32(c12, b2, av1);
            c22 = vfmaq_n_f32(c22, b2, av2);
            c32 = vfmaq_n_f32(c32, b2, av3);
            let b3 = vld1q_f32(bpk.add(12));
            c03 = vfmaq_n_f32(c03, b3, av0);
            c13 = vfmaq_n_f32(c13, b3, av1);
            c23 = vfmaq_n_f32(c23, b3, av2);
            c33 = vfmaq_n_f32(c33, b3, av3);
            kk += 1;
        }
        vst1q_f32(cp0, c00);
        vst1q_f32(cp0.add(4), c01);
        vst1q_f32(cp0.add(8), c02);
        vst1q_f32(cp0.add(12), c03);
        vst1q_f32(cp1, c10);
        vst1q_f32(cp1.add(4), c11);
        vst1q_f32(cp1.add(8), c12);
        vst1q_f32(cp1.add(12), c13);
        vst1q_f32(cp2, c20);
        vst1q_f32(cp2.add(4), c21);
        vst1q_f32(cp2.add(8), c22);
        vst1q_f32(cp2.add(12), c23);
        vst1q_f32(cp3, c30);
        vst1q_f32(cp3.add(4), c31);
        vst1q_f32(cp3.add(8), c32);
        vst1q_f32(cp3.add(12), c33);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn gemm_tile_4x4(
    ap: *const f32,
    bp: *const f32,
    cp: *mut f32,
    k_stride: usize,
    n: usize,
    k0: usize,
    k1: usize,
) {
    use std::arch::aarch64::*;
    unsafe {
        let cp0 = cp;
        let cp1 = cp.add(n);
        let cp2 = cp.add(2 * n);
        let cp3 = cp.add(3 * n);
        let mut c0 = vld1q_f32(cp0);
        let mut c1 = vld1q_f32(cp1);
        let mut c2 = vld1q_f32(cp2);
        let mut c3 = vld1q_f32(cp3);
        let mut kk = k0;
        while kk < k1 {
            let b0 = vld1q_f32(bp.add(kk * n));
            c0 = vfmaq_n_f32(c0, b0, *ap.add(kk));
            c1 = vfmaq_n_f32(c1, b0, *ap.add(k_stride + kk));
            c2 = vfmaq_n_f32(c2, b0, *ap.add(2 * k_stride + kk));
            c3 = vfmaq_n_f32(c3, b0, *ap.add(3 * k_stride + kk));
            kk += 1;
        }
        vst1q_f32(cp0, c0);
        vst1q_f32(cp1, c1);
        vst1q_f32(cp2, c2);
        vst1q_f32(cp3, c3);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn gemm_tile_4x_tail(
    ap: *const f32,
    bp: *const f32,
    cp: *mut f32,
    k_stride: usize,
    n: usize,
    k0: usize,
    k1: usize,
    cols: usize,
) {
    unsafe {
        for t in 0..cols {
            let mut s0 = *cp.add(t);
            let mut s1 = *cp.add(n + t);
            let mut s2 = *cp.add(2 * n + t);
            let mut s3 = *cp.add(3 * n + t);
            let mut kk = k0;
            while kk < k1 {
                let bv = *bp.add(kk * n + t);
                s0 += *ap.add(kk) * bv;
                s1 += *ap.add(k_stride + kk) * bv;
                s2 += *ap.add(2 * k_stride + kk) * bv;
                s3 += *ap.add(3 * k_stride + kk) * bv;
                kk += 1;
            }
            *cp.add(t) = s0;
            *cp.add(n + t) = s1;
            *cp.add(2 * n + t) = s2;
            *cp.add(3 * n + t) = s3;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn matmul_f32_add_neon(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    unsafe {
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let cp = c.as_mut_ptr();
        let m4 = m & !3;
        if m4 > 0 {
            const MB: usize = 64;
            const NB: usize = 64;
            const KB: usize = 64;
            let mut ic = 0usize;
            while ic < m4 {
                let i_end = (ic + MB).min(m4);
                let mut jc0 = 0usize;
                while jc0 < n {
                    let j_end = (jc0 + NB).min(n);
                    let mut pc = 0usize;
                    while pc < k {
                        let k_end = (pc + KB).min(k);
                        let mut jc = jc0;
                        while jc < j_end {
                            let rem = j_end - jc;
                            let mut i = ic;
                            if rem >= 16 {
                                while i < i_end {
                                    gemm_tile_4x16(
                                        ap.add(i * k),
                                        bp.add(jc),
                                        cp.add(i * n + jc),
                                        k,
                                        n,
                                        pc,
                                        k_end,
                                    );
                                    i += 4;
                                }
                                jc += 16;
                            } else if rem >= 4 {
                                while i < i_end {
                                    gemm_tile_4x4(
                                        ap.add(i * k),
                                        bp.add(jc),
                                        cp.add(i * n + jc),
                                        k,
                                        n,
                                        pc,
                                        k_end,
                                    );
                                    i += 4;
                                }
                                jc += 4;
                            } else {
                                while i < i_end {
                                    gemm_tile_4x_tail(
                                        ap.add(i * k),
                                        bp.add(jc),
                                        cp.add(i * n + jc),
                                        k,
                                        n,
                                        pc,
                                        k_end,
                                        rem,
                                    );
                                    i += 4;
                                }
                                jc = j_end;
                            }
                        }
                        pc = k_end;
                    }
                    jc0 = j_end;
                }
                ic = i_end;
            }
        }
        let tail = m - m4;
        if tail > 0 {
            let ap = ap.add(m4 * k);
            let cp = cp.add(m4 * n);
            if tail == 1 {
                gemm_small_m1(ap, bp, cp, k, n);
            } else if tail == 2 {
                gemm_small_m2(ap, bp, cp, k, n);
            } else {
                gemm_small_m3(ap, bp, cp, k, n);
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn matmul_f32_add_portable(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    const MB: usize = 64;
    const NB: usize = 64;
    const KB: usize = 64;
    let mut ic = 0usize;
    while ic < m {
        let i_end = (ic + MB).min(m);
        let mut jc0 = 0usize;
        while jc0 < n {
            let j_end = (jc0 + NB).min(n);
            let mut pc = 0usize;
            while pc < k {
                let k_end = (pc + KB).min(k);
                for i in ic..i_end {
                    let abase = i * k;
                    let cbase = i * n;
                    for kk in pc..k_end {
                        let av = a[abase + kk];
                        let bbase = kk * n;
                        for j in jc0..j_end {
                            c[cbase + j] += av * b[bbase + j];
                        }
                    }
                }
                pc = k_end;
            }
            jc0 = j_end;
        }
        ic = i_end;
    }
}

pub(crate) fn matmul_f32(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    matmul_f32_add(a, b, &mut c, m, k, n);
    c
}

/// CPU ConvTranspose (rank 3/4): decompose each kernel tap into a GEMM
/// `W_tap[oc, ic] * X[ic, pos]` and scatter-add into the output.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose_f32(
    x: &[f32],
    x_dims: &[usize],
    weight: &[f32],
    bias: Option<&[f32]>,
    groups: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out_dims: &[usize],
) -> Vec<f32> {
    let n = x_dims[0];
    let in_c = x_dims[1];
    let (in_h, in_w) = if x_dims.len() == 3 {
        (1usize, x_dims[2])
    } else {
        (x_dims[2], x_dims[3])
    };
    let out_c = out_dims[1];
    let in_per_g = in_c / groups;
    let out_per_g = out_c / groups;
    let l = in_h * in_w;
    let out_plane = out_h * out_w;
    let mut out = vec![0f32; n * out_c * out_plane];
    let mut w_tap = vec![0f32; out_per_g * in_per_g];
    let mut c_tap = vec![0f32; out_per_g * l];
    for ni in 0..n {
        for g in 0..groups {
            let x_base = (ni * in_c + g * in_per_g) * l;
            let xs = &x[x_base..x_base + in_per_g * l];
            let out_base = (ni * out_c + g * out_per_g) * out_plane;
            for ky in 0..kh {
                for kx in 0..kw {
                    // Build W_tap[oc, ic] from ONNX layout [ic][oc][kh][kw].
                    for ic in 0..in_per_g {
                        let ic_g = g * in_per_g + ic;
                        for oc in 0..out_per_g {
                            w_tap[oc * in_per_g + ic] = weight
                                [((ic_g * out_per_g + oc) * kh + ky) * kw + kx];
                        }
                    }
                    c_tap.fill(0.0);
                    matmul_f32_add(
                        &w_tap[..out_per_g * in_per_g],
                        &xs[..in_per_g * l],
                        &mut c_tap[..out_per_g * l],
                        out_per_g,
                        in_per_g,
                        l,
                    );
                    // Scatter-add this tap into the strided output positions.
                    for iy in 0..in_h {
                        let oy = iy * stride_h + ky;
                        if oy < pad_top || oy - pad_top >= out_h {
                            continue;
                        }
                        let oy = oy - pad_top;
                        for ix in 0..in_w {
                            let ox = ix * stride_w + kx;
                            if ox < pad_left || ox - pad_left >= out_w {
                                continue;
                            }
                            let ox = ox - pad_left;
                            let oi = oy * out_w + ox;
                            let ii = iy * in_w + ix;
                            for oc in 0..out_per_g {
                                out[out_base + oc * out_plane + oi] +=
                                    c_tap[oc * l + ii];
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(b) = bias {
        for ni in 0..n {
            for oc in 0..out_c {
                let bv = b.get(oc).copied().unwrap_or(0.0);
                let base = (ni * out_c + oc) * out_plane;
                for v in &mut out[base..base + out_plane] {
                    *v += bv;
                }
            }
        }
    }
    out
}

/// Quantize a row-major `[k][n]` f32 weight matrix to per-column symmetric
/// int8 and pack it for the dotprod kernel: four output columns share a
/// 16-byte vector (4 k-values x 4 columns), groups ordered `[jgroup][kgroup]`.
pub(crate) fn q8_pack_weight(w: &[f32], k: usize, n: usize) -> (Vec<i8>, Vec<f32>) {
    let ng = n.div_ceil(4);
    let kg = k.div_ceil(4);
    let mut bq = vec![0i8; ng * kg * 16];
    let mut scales = vec![0f32; ng * 4];
    for j in 0..n {
        let mut mx = 0f32;
        for i in 0..k {
            let v = w[i * n + j].abs();
            if v > mx {
                mx = v;
            }
        }
        let s = if mx > 0.0 { mx / 127.0 } else { 0.0 };
        scales[j] = s;
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        let jg = j / 4;
        let lane = j % 4;
        for i in 0..k {
            let q = (w[i * n + j] * inv).round().clamp(-127.0, 127.0) as i8;
            let g = i / 4;
            let t = i % 4;
            bq[(jg * kg + g) * 16 + lane * 4 + t] = q;
        }
    }
    (bq, scales)
}

/// int8-weight GEMM: `A (m x k, f32) * Bq (k x n, per-column int8)` -> f32.
pub(crate) fn matmul_q8(
    a: &[f32],
    m: usize,
    bq: &[i8],
    scales: &[f32],
    k: usize,
    n: usize,
    bias: &[f32],
) -> Vec<f32> {
    let kg = k.div_ceil(4);
    let mut out: Vec<f32> = Vec::with_capacity(m * n);
    unsafe {
        out.set_len(m * n);
    }
    let mut arep = vec![0i8; m * kg * 16];
    let mut sas = vec![0f32; m];
    let k4 = k / 4 * 4;
    for r in 0..m {
        let row = &a[r * k..(r + 1) * k];
        let mx;
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            unsafe {
                let rp = row.as_ptr();
                let mut m = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i + 4 <= k {
                    m = vmaxq_f32(m, vabsq_f32(vld1q_f32(rp.add(i))));
                    i += 4;
                }
                let mut mm = vmaxvq_f32(m);
                while i < k {
                    let av = (*rp.add(i)).abs();
                    if av > mm {
                        mm = av;
                    }
                    i += 1;
                }
                mx = mm;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut mm = 0f32;
            for &v in row {
                let av = v.abs();
                if av > mm {
                    mm = av;
                }
            }
            mx = mm;
        }
        let sa = if mx > 0.0 { mx / 127.0 } else { 0.0 };
        sas[r] = sa;
        if sa == 0.0 {
            let orow = &mut out[r * n..(r + 1) * n];
            if bias.is_empty() {
                orow.fill(0.0);
            } else {
                for (j, o) in orow.iter_mut().enumerate() {
                    *o = bias.get(j).copied().unwrap_or(0.0);
                }
            }
            continue;
        }
        let inv = 1.0 / sa;
        let base = r * kg * 16;
        let mut i;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let signmask = vdupq_n_u32(0x8000_0000);
            let halfbits = vdupq_n_u32(0x3f00_0000);
            let zero16 = vdup_n_s16(0);
            let groups = k4 / 4;
            let prow = row.as_ptr();
            let dst = arep.as_mut_ptr().add(base);
            for g in 0..groups {
                let v = vmulq_n_f32(vld1q_f32(prow.add(g * 4)), inv);
                let sign = vandq_u32(vreinterpretq_u32_f32(v), signmask);
                let bias = vreinterpretq_f32_u32(vorrq_u32(sign, halfbits));
                let vi = vcvtq_s32_f32(vaddq_f32(v, bias));
                let low = vqmovn_s32(vi);
                let b8 = vqmovn_s16(vcombine_s16(low, zero16));
                let q = vget_lane_u32(vreinterpret_u32_s8(b8), 0);
                vst1q_u8(dst.add(g * 16) as *mut u8, vreinterpretq_u8_u32(vdupq_n_u32(q)));
            }
            i = k4;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            i = 0;
        }
        while i < k {
            let v = row[i] * inv;
            let q = (if v >= 0.0 { (v + 0.5) as i32 } else { (v - 0.5) as i32 }) as i8;
            let off = base + (i / 4) * 16 + (i % 4);
            arep[off] = q;
            arep[off + 4] = q;
            arep[off + 8] = q;
            arep[off + 12] = q;
            i += 1;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let ng_full = n / 4;
        let tail = n - ng_full * 4;
        unsafe {
            q8_rows_dotprod(
                &arep, &sas, m, bq, scales, bias, &mut out, kg, ng_full, n, tail,
            );
        }
        return out;
    }
    for r in 0..m {
        let sa = sas[r];
        if sa == 0.0 {
            continue;
        }
        let base = r * kg * 16;
        for j in 0..n {
            let jg = j / 4;
            let lane = j % 4;
            let mut acc = 0i32;
            for g in 0..kg {
                let b = (jg * kg + g) * 16 + lane * 4;
                // The last k-group and tail columns are zero-padded in both
                // bq and arep, so the fixed 4-wide dot is always safe.
                for t in 0..4 {
                    acc += bq[b + t] as i32 * arep[base + g * 16 + t] as i32;
                }
            }
            let mut v = acc as f32 * (sa * scales[j]);
            if j < bias.len() {
                v += bias[j];
            }
            out[r * n + j] = v;
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q8_bias4(bias: &[f32], j0: usize) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        if bias.len() >= j0 + 4 {
            vld1q_f32(bias.as_ptr().add(j0))
        } else if bias.len() > j0 {
            let mut b = [0f32; 4];
            let n = (bias.len() - j0).min(4);
            b[..n].copy_from_slice(&bias[j0..j0 + n]);
            vld1q_f32(b.as_ptr())
        } else {
            vdupq_n_f32(0.0)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn q8_rows_dotprod(
    arep: &[i8],
    sas: &[f32],
    m: usize,
    bq: &[i8],
    scales: &[f32],
    bias: &[f32],
    out: &mut [f32],
    kg: usize,
    ng: usize,
    n: usize,
    tail: usize,
) {
    use std::arch::aarch64::*;
    unsafe {
    macro_rules! vdot_s8 {
        ($acc:expr, $w:expr, $a:expr) => {{
            let mut o = $acc;
            std::arch::asm!(
                "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) o,
                in(vreg) $w,
                in(vreg) $a,
                options(pure, nomem, nostack),
            );
            o
        }};
    }
    let stride = kg * 16;
    let arstride = kg * 16;
    let mut r0 = 0usize;
    while r0 + 4 <= m {
        let p0 = arep.as_ptr().add(r0 * arstride);
        let p1 = p0.add(arstride);
        let p2 = p0.add(2 * arstride);
        let p3 = p0.add(3 * arstride);
        let s0 = sas[r0];
        let s1 = sas[r0 + 1];
        let s2 = sas[r0 + 2];
        let s3 = sas[r0 + 3];
        let outp = out.as_mut_ptr();
        let mut jg = 0usize;
        while jg + 4 <= ng {
            let b0 = bq.as_ptr().add(jg * stride);
            let b1 = b0.add(stride);
            let b2 = b0.add(2 * stride);
            let b3 = b0.add(3 * stride);
            let mut a00 = vdupq_n_s32(0);
            let mut a01 = vdupq_n_s32(0);
            let mut a02 = vdupq_n_s32(0);
            let mut a03 = vdupq_n_s32(0);
            let mut a10 = vdupq_n_s32(0);
            let mut a11 = vdupq_n_s32(0);
            let mut a12 = vdupq_n_s32(0);
            let mut a13 = vdupq_n_s32(0);
            let mut a20 = vdupq_n_s32(0);
            let mut a21 = vdupq_n_s32(0);
            let mut a22 = vdupq_n_s32(0);
            let mut a23 = vdupq_n_s32(0);
            let mut a30 = vdupq_n_s32(0);
            let mut a31 = vdupq_n_s32(0);
            let mut a32 = vdupq_n_s32(0);
            let mut a33 = vdupq_n_s32(0);
            for g in 0..kg {
                let off = g * 16;
                let w0 = vld1q_s8(b0.add(off));
                let w1 = vld1q_s8(b1.add(off));
                let w2 = vld1q_s8(b2.add(off));
                let w3 = vld1q_s8(b3.add(off));
                let v0 = vld1q_s8(p0.add(off));
                a00 = vdot_s8!(a00, w0, v0);
                a01 = vdot_s8!(a01, w1, v0);
                a02 = vdot_s8!(a02, w2, v0);
                a03 = vdot_s8!(a03, w3, v0);
                let v1 = vld1q_s8(p1.add(off));
                a10 = vdot_s8!(a10, w0, v1);
                a11 = vdot_s8!(a11, w1, v1);
                a12 = vdot_s8!(a12, w2, v1);
                a13 = vdot_s8!(a13, w3, v1);
                let v2 = vld1q_s8(p2.add(off));
                a20 = vdot_s8!(a20, w0, v2);
                a21 = vdot_s8!(a21, w1, v2);
                a22 = vdot_s8!(a22, w2, v2);
                a23 = vdot_s8!(a23, w3, v2);
                let v3 = vld1q_s8(p3.add(off));
                a30 = vdot_s8!(a30, w0, v3);
                a31 = vdot_s8!(a31, w1, v3);
                a32 = vdot_s8!(a32, w2, v3);
                a33 = vdot_s8!(a33, w3, v3);
            }
            let j0 = jg * 4;
            let sc0 = vld1q_f32(scales.as_ptr().add(j0));
            let sc1 = vld1q_f32(scales.as_ptr().add(j0 + 4));
            let sc2 = vld1q_f32(scales.as_ptr().add(j0 + 8));
            let sc3 = vld1q_f32(scales.as_ptr().add(j0 + 12));
            let bv0 = q8_bias4(bias, j0);
            let bv1 = q8_bias4(bias, j0 + 4);
            let bv2 = q8_bias4(bias, j0 + 8);
            let bv3 = q8_bias4(bias, j0 + 12);
            macro_rules! store_row4 {
                ($b0:expr,$b1:expr,$b2:expr,$b3:expr,$r:expr,$sa:expr) => {{
                    let q = outp.add(($r) * n + j0);
                    vst1q_f32(q, vaddq_f32(vmulq_f32(vcvtq_f32_s32($b0), vmulq_n_f32(sc0, $sa)), bv0));
                    vst1q_f32(q.add(4), vaddq_f32(vmulq_f32(vcvtq_f32_s32($b1), vmulq_n_f32(sc1, $sa)), bv1));
                    vst1q_f32(q.add(8), vaddq_f32(vmulq_f32(vcvtq_f32_s32($b2), vmulq_n_f32(sc2, $sa)), bv2));
                    vst1q_f32(q.add(12), vaddq_f32(vmulq_f32(vcvtq_f32_s32($b3), vmulq_n_f32(sc3, $sa)), bv3));
                }};
            }
            store_row4!(a00, a01, a02, a03, r0, s0);
            store_row4!(a10, a11, a12, a13, r0 + 1, s1);
            store_row4!(a20, a21, a22, a23, r0 + 2, s2);
            store_row4!(a30, a31, a32, a33, r0 + 3, s3);
            jg += 4;
        }
        while jg < ng {
            let b0 = bq.as_ptr().add(jg * stride);
            let mut a00 = vdupq_n_s32(0);
            let mut a10 = vdupq_n_s32(0);
            let mut a20 = vdupq_n_s32(0);
            let mut a30 = vdupq_n_s32(0);
            for g in 0..kg {
                let off = g * 16;
                let w0 = vld1q_s8(b0.add(off));
                a00 = vdot_s8!(a00, w0, vld1q_s8(p0.add(off)));
                a10 = vdot_s8!(a10, w0, vld1q_s8(p1.add(off)));
                a20 = vdot_s8!(a20, w0, vld1q_s8(p2.add(off)));
                a30 = vdot_s8!(a30, w0, vld1q_s8(p3.add(off)));
            }
            let j0 = jg * 4;
            let sc0 = vld1q_f32(scales.as_ptr().add(j0));
            let bv = q8_bias4(bias, j0);
            macro_rules! store_row1 {
                ($b0:expr, $r:expr, $sa:expr) => {{
                    let v = vaddq_f32(vmulq_f32(vcvtq_f32_s32($b0), vmulq_n_f32(sc0, $sa)), bv);
                    vst1q_f32(outp.add(($r) * n + j0), v);
                }};
            }
            store_row1!(a00, r0, s0);
            store_row1!(a10, r0 + 1, s1);
            store_row1!(a20, r0 + 2, s2);
            store_row1!(a30, r0 + 3, s3);
            jg += 1;
        }
        if tail > 0 {
            let j0 = ng * 4;
            let b0 = bq.as_ptr().add(ng * stride);
            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);
            for g in 0..kg {
                let off = g * 16;
                let w0 = vld1q_s8(b0.add(off));
                a0 = vdot_s8!(a0, w0, vld1q_s8(p0.add(off)));
                a1 = vdot_s8!(a1, w0, vld1q_s8(p1.add(off)));
                a2 = vdot_s8!(a2, w0, vld1q_s8(p2.add(off)));
                a3 = vdot_s8!(a3, w0, vld1q_s8(p3.add(off)));
            }
            let sc = vld1q_f32(scales.as_ptr().add(j0));
            let bv = q8_bias4(bias, j0);
            let mut tmp = [0f32; 4];
            macro_rules! store_tail4 {
                ($acc:expr, $r:expr, $sa:expr) => {{
                    vst1q_f32(
                        tmp.as_mut_ptr(),
                        vaddq_f32(vmulq_f32(vcvtq_f32_s32($acc), vmulq_n_f32(sc, $sa)), bv),
                    );
                    let q = outp.add(($r) * n + j0);
                    let mut t = 0usize;
                    while t < tail {
                        *q.add(t) = tmp[t];
                        t += 1;
                    }
                }};
            }
            store_tail4!(a0, r0, s0);
            store_tail4!(a1, r0 + 1, s1);
            store_tail4!(a2, r0 + 2, s2);
            store_tail4!(a3, r0 + 3, s3);
        }
        r0 += 4;
    }
    while r0 < m {
        let sa = sas[r0];
        let pr = arep.as_ptr().add(r0 * arstride);
        if sa == 0.0 {
            r0 += 1;
            continue;
        }
        let outp = out.as_mut_ptr().add(r0 * n);
        let mut jg = 0usize;
        while jg + 4 <= ng {
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            let mut acc2 = vdupq_n_s32(0);
            let mut acc3 = vdupq_n_s32(0);
            let b0 = bq.as_ptr().add(jg * stride);
            for g in 0..kg {
                let off = g * 16;
                let av = vld1q_s8(pr.add(off));
                acc0 = vdot_s8!(acc0, vld1q_s8(b0.add(off)), av);
                acc1 = vdot_s8!(acc1, vld1q_s8(b0.add(stride + off)), av);
                acc2 = vdot_s8!(acc2, vld1q_s8(b0.add(2 * stride + off)), av);
                acc3 = vdot_s8!(acc3, vld1q_s8(b0.add(3 * stride + off)), av);
            }
            let j0 = jg * 4;
            macro_rules! st1 {
                ($acc:expr, $off:expr) => {{
                    let jj = j0 + $off;
                    let sc = vld1q_f32(scales.as_ptr().add(jj));
                    let v = vaddq_f32(
                        vmulq_f32(vcvtq_f32_s32($acc), vmulq_n_f32(sc, sa)),
                        q8_bias4(bias, jj),
                    );
                    vst1q_f32(outp.add(jj), v);
                }};
            }
            st1!(acc0, 0);
            st1!(acc1, 4);
            st1!(acc2, 8);
            st1!(acc3, 12);
            jg += 4;
        }
        while jg < ng {
            let mut acc = vdupq_n_s32(0);
            let b0 = bq.as_ptr().add(jg * stride);
            for g in 0..kg {
                let off = g * 16;
                acc = vdot_s8!(acc, vld1q_s8(b0.add(off)), vld1q_s8(pr.add(off)));
            }
            let j0 = jg * 4;
            let sc = vld1q_f32(scales.as_ptr().add(j0));
            let v = vaddq_f32(
                vmulq_f32(vcvtq_f32_s32(acc), vmulq_n_f32(sc, sa)),
                q8_bias4(bias, j0),
            );
            vst1q_f32(outp.add(j0), v);
            jg += 1;
        }
        if tail > 0 {
            let j0 = ng * 4;
            let mut acc = vdupq_n_s32(0);
            let b0 = bq.as_ptr().add(ng * stride);
            for g in 0..kg {
                let off = g * 16;
                acc = vdot_s8!(acc, vld1q_s8(b0.add(off)), vld1q_s8(pr.add(off)));
            }
            let sc = vld1q_f32(scales.as_ptr().add(j0));
            let v = vaddq_f32(
                vmulq_f32(vcvtq_f32_s32(acc), vmulq_n_f32(sc, sa)),
                q8_bias4(bias, j0),
            );
            let mut tmp = [0f32; 4];
            vst1q_f32(tmp.as_mut_ptr(), v);
            let q = outp.add(j0);
            let mut t = 0usize;
            while t < tail {
                *q.add(t) = tmp[t];
                t += 1;
            }
        }
        r0 += 1;
    }
    }
}

/// Last-axis contiguous reduction: mode 0=mean, 1=sum, 2=max, 3=l2.
pub(crate) fn reduce_last(x: &[f32], outer: usize, n: usize, mode: u8) -> Vec<f32> {
    let mut out = vec![0f32; outer];
    if n == 0 || outer == 0 {
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let xp = x.as_ptr();
        if mode == 2 {
            for o in 0..outer {
                let row = xp.add(o * n);
                let mut m0 = vdupq_n_f32(f32::NEG_INFINITY);
                let mut m1 = m0;
                let mut m2 = m0;
                let mut m3 = m0;
                let mut i = 0usize;
                while i + 16 <= n {
                    m0 = vmaxq_f32(m0, vld1q_f32(row.add(i)));
                    m1 = vmaxq_f32(m1, vld1q_f32(row.add(i + 4)));
                    m2 = vmaxq_f32(m2, vld1q_f32(row.add(i + 8)));
                    m3 = vmaxq_f32(m3, vld1q_f32(row.add(i + 12)));
                    i += 16;
                }
                while i + 4 <= n {
                    m0 = vmaxq_f32(m0, vld1q_f32(row.add(i)));
                    i += 4;
                }
                let mut best = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
                while i < n {
                    best = best.max(*row.add(i));
                    i += 1;
                }
                out[o] = best;
            }
        } else {
            let l2 = mode == 3;
            for o in 0..outer {
                let row = xp.add(o * n);
                let mut s0 = vdupq_n_f32(0.0);
                let mut s1 = s0;
                let mut s2 = s0;
                let mut s3 = s0;
                let mut i = 0usize;
                if l2 {
                    while i + 16 <= n {
                        let v0 = vld1q_f32(row.add(i));
                        let v1 = vld1q_f32(row.add(i + 4));
                        let v2 = vld1q_f32(row.add(i + 8));
                        let v3 = vld1q_f32(row.add(i + 12));
                        s0 = vfmaq_f32(s0, v0, v0);
                        s1 = vfmaq_f32(s1, v1, v1);
                        s2 = vfmaq_f32(s2, v2, v2);
                        s3 = vfmaq_f32(s3, v3, v3);
                        i += 16;
                    }
                    while i + 4 <= n {
                        let v = vld1q_f32(row.add(i));
                        s0 = vfmaq_f32(s0, v, v);
                        i += 4;
                    }
                } else {
                    while i + 16 <= n {
                        s0 = vaddq_f32(s0, vld1q_f32(row.add(i)));
                        s1 = vaddq_f32(s1, vld1q_f32(row.add(i + 4)));
                        s2 = vaddq_f32(s2, vld1q_f32(row.add(i + 8)));
                        s3 = vaddq_f32(s3, vld1q_f32(row.add(i + 12)));
                        i += 16;
                    }
                    while i + 4 <= n {
                        s0 = vaddq_f32(s0, vld1q_f32(row.add(i)));
                        i += 4;
                    }
                }
                let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
                while i < n {
                    let v = *row.add(i);
                    sum += if l2 { v * v } else { v };
                    i += 1;
                }
                out[o] = match mode {
                    0 => sum / n as f32,
                    3 => sum.sqrt(),
                    _ => sum,
                };
            }
        }
        return out;
    }
    #[allow(unreachable_code)]
    for o in 0..outer {
        let row = &x[o * n..(o + 1) * n];
        out[o] = match mode {
            0 => row.iter().sum::<f32>() / n as f32,
            1 => row.iter().sum(),
            2 => row.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            _ => row.iter().map(|&v| v * v).sum::<f32>().sqrt(),
        };
    }
    out
}

/// Reduce middle axis of `[outer, n, inner]`: mode 0=mean, 1=sum, 2=max, 3=l2.
/// The innermost dimension is contiguous, so reductions over `n` vectorize across
/// `inner` without horizontal reductions.
#[allow(dead_code)]
pub(crate) fn reduce_axis(
    x: &[f32],
    outer: usize,
    n: usize,
    inner: usize,
    mode: u8,
) -> Vec<f32> {
    if inner == 1 {
        return reduce_last(x, outer, n, mode);
    }
    let mut out = vec![0f32; outer * inner];
    if n == 0 || inner == 0 || outer == 0 {
        return out;
    }
    debug_assert_eq!(x.len(), outer * n * inner);
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        for o in 0..outer {
            let base = o * n * inner;
            let obase = o * inner;
            let mut i = 0usize;
            if mode == 2 {
                while i + 4 <= inner {
                    let col = xp.add(base + i);
                    let mut m = vld1q_f32(col);
                    let mut j = 1usize;
                    while j < n {
                        m = vmaxq_f32(m, vld1q_f32(col.add(j * inner)));
                        j += 1;
                    }
                    vst1q_f32(op.add(obase + i), m);
                    i += 4;
                }
                while i < inner {
                    let mut acc = f32::NEG_INFINITY;
                    for j in 0..n {
                        acc = acc.max(*xp.add(base + j * inner + i));
                    }
                    out[obase + i] = acc;
                    i += 1;
                }
            } else if mode == 3 {
                while i + 4 <= inner {
                    let col = xp.add(base + i);
                    let mut s = vdupq_n_f32(0.0);
                    for j in 0..n {
                        let v = vld1q_f32(col.add(j * inner));
                        s = vfmaq_f32(s, v, v);
                    }
                    vst1q_f32(op.add(obase + i), vsqrtq_f32(s));
                    i += 4;
                }
                while i < inner {
                    let mut acc = 0f32;
                    for j in 0..n {
                        let v = *xp.add(base + j * inner + i);
                        acc += v * v;
                    }
                    out[obase + i] = acc.sqrt();
                    i += 1;
                }
            } else {
                let scale = if mode == 0 { 1.0 / n as f32 } else { 1.0 };
                while i + 4 <= inner {
                    let col = xp.add(base + i);
                    let mut s = vdupq_n_f32(0.0);
                    for j in 0..n {
                        s = vaddq_f32(s, vld1q_f32(col.add(j * inner)));
                    }
                    if mode == 0 {
                        s = vmulq_n_f32(s, scale);
                    }
                    vst1q_f32(op.add(obase + i), s);
                    i += 4;
                }
                while i < inner {
                    let mut acc = 0f32;
                    for j in 0..n {
                        acc += *xp.add(base + j * inner + i);
                    }
                    out[obase + i] = if mode == 0 { acc / n as f32 } else { acc };
                    i += 1;
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for o in 0..outer {
        let base = o * n * inner;
        let obase = o * inner;
        for i in 0..inner {
            let mut acc = if mode == 2 { f32::NEG_INFINITY } else { 0.0 };
            for j in 0..n {
                let v = x[base + j * inner + i];
                match mode {
                    2 => acc = acc.max(v),
                    3 => acc += v * v,
                    _ => acc += v,
                }
            }
            out[obase + i] = match mode {
                0 => acc / n as f32,
                3 => acc.sqrt(),
                _ => acc,
            };
        }
    }
    out
}

/// 4x4 transpose of four f32 vectors.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose4x4_f32(
    r0: std::arch::aarch64::float32x4_t,
    r1: std::arch::aarch64::float32x4_t,
    r2: std::arch::aarch64::float32x4_t,
    r3: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let t0 = vtrn1q_f32(r0, r1);
        let t1 = vtrn2q_f32(r0, r1);
        let t2 = vtrn1q_f32(r2, r3);
        let t3 = vtrn2q_f32(r2, r3);
        let u0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
        let u2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
        let u1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
        let u3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
        (u0, u1, u2, u3)
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
unsafe fn transpose_2d_strided_neon(
    sp: *const f32,
    dp: *mut f32,
    r: usize,
    c: usize,
    in_stride: usize,
    out_stride: usize,
) {
    use std::arch::aarch64::*;
    unsafe {
        const BLK: usize = 32;
        if out_stride % 1024 == 0 {
            // Destination rows alias the same L1 sets: walk output rows in
            // the outer loop so each 64-byte line is completed before moving
            // on, instead of thrashing partial lines across many rows.
            let mut i0 = 0usize;
            while i0 < r {
                let imax = (i0 + BLK).min(r);
                let mut j0 = 0usize;
                while j0 < c {
                    let jmax = (j0 + BLK).min(c);
                    let i4end = i0 + (imax - i0) / 4 * 4;
                    let j4end = j0 + (jmax - j0) / 4 * 4;
                    let mut jb = j0;
                    while jb < j4end {
                        let mut ib = i0;
                        while ib < i4end {
                            let r0 = vld1q_f32(sp.add(ib * in_stride + jb));
                            let r1 = vld1q_f32(sp.add((ib + 1) * in_stride + jb));
                            let r2 = vld1q_f32(sp.add((ib + 2) * in_stride + jb));
                            let r3 = vld1q_f32(sp.add((ib + 3) * in_stride + jb));
                            let (o0, o1, o2, o3) = transpose4x4_f32(r0, r1, r2, r3);
                            vst1q_f32(dp.add(jb * out_stride + ib), o0);
                            vst1q_f32(dp.add((jb + 1) * out_stride + ib), o1);
                            vst1q_f32(dp.add((jb + 2) * out_stride + ib), o2);
                            vst1q_f32(dp.add((jb + 3) * out_stride + ib), o3);
                            ib += 4;
                        }
                        for i in ib..imax {
                            for j in jb..jb + 4 {
                                *dp.add(j * out_stride + i) =
                                    *sp.add(i * in_stride + j);
                            }
                        }
                        jb += 4;
                    }
                    for j in j4end..jmax {
                        for i in i0..imax {
                            *dp.add(j * out_stride + i) = *sp.add(i * in_stride + j);
                        }
                    }
                    j0 += BLK;
                }
                i0 += BLK;
            }
            return;
        }
        let mut i0 = 0usize;
        while i0 < r {
            let imax = (i0 + BLK).min(r);
            let mut j0 = 0usize;
            while j0 < c {
                let jmax = (j0 + BLK).min(c);
                let i4end = i0 + (imax - i0) / 4 * 4;
                let j4end = j0 + (jmax - j0) / 4 * 4;
                let mut ib = i0;
                while ib < i4end {
                    let mut jb = j0;
                    while jb < j4end {
                        let r0 = vld1q_f32(sp.add(ib * in_stride + jb));
                        let r1 = vld1q_f32(sp.add((ib + 1) * in_stride + jb));
                        let r2 = vld1q_f32(sp.add((ib + 2) * in_stride + jb));
                        let r3 = vld1q_f32(sp.add((ib + 3) * in_stride + jb));
                        let (o0, o1, o2, o3) = transpose4x4_f32(r0, r1, r2, r3);
                        vst1q_f32(dp.add(jb * out_stride + ib), o0);
                        vst1q_f32(dp.add((jb + 1) * out_stride + ib), o1);
                        vst1q_f32(dp.add((jb + 2) * out_stride + ib), o2);
                        vst1q_f32(dp.add((jb + 3) * out_stride + ib), o3);
                        jb += 4;
                    }
                    for j in jb..jmax {
                        for i in ib..ib + 4 {
                            *dp.add(j * out_stride + i) = *sp.add(i * in_stride + j);
                        }
                    }
                    ib += 4;
                }
                for i in i4end..imax {
                    for j in j0..jmax {
                        *dp.add(j * out_stride + i) = *sp.add(i * in_stride + j);
                    }
                }
                j0 += BLK;
            }
            i0 += BLK;
        }
    }
}

/// Cache-blocked 2D transpose: src[r][c] -> dst[c][r].
pub(crate) fn transpose_2d_tiled(src: &[f32], dst: &mut [f32], r: usize, c: usize) {
    debug_assert_eq!(src.len(), r * c);
    debug_assert_eq!(dst.len(), r * c);
    if r == 0 || c == 0 {
        return;
    }
    if r == 1 || c == 1 {
        dst.copy_from_slice(src);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        const BLK: usize = 32;
        if r % 1024 == 0 {
            // Row stride of the destination aliases L1 sets; use the
            // output-row orientation to finish full cache lines at a time.
            let mut i0 = 0usize;
            while i0 < r {
                let imax = (i0 + BLK).min(r);
                let mut j0 = 0usize;
                while j0 < c {
                    let jmax = (j0 + BLK).min(c);
                    let i4end = i0 + (imax - i0) / 4 * 4;
                    let j4end = j0 + (jmax - j0) / 4 * 4;
                    let mut jb = j0;
                    while jb < j4end {
                        let mut ib = i0;
                        while ib < i4end {
                            let r0 = vld1q_f32(sp.add(ib * c + jb));
                            let r1 = vld1q_f32(sp.add((ib + 1) * c + jb));
                            let r2 = vld1q_f32(sp.add((ib + 2) * c + jb));
                            let r3 = vld1q_f32(sp.add((ib + 3) * c + jb));
                            let (o0, o1, o2, o3) = transpose4x4_f32(r0, r1, r2, r3);
                            vst1q_f32(dp.add(jb * r + ib), o0);
                            vst1q_f32(dp.add((jb + 1) * r + ib), o1);
                            vst1q_f32(dp.add((jb + 2) * r + ib), o2);
                            vst1q_f32(dp.add((jb + 3) * r + ib), o3);
                            ib += 4;
                        }
                        for i in ib..imax {
                            for j in jb..jb + 4 {
                                *dp.add(j * r + i) = *sp.add(i * c + j);
                            }
                        }
                        jb += 4;
                    }
                    for j in j4end..jmax {
                        for i in i0..imax {
                            *dp.add(j * r + i) = *sp.add(i * c + j);
                        }
                    }
                    j0 += BLK;
                }
                i0 += BLK;
            }
            return;
        }
        let mut i0 = 0usize;
        while i0 < r {
            let imax = (i0 + BLK).min(r);
            let mut j0 = 0usize;
            while j0 < c {
                let jmax = (j0 + BLK).min(c);
                let i4end = i0 + (imax - i0) / 4 * 4;
                let j4end = j0 + (jmax - j0) / 4 * 4;
                let mut ib = i0;
                while ib < i4end {
                    let mut jb = j0;
                    while jb < j4end {
                        let r0 = vld1q_f32(sp.add(ib * c + jb));
                        let r1 = vld1q_f32(sp.add((ib + 1) * c + jb));
                        let r2 = vld1q_f32(sp.add((ib + 2) * c + jb));
                        let r3 = vld1q_f32(sp.add((ib + 3) * c + jb));
                        let (o0, o1, o2, o3) = transpose4x4_f32(r0, r1, r2, r3);
                        vst1q_f32(dp.add(jb * r + ib), o0);
                        vst1q_f32(dp.add((jb + 1) * r + ib), o1);
                        vst1q_f32(dp.add((jb + 2) * r + ib), o2);
                        vst1q_f32(dp.add((jb + 3) * r + ib), o3);
                        jb += 4;
                    }
                    for j in jb..jmax {
                        for i in ib..ib + 4 {
                            *dp.add(j * r + i) = *sp.add(i * c + j);
                        }
                    }
                    ib += 4;
                }
                for i in i4end..imax {
                    for j in j0..jmax {
                        *dp.add(j * r + i) = *sp.add(i * c + j);
                    }
                }
                j0 += BLK;
            }
            i0 += BLK;
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        const B: usize = 16;
        let mut i0 = 0usize;
        while i0 < r {
            let imax = (i0 + B).min(r);
            let mut j0 = 0usize;
            while j0 < c {
                let jmax = (j0 + B).min(c);
                for j in j0..jmax {
                    let db = j * r + i0;
                    for i in i0..imax {
                        dst[db + (i - i0)] = src[i * c + j];
                    }
                }
                j0 += B;
            }
            i0 += B;
        }
    }
}

/// Four-dimensional transpose with fast paths for the common layout perms:
/// `[0,1,3,2]`, `[0,2,1,3]`, `[0,2,3,1]` and `[0,3,2,1]`.
#[allow(dead_code)]
pub(crate) fn transpose_4d(
    src: &[f32],
    dst: &mut [f32],
    dims: &[usize; 4],
    perm: &[usize; 4],
) {
    let [d0, d1, d2, d3] = *dims;
    let total = d0 * d1 * d2 * d3;
    debug_assert_eq!(src.len(), total);
    debug_assert_eq!(dst.len(), total);
    if total == 0 {
        return;
    }
    if perm == &[0, 1, 2, 3] {
        dst.copy_from_slice(src);
        return;
    }
    if perm == &[0, 1, 3, 2] {
        let outer = d0 * d1;
        let rc = d2 * d3;
        for o in 0..outer {
            let base = o * rc;
            transpose_2d_tiled(&src[base..base + rc], &mut dst[base..base + rc], d2, d3);
        }
        return;
    }
    if perm == &[0, 2, 1, 3] {
        const IBLK: usize = 32;
        for o in 0..d0 {
            let sb0 = o * d1 * d2 * d3;
            let db0 = o * d2 * d1 * d3;
            let mut i0 = 0usize;
            while i0 < d1 {
                let imax = (i0 + IBLK).min(d1);
                for j in 0..d2 {
                    for i in i0..imax {
                        let sb = sb0 + (i * d2 + j) * d3;
                        let db = db0 + (j * d1 + i) * d3;
                        dst[db..db + d3].copy_from_slice(&src[sb..sb + d3]);
                    }
                }
                i0 = imax;
            }
        }
        return;
    }
    if perm == &[0, 2, 3, 1] {
        let cols = d2 * d3;
        let rc = d1 * cols;
        for o in 0..d0 {
            let base = o * rc;
            transpose_2d_tiled(
                &src[base..base + rc],
                &mut dst[base..base + rc],
                d1,
                cols,
            );
        }
        return;
    }
    if perm == &[0, 3, 2, 1] {
        let s_plane = d1 * d2 * d3;
        for o in 0..d0 {
            let sbase = o * s_plane;
            let obase = o * s_plane;
            for j in 0..d2 {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    transpose_2d_strided_neon(
                        src.as_ptr().add(sbase + j * d3),
                        dst.as_mut_ptr().add(obase + j * d1),
                        d1,
                        d3,
                        d2 * d3,
                        d2 * d1,
                    );
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    const B: usize = 16;
                    let mut i0 = 0usize;
                    while i0 < d1 {
                        let imax = (i0 + B).min(d1);
                        let mut k0 = 0usize;
                        while k0 < d3 {
                            let kmax = (k0 + B).min(d3);
                            for k in k0..kmax {
                                for i in i0..imax {
                                    let si = sbase + (i * d2 + j) * d3 + k;
                                    let di = obase + (k * d2 + j) * d1 + i;
                                    dst[di] = src[si];
                                }
                            }
                            k0 = kmax;
                        }
                        i0 = imax;
                    }
                }
            }
        }
        return;
    }
    let in_st = [d1 * d2 * d3, d2 * d3, d3, 1usize];
    let out_dims = [dims[perm[0]], dims[perm[1]], dims[perm[2]], dims[perm[3]]];
    let step = [
        in_st[perm[0]],
        in_st[perm[1]],
        in_st[perm[2]],
        in_st[perm[3]],
    ];
    let mut cnt = [0usize; 4];
    let mut so = 0usize;
    for o in 0..total {
        dst[o] = src[so];
        for d in (0..4).rev() {
            cnt[d] += 1;
            so += step[d];
            if cnt[d] < out_dims[d] {
                break;
            }
            cnt[d] = 0;
            so -= out_dims[d] * step[d];
        }
    }
}

/// Batched NCHW -> WHC transpose for rank-4 `Transpose { perm: [0, 3, 2, 1] }`.
/// For each (batch, h) slice this transposes the `[c][w]` matrix (source row
/// stride `h*w`, contiguous in `w`) into `[w][c]` (destination row stride
/// `h*c`, contiguous in `c`) with a 32x32 tile and 4x4 NEON transpose core.
pub(crate) fn transpose_nchw_to_whc(
    src: &[f32],
    dst: &mut [f32],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
) {
    if n == 0 || c == 0 || h == 0 || w == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        const BLK: usize = 32;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let hw = h * w;
        let hc = h * c;
        for ni in 0..n {
            let sn = sp.add(ni * c * hw);
            let dn = dp.add(ni * w * hc);
            for y in 0..h {
                let mut c0 = 0usize;
                while c0 < c {
                    let cmax = (c0 + BLK).min(c);
                    let c4end = c0 + (cmax - c0) / 4 * 4;
                    let mut w0 = 0usize;
                    while w0 < w {
                        let wmax = (w0 + BLK).min(w);
                        let w4end = w0 + (wmax - w0) / 4 * 4;
                        let mut cb = c0;
                        while cb < c4end {
                            let mut wb = w0;
                            while wb < w4end {
                                let r0 = vld1q_f32(sn.add(cb * hw + y * w + wb));
                                let r1 = vld1q_f32(sn.add((cb + 1) * hw + y * w + wb));
                                let r2 = vld1q_f32(sn.add((cb + 2) * hw + y * w + wb));
                                let r3 = vld1q_f32(sn.add((cb + 3) * hw + y * w + wb));
                                let (o0, o1, o2, o3) = transpose4x4_f32(r0, r1, r2, r3);
                                let db = dn.add(wb * hc + y * c + cb);
                                vst1q_f32(db, o0);
                                vst1q_f32(db.add(hc), o1);
                                vst1q_f32(db.add(2 * hc), o2);
                                vst1q_f32(db.add(3 * hc), o3);
                                wb += 4;
                            }
                            for wj in wb..wmax {
                                let db = dn.add(wj * hc + y * c + cb);
                                for i in 0..4 {
                                    *db.add(i) = *sn.add((cb + i) * hw + y * w + wj);
                                }
                            }
                            cb += 4;
                        }
                        for ci in c4end..cmax {
                            for wj in w0..wmax {
                                *dn.add(wj * hc + y * c + ci) =
                                    *sn.add(ci * hw + y * w + wj);
                            }
                        }
                        w0 += BLK;
                    }
                    c0 += BLK;
                }
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    {
        for ni in 0..n {
            for ci in 0..c {
                for y in 0..h {
                    for wj in 0..w {
                        dst[(ni * w + wj) * h * c + y * c + ci] =
                            src[((ni * c + ci) * h + y) * w + wj];
                    }
                }
            }
        }
    }
}

/// Bilinear resize NCHW f32 (matches ONNX Resize linear half_pixel / align_corners=0).
pub(crate) fn resize_bilinear(
    x: &[f32],
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    out_h: usize,
    out_w: usize,
    half_pixel: bool,
) -> Vec<f32> {
    let mut x0s = vec![0usize; out_w];
    let mut wxs = vec![0f32; out_w];
    for ox in 0..out_w {
        let fx = if half_pixel {
            (ox as f64 + 0.5) * w as f64 / out_w as f64 - 0.5
        } else {
            ox as f64 * w as f64 / out_w as f64
        };
        let fx = fx.clamp(0.0, (w.saturating_sub(1)) as f64);
        let x0 = fx.floor() as usize;
        x0s[ox] = x0;
        wxs[ox] = (fx - x0 as f64) as f32;
    }
    let mut y0s = vec![0usize; out_h];
    let mut y1s = vec![0usize; out_h];
    let mut wys = vec![0f32; out_h];
    for oy in 0..out_h {
        let fy = if half_pixel {
            (oy as f64 + 0.5) * h as f64 / out_h as f64 - 0.5
        } else {
            oy as f64 * h as f64 / out_h as f64
        };
        let fy = fy.clamp(0.0, (h.saturating_sub(1)) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        y0s[oy] = y0;
        y1s[oy] = y1;
        wys[oy] = (fy - y0 as f64) as f32;
    }
    let nc = n * c;
    let out_plane = out_h * out_w;
    let wlast = w.saturating_sub(1);
    const BAND: usize = 128;
    // Determine the largest input-row window needed by one output-row band.
    let mut max_hcnt = 1usize;
    let mut band_start = 0usize;
    while band_start < out_h {
        let band_end = (band_start + BAND).min(out_h);
        let ymin = y0s[band_start];
        let ymax = y1s[band_end - 1];
        max_hcnt = max_hcnt.max(ymax - ymin + 1);
        band_start = band_end;
    }
    let mut tmp: Vec<f32> = Vec::with_capacity(max_hcnt * out_w);
    unsafe {
        tmp.set_len(max_hcnt * out_w);
    }
    let mut out: Vec<f32> = Vec::with_capacity(nc * out_plane);
    unsafe {
        out.set_len(nc * out_plane);
    }
    let x0p = x0s.as_ptr();
    let wxp = wxs.as_ptr();
    for ch in 0..nc {
        let src_plane = &x[ch * h * w..(ch + 1) * h * w];
        let obase = ch * out_plane;
        let mut by0 = 0usize;
        while by0 < out_h {
            let by1 = (by0 + BAND).min(out_h);
            let ymin = y0s[by0];
            let ymax = y1s[by1 - 1];
            // Horizontal pass for the needed source rows of this band.
            for iy in ymin..=ymax {
                let sp = unsafe { src_plane.as_ptr().add(iy * w) };
                let dp = unsafe { tmp.as_mut_ptr().add((iy - ymin) * out_w) };
                unsafe {
                    for ox in 0..out_w {
                        let x0 = *x0p.add(ox);
                        let x1 = if x0 < wlast { x0 + 1 } else { wlast };
                        let wx = *wxp.add(ox);
                        let p0 = *sp.add(x0);
                        let p1 = *sp.add(x1);
                        *dp.add(ox) = p0 * (1.0 - wx) + p1 * wx;
                    }
                }
            }
            // Vertical pass for this output-row band.
            for oy in by0..by1 {
                let wy = wys[oy];
                let r0 = (y0s[oy] - ymin) * out_w;
                let r1 = (y1s[oy] - ymin) * out_w;
                let s0 = &tmp[r0..r0 + out_w];
                let s1 = &tmp[r1..r1 + out_w];
                let dst = &mut out[obase + oy * out_w..obase + (oy + 1) * out_w];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let a = vdupq_n_f32(1.0 - wy);
                    let b = vdupq_n_f32(wy);
                    let p0 = s0.as_ptr();
                    let p1 = s1.as_ptr();
                    let d = dst.as_mut_ptr();
                    let mut i = 0usize;
                    while i + 4 <= out_w {
                        let v0 = vmulq_f32(vld1q_f32(p0.add(i)), a);
                        let v1 = vmulq_f32(vld1q_f32(p1.add(i)), b);
                        vst1q_f32(d.add(i), vaddq_f32(v0, v1));
                        i += 4;
                    }
                    while i < out_w {
                        *d.add(i) = *p0.add(i) * (1.0 - wy) + *p1.add(i) * wy;
                        i += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let om = 1.0 - wy;
                    for i in 0..out_w {
                        dst[i] = s0[i] * om + s1[i] * wy;
                    }
                }
            }
            by0 = by1;
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sincos_vec(
    x: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let one = vdupq_n_f32(1.0);
        let nf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(0.636_619_77)));
        let ni = vcvtq_s32_f32(nf);
        let mut r = vfmaq_f32(x, nf, vdupq_n_f32(-1.570_796_4));
        r = vfmaq_f32(r, nf, vdupq_n_f32(4.371_139e-8));
        let r2 = vmulq_f32(r, r);
        let mut sp = vdupq_n_f32(1.0 / 362_880.0);
        sp = vfmaq_f32(vdupq_n_f32(-1.0 / 5040.0), sp, r2);
        sp = vfmaq_f32(vdupq_n_f32(1.0 / 120.0), sp, r2);
        sp = vfmaq_f32(vdupq_n_f32(-1.0 / 6.0), sp, r2);
        let sinv = vfmaq_f32(r, r, vmulq_f32(r2, sp));
        let mut cp = vdupq_n_f32(-1.0 / 3_628_800.0);
        cp = vfmaq_f32(vdupq_n_f32(1.0 / 40320.0), cp, r2);
        cp = vfmaq_f32(vdupq_n_f32(-1.0 / 720.0), cp, r2);
        cp = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), cp, r2);
        cp = vfmaq_f32(vdupq_n_f32(-0.5), cp, r2);
        let cosv = vfmaq_f32(one, r2, cp);
        let q = vandq_s32(ni, vdupq_n_s32(3));
        let odd = vceqq_s32(vandq_s32(q, vdupq_n_s32(1)), vdupq_n_s32(1));
        let sin_mag = vbslq_f32(odd, cosv, sinv);
        let cos_mag = vbslq_f32(odd, sinv, cosv);
        let s_sign = vshlq_n_s32(vandq_s32(q, vdupq_n_s32(2)), 30);
        let cq = vaddq_s32(q, vdupq_n_s32(1));
        let c_sign = vshlq_n_s32(vandq_s32(cq, vdupq_n_s32(2)), 30);
        let s_out = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(sin_mag),
            vreinterpretq_u32_s32(s_sign),
        ));
        let c_out = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(cos_mag),
            vreinterpretq_u32_s32(c_sign),
        ));
        (s_out, c_out)
    }
}

pub(crate) fn sin_slice(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            let (s, _) = sincos_vec(vld1q_f32(p.add(i)));
            vst1q_f32(q.add(i), s);
            i += 4;
        }
        while i < n {
            *q.add(i) = (*p.add(i)).sin();
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v.sin();
    }
    out
}

pub(crate) fn cos_slice(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            let (_, c) = sincos_vec(vld1q_f32(p.add(i)));
            vst1q_f32(q.add(i), c);
            i += 4;
        }
        while i < n {
            *q.add(i) = (*p.add(i)).cos();
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        *o = v.cos();
    }
    out
}

/// CPU MaxPool (NCHW, N=1) using separable horizontal/vertical passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn maxpool_f32(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
) -> Vec<f32> {
    // 1x1 stride-only sampling (e.g. channel subsampling after a transpose).
    if kh == 1
        && kw == 1
        && pt == 0
        && pl == 0
        && (oh == 0 || (oh - 1) * sh < h)
        && (ow == 0 || (ow - 1) * sw < w)
    {
        let mut out = vec![f32::NEG_INFINITY; c * oh * ow];
        for ch in 0..c {
            for oy in 0..oh {
                let srow = &x[(ch * h + oy * sh) * w..(ch * h + oy * sh + 1) * w];
                let orow = &mut out[(ch * oh + oy) * ow..(ch * oh + oy + 1) * ow];
                if sw == 1 && w >= ow {
                    orow.copy_from_slice(&srow[..ow]);
                    continue;
                }
                if sw == 2 {
                    let mut ox = 0usize;
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        while ox + 4 <= ow && 2 * ox + 8 <= w {
                            let v = vld2q_f32(srow.as_ptr().add(2 * ox)).0;
                            vst1q_f32(orow.as_mut_ptr().add(ox), v);
                            ox += 4;
                        }
                    }
                    while ox < ow {
                        orow[ox] = srow[2 * ox];
                        ox += 1;
                    }
                    continue;
                }
                if sw == 4 {
                    let mut ox = 0usize;
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        while ox + 4 <= ow && 4 * ox + 16 <= w {
                            let v = vld4q_f32(srow.as_ptr().add(4 * ox)).0;
                            vst1q_f32(orow.as_mut_ptr().add(ox), v);
                            ox += 4;
                        }
                    }
                    while ox < ow {
                        orow[ox] = srow[4 * ox];
                        ox += 1;
                    }
                    continue;
                }
                for ox in 0..ow {
                    orow[ox] = srow[ox * sw];
                }
            }
        }
        return out;
    }
    // 3x3 kernel with vertical stride 1 and horizontal stride 2, unpadded
    // (e.g. LPRNet's pooling stages). Separable horizontal max3/stride2 then
    // vertical max3/stride1.
    if kh == 3 && kw == 3 && sh == 1 && sw == 2 && pt == 0 && pl == 0 && h >= 3 && w >= 3 {
        let mut out = vec![f32::NEG_INFINITY; c * oh * ow];
        let mut hbuf = vec![f32::NEG_INFINITY; h * ow];
        for ch in 0..c {
            for y in 0..h {
                let row = &x[(ch * h + y) * w..(ch * h + y + 1) * w];
                let hr = &mut hbuf[y * ow..(y + 1) * ow];
                let mut ox = 0usize;
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    while ox + 4 <= ow && 2 * ox + 10 <= w {
                        let p = row.as_ptr().add(2 * ox);
                        let e = vld2q_f32(p).0;
                        let o = vld2q_f32(p).1;
                        let e2 = vld2q_f32(p.add(2)).0;
                        let m = vmaxq_f32(vmaxq_f32(e, o), e2);
                        vst1q_f32(hr.as_mut_ptr().add(ox), m);
                        ox += 4;
                    }
                }
                while ox < ow {
                    let i = 2 * ox;
                    hr[ox] = row[i].max(row[i + 1]).max(row[i + 2]);
                    ox += 1;
                }
            }
            for oy in 0..oh {
                let orow = &mut out[(ch * oh + oy) * ow..(ch * oh + oy + 1) * ow];
                let r0 = &hbuf[oy * ow..(oy + 1) * ow];
                let r1 = &hbuf[(oy + 1) * ow..(oy + 2) * ow];
                let r2 = &hbuf[(oy + 2) * ow..(oy + 3) * ow];
                let mut i = 0usize;
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    while i + 4 <= ow {
                        let a = vld1q_f32(r0.as_ptr().add(i));
                        let b = vld1q_f32(r1.as_ptr().add(i));
                        let cc = vld1q_f32(r2.as_ptr().add(i));
                        vst1q_f32(
                            orow.as_mut_ptr().add(i),
                            vmaxq_f32(vmaxq_f32(a, b), cc),
                        );
                        i += 4;
                    }
                }
                while i < ow {
                    orow[i] = r0[i].max(r1[i]).max(r2[i]);
                    i += 1;
                }
            }
        }
        return out;
    }
    if kh == 3 && kw == 3 && sh == 1 && sw == 1 && pt == 0 && pl == 0 && h >= 3 && w >= 3 {
        let mut out = vec![f32::NEG_INFINITY; c * oh * ow];
        let mut hbuf = vec![f32::NEG_INFINITY; h * ow];
        for ch in 0..c {
            for y in 0..h {
                let row = &x[(ch * h + y) * w..(ch * h + y + 1) * w];
                let hr = &mut hbuf[y * ow..(y + 1) * ow];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let mut i = 0usize;
                    while i + 4 <= ow {
                        let a = vld1q_f32(row.as_ptr().add(i));
                        let b = vld1q_f32(row.as_ptr().add(i + 1));
                        let cc = vld1q_f32(row.as_ptr().add(i + 2));
                        vst1q_f32(
                            hr.as_mut_ptr().add(i),
                            vmaxq_f32(vmaxq_f32(a, b), cc),
                        );
                        i += 4;
                    }
                    while i < ow {
                        hr[i] = row[i].max(row[i + 1]).max(row[i + 2]);
                        i += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for i in 0..ow {
                    hr[i] = row[i].max(row[i + 1]).max(row[i + 2]);
                }
            }
            for oy in 0..oh {
                let orow = &mut out[(ch * oh + oy) * ow..(ch * oh + oy + 1) * ow];
                let r0 = &hbuf[oy * ow..(oy + 1) * ow];
                let r1 = &hbuf[(oy + 1) * ow..(oy + 2) * ow];
                let r2 = &hbuf[(oy + 2) * ow..(oy + 3) * ow];
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let mut i = 0usize;
                    while i + 4 <= ow {
                        let a = vld1q_f32(r0.as_ptr().add(i));
                        let b = vld1q_f32(r1.as_ptr().add(i));
                        let cc = vld1q_f32(r2.as_ptr().add(i));
                        vst1q_f32(
                            orow.as_mut_ptr().add(i),
                            vmaxq_f32(vmaxq_f32(a, b), cc),
                        );
                        i += 4;
                    }
                    while i < ow {
                        orow[i] = r0[i].max(r1[i]).max(r2[i]);
                        i += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for i in 0..ow {
                    orow[i] = r0[i].max(r1[i]).max(r2[i]);
                }
            }
        }
        return out;
    }
    let mut out = vec![f32::NEG_INFINITY; c * oh * ow];
    let mut hbuf = vec![f32::NEG_INFINITY; h * ow];
    for ch in 0..c {
        for y in 0..h {
            let row = &x[(ch * h + y) * w..(ch * h + y + 1) * w];
            let hrow = &mut hbuf[y * ow..(y + 1) * ow];
            for ox in 0..ow {
                let ix0 = ox as isize * sw as isize - pl as isize;
                let klo = (-ix0).max(0) as usize;
                let khi = (w as isize - ix0).clamp(0, kw as isize) as usize;
                let mut m = f32::NEG_INFINITY;
                for k in klo..khi {
                    let v = row[(ix0 as usize) + k];
                    if v > m {
                        m = v;
                    }
                }
                hrow[ox] = m;
            }
        }
        for oy in 0..oh {
            let outrow = &mut out[(ch * oh + oy) * ow..(ch * oh + oy + 1) * ow];
            let iy0 = oy as isize * sh as isize - pt as isize;
            let klo = (-iy0).max(0) as usize;
            let khi = (h as isize - iy0).clamp(0, kh as isize) as usize;
            for ky in klo..khi {
                let hrow = &hbuf[((iy0 as usize) + ky) * ow..((iy0 as usize) + ky + 1) * ow];
                for ox in 0..ow {
                    if hrow[ox] > outrow[ox] {
                        outrow[ox] = hrow[ox];
                    }
                }
            }
        }
    }
    out
}

/// CPU AveragePool (NCHW, N=1, count excludes padding) with separable passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn avgpool_f32(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
) -> Vec<f32> {
    // General unpadded separable average pool (valid windows, no edge
    // padding): vertical sum first across the full row width (NEON), then
    // horizontal window sum (NEON across 4 outputs for stride 2). Counts are
    // constant kh*kw because every window lies inside the input.
    if pt == 0
        && pl == 0
        && oh > 0
        && ow > 0
        && (oh - 1) * sh + kh <= h
        && (ow - 1) * sw + kw <= w
    {
        let mut out = vec![0f32; c * oh * ow];
        let inv = 1.0f32 / (kh * kw) as f32;
        let mut vrow = vec![0f32; w];
        for ch in 0..c {
            let xch = &x[ch * h * w..(ch + 1) * h * w];
            for oy in 0..oh {
                let y0 = oy * sh;
                vrow.copy_from_slice(&xch[y0 * w..(y0 + 1) * w]);
                for ky in 1..kh {
                    let row = &xch[(y0 + ky) * w..(y0 + ky + 1) * w];
                    let mut i = 0usize;
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        while i + 4 <= w {
                            let a = vld1q_f32(vrow.as_ptr().add(i));
                            let b = vld1q_f32(row.as_ptr().add(i));
                            vst1q_f32(vrow.as_mut_ptr().add(i), vaddq_f32(a, b));
                            i += 4;
                        }
                    }
                    while i < w {
                        vrow[i] += row[i];
                        i += 1;
                    }
                }
                let orow = &mut out[(ch * oh + oy) * ow..(ch * oh + oy + 1) * ow];
                if sw == 2 && kw <= 16 {
                    let mut ox = 0usize;
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        while ox + 4 <= ow && 2 * ox + kw + 7 <= w {
                            let p = vrow.as_ptr().add(2 * ox);
                            let mut acc = vdupq_n_f32(0.0);
                            for k in 0..kw {
                                acc = vaddq_f32(acc, vld2q_f32(p.add(k)).0);
                            }
                            vst1q_f32(
                                orow.as_mut_ptr().add(ox),
                                vmulq_f32(acc, vdupq_n_f32(inv)),
                            );
                            ox += 4;
                        }
                    }
                    while ox < ow {
                        let base = ox * 2;
                        let mut s = 0f32;
                        for k in 0..kw {
                            s += vrow[base + k];
                        }
                        orow[ox] = s * inv;
                        ox += 1;
                    }
                } else if sw == 1 && kw <= 16 {
                    let mut ox = 0usize;
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        while ox + 4 <= ow && ox + kw + 3 <= w {
                            let p = vrow.as_ptr().add(ox);
                            let mut acc = vdupq_n_f32(0.0);
                            for k in 0..kw {
                                acc = vaddq_f32(acc, vld1q_f32(p.add(k)));
                            }
                            vst1q_f32(
                                orow.as_mut_ptr().add(ox),
                                vmulq_f32(acc, vdupq_n_f32(inv)),
                            );
                            ox += 4;
                        }
                    }
                    while ox < ow {
                        let base = ox * sw;
                        let mut s = 0f32;
                        for k in 0..kw {
                            s += vrow[base + k];
                        }
                        orow[ox] = s * inv;
                        ox += 1;
                    }
                } else {
                    for ox in 0..ow {
                        let base = ox * sw;
                        let mut s = 0f32;
                        for k in 0..kw {
                            s += vrow[base + k];
                        }
                        orow[ox] = s * inv;
                    }
                }
            }
        }
        return out;
    }
    if kh == sh && kw == sw && pt == 0 && pl == 0 && h >= oh * kh && w >= ow * kw {
        // Non-overlapping block pooling (e.g. 8x8/s8, 4x4/s4).
        let mut out = vec![0f32; c * oh * ow];
        let inv = 1.0f32 / (kh * kw) as f32;
        for ch in 0..c {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = 0f32;
                    for ky in 0..kh {
                        let row = &x[((ch * h + oy * kh + ky) * w) + ox * kw
                            ..((ch * h + oy * kh + ky) * w) + (ox + 1) * kw];
                        let mut i = 0usize;
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            use std::arch::aarch64::*;
                            let mut v = vdupq_n_f32(0.0);
                            while i + 4 <= row.len() {
                                v = vaddq_f32(v, vld1q_f32(row.as_ptr().add(i)));
                                i += 4;
                            }
                            sum += vaddvq_f32(v);
                        }
                        while i < row.len() {
                            sum += row[i];
                            i += 1;
                        }
                    }
                    out[(ch * oh + oy) * ow + ox] = sum * inv;
                }
            }
        }
        return out;
    }
    if kh == 3 && kw == 3 && sh == 2 && sw == 2 && pt == 1 && pl == 1 && w >= 2 && ow > 0 && oh > 0 {
        // Fast 3x3/stride2/pad1 path: horizontal sums per row, then
        // vectorised vertical sums with precomputed x-window counts.
        let mut invx = vec![0f32; ow];
        for ox in 0..ow {
            let ix = (ox * 2) as isize - 1;
            let mut cnt = 0usize;
            for k in 0..3 {
                let q = ix + k as isize;
                if q >= 0 && q < w as isize {
                    cnt += 1;
                }
            }
            invx[ox] = 1.0 / cnt.max(1) as f32;
        }
        let ox_end = ((w - 2) / 2 + 1).min(ow);
        let mut hsum = vec![0f32; h * ow];
        let mut out = vec![0f32; c * oh * ow];
        for ch in 0..c {
            for y in 0..h {
                let row = &x[(ch * h + y) * w..(ch * h + y + 1) * w];
                let hs = &mut hsum[y * ow..(y + 1) * ow];
                let mut ox = 0usize;
                while ox < ow {
                    if ox >= 1 && ox + 4 <= ox_end && 2 * ox + 7 < w {
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            use std::arch::aarch64::*;
                            let e0 = ox * 2;
                            let p = row.as_ptr().add(e0);
                            let l4 = vld2q_f32(p.sub(1)).0;
                            let cr = vld2q_f32(p);
                            let c4 = cr.0;
                            let r4 = cr.1;
                            let s = vaddq_f32(vaddq_f32(l4, c4), r4);
                            vst1q_f32(hs.as_mut_ptr().add(ox), s);
                            ox += 4;
                            continue;
                        }
                    }
                    if ox >= 1 && ox < ox_end {
                        let i = ox * 2 - 1;
                        hs[ox] = row[i] + row[i + 1] + row[i + 2];
                    } else {
                        let ix = (ox * 2) as isize - 1;
                        let mut s = 0f32;
                        for k in 0..3 {
                            let q = ix + k as isize;
                            if q >= 0 && q < w as isize {
                                s += row[q as usize];
                            }
                        }
                        hs[ox] = s;
                    }
                    ox += 1;
                }
            }
            for oy in 0..oh {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let outp = out.as_mut_ptr().add((ch * oh + oy) * ow);
                    std::ptr::write_bytes(outp, 0u8, ow);
                    let mut yc = 0f32;
                    for ky in 0..3 {
                        let iy = (oy * 2) as isize + ky as isize - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        yc += 1.0;
                        let hp = hsum.as_ptr().add(iy as usize * ow);
                        let mut i = 0usize;
                        while i + 4 <= ow {
                            let a = vld1q_f32(outp.add(i));
                            let b = vld1q_f32(hp.add(i));
                            vst1q_f32(outp.add(i), vaddq_f32(a, b));
                            i += 4;
                        }
                        while i < ow {
                            *outp.add(i) += *hp.add(i);
                            i += 1;
                        }
                    }
                    let invy = 1.0 / yc.max(1.0);
                    let mut i = 0usize;
                    while i + 4 <= ow {
                        let a = vld1q_f32(outp.add(i));
                        let iv = vld1q_f32(invx.as_ptr().add(i));
                        vst1q_f32(
                            outp.add(i),
                            vmulq_f32(vmulq_f32(a, iv), vdupq_n_f32(invy)),
                        );
                        i += 4;
                    }
                    while i < ow {
                        *outp.add(i) *= invx[i] * invy;
                        i += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let base = (ch * oh + oy) * ow;
                    let mut yc = 0f32;
                    for ky in 0..3 {
                        let iy = (oy * 2) as isize + ky as isize - 1;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        yc += 1.0;
                        for ox in 0..ow {
                            out[base + ox] += hsum[iy as usize * ow + ox];
                        }
                    }
                    for ox in 0..ow {
                        out[base + ox] *= invx[ox] / yc.max(1.0);
                    }
                }
            }
        }
        return out;
    }
    let mut out = vec![0f32; c * oh * ow];
    let mut hsum = vec![0f32; h * ow];
    let mut hcnt = vec![0f32; h * ow];
    let mut cntrow = vec![0f32; ow];
    for ch in 0..c {
        for y in 0..h {
            let row = &x[(ch * h + y) * w..(ch * h + y + 1) * w];
            let srow = &mut hsum[y * ow..(y + 1) * ow];
            let crow = &mut hcnt[y * ow..(y + 1) * ow];
            for ox in 0..ow {
                let ix0 = ox as isize * sw as isize - pl as isize;
                let klo = (-ix0).max(0) as usize;
                let khi = (w as isize - ix0).clamp(0, kw as isize) as usize;
                let mut sum = 0f32;
                for k in klo..khi {
                    sum += row[(ix0 as usize) + k];
                }
                srow[ox] = sum;
                crow[ox] = (khi.saturating_sub(klo)) as f32;
            }
        }
        for oy in 0..oh {
            let outrow = &mut out[(ch * oh + oy) * ow..(ch * oh + oy + 1) * ow];
            outrow.fill(0.0);
            cntrow.fill(0.0);
            let iy0 = oy as isize * sh as isize - pt as isize;
            let klo = (-iy0).max(0) as usize;
            let khi = (h as isize - iy0).clamp(0, kh as isize) as usize;
            for ky in klo..khi {
                let sy = (iy0 as usize) + ky;
                let srow = &hsum[sy * ow..(sy + 1) * ow];
                let crow = &hcnt[sy * ow..(sy + 1) * ow];
                for ox in 0..ow {
                    outrow[ox] += srow[ox];
                    cntrow[ox] += crow[ox];
                }
            }
            for ox in 0..ow {
                outrow[ox] /= cntrow[ox].max(1.0);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_naive() {
        for &(m, k, n) in &[(1, 5, 7), (2, 3, 9), (5, 65, 17), (9, 70, 67)] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0).collect();
            let mut c = vec![0.0f32; m * n];
            matmul_f32_add(&a, &b, &mut c, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let mut s = 0.0f32;
                    for t in 0..k {
                        s += a[i * k + t] * b[t * n + j];
                    }
                    assert!((c[i * n + j] - s).abs() < 2e-4, "m={m} k={k} n={n} ({i},{j})");
                }
            }
        }
    }

    #[test]
    fn activations_close_to_scalar_reference() {
        let xs: Vec<f32> = (-200..=200).map(|i| i as f32 * 0.05).collect();
        let sig = sigmoid_slice(&xs);
        let erfv = erf_slice(&xs);
        for (i, &x) in xs.iter().enumerate() {
            let ref_sig = 1.0 / (1.0 + (-x).exp());
            assert!((sig[i] - ref_sig).abs() < 2e-6, "sigmoid {x}");
            // A&S 7.1.26 polynomial reference.
            let sign = if x < 0.0 { -1.0 } else { 1.0 };
            let ax = x.abs();
            let t = 1.0 / (1.0 + 0.327_591_1 * ax);
            let poly = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_7) * t
                - 0.284_496_74)
                * t
                + 0.254_829_6)
                * t;
            let ref_erf = sign * (1.0 - poly * (-ax * ax).exp());
            assert!((erfv[i] - ref_erf).abs() < 5e-5, "erf {x}");
        }
    }

    #[test]
    fn q8_matmul_approx() {
        let m = 2;
        let k = 70;
        let n = 67;
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 31 % 101) as f32 - 50.0) / 50.0).collect();
        let w: Vec<f32> = (0..k * n).map(|i| ((i * 17 % 97) as f32 - 48.0) / 24.0).collect();
        let (bq, scales) = q8_pack_weight(&w, k, n);
        let got = matmul_q8(&a, m, &bq, &scales, k, n, &[]);
        for r in 0..m {
            for j in 0..n {
                let mut s = 0.0f32;
                for i in 0..k {
                    s += a[r * k + i] * w[i * n + j];
                }
                let err = (got[r * n + j] - s).abs();
                assert!(err < 3.0 + 0.03 * s.abs(), "q8 err {err} at {r},{j}");
            }
        }
    }

    #[test]
    fn softmax_normalizes() {
        let x: Vec<f32> = (0..24).map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.4).collect();
        let y = softmax_last(&x, 3, 8);
        for r in 0..3 {
            let s: f32 = y[r * 8..(r + 1) * 8].iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
            assert!(y[r * 8..(r + 1) * 8].iter().all(|&v| v >= 0.0));
        }
    }

    fn naive_matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0f32;
                for t in 0..k {
                    s += a[i * k + t] * b[t * n + j];
                }
                out[i * n + j] = s;
            }
        }
        out
    }

    #[test]
    fn matmul_shapes_tails_and_batched() {
        let cases = [
            (1usize, 1usize, 1usize),
            (1, 5, 7),
            (2, 3, 9),
            (3, 16, 17),
            (4, 5, 4),
            (4, 16, 16),
            (5, 65, 17),
            (7, 70, 67),
            (8, 129, 130),
            (9, 12, 63),
            (12, 64, 64),
            (12, 12, 64),
            (16, 7, 15),
            (4, 65, 3),
            (5, 4, 33),
        ];
        for &(m, k, n) in &cases {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0)
                .collect();
            let c0: Vec<f32> = (0..m * n)
                .map(|i| ((i * 11 % 29) as f32 - 14.0) / 20.0)
                .collect();
            let mut c = c0.clone();
            matmul_f32_add(&a, &b, &mut c, m, k, n);
            let base = naive_matmul(&a, &b, m, k, n);
            for idx in 0..m * n {
                let want = c0[idx] + base[idx];
                assert!(
                    (c[idx] - want).abs() < 5e-4,
                    "m={m} k={k} n={n} idx={idx}: {} vs {want}",
                    c[idx]
                );
            }
        }
        // Batched contiguous path matches per-batch calls and add semantics.
        for &batch in &[1usize, 3, 5] {
            let (m, k, n) = (5usize, 7usize, 9usize);
            let a: Vec<f32> = (0..batch * m * k)
                .map(|i| ((i * 13 % 41) as f32 - 20.0) / 25.0)
                .collect();
            let b: Vec<f32> = (0..batch * k * n)
                .map(|i| ((i * 17 % 43) as f32 - 21.0) / 24.0)
                .collect();
            let c0: Vec<f32> = (0..batch * m * n)
                .map(|i| ((i * 7 % 19) as f32 - 9.0) / 30.0)
                .collect();
            let mut c = c0.clone();
            matmul_f32_batched(&a, &b, &mut c, batch, m, k, n);
            for bi in 0..batch {
                let part = naive_matmul(
                    &a[bi * m * k..(bi + 1) * m * k],
                    &b[bi * k * n..(bi + 1) * k * n],
                    m,
                    k,
                    n,
                );
                for idx in 0..m * n {
                    let want = c0[bi * m * n + idx] + part[idx];
                    assert!((c[bi * m * n + idx] - want).abs() < 2e-4);
                }
            }
        }
    }

    #[test]
    fn q8_matmul_tails_and_bias() {
        let cases = [
            (1usize, 5usize, 1usize, 0usize),
            (2, 8, 2, 2),
            (3, 9, 3, 3),
            (4, 16, 5, 5),
            (5, 17, 7, 0),
            (7, 70, 13, 13),
            (8, 64, 130, 0),
            (9, 129, 67, 67),
            (6, 33, 131, 37),
        ];
        for &(m, k, n, blen) in &cases {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 31 % 101) as f32 - 50.0) / 50.0 + 0.02)
                .collect();
            let w: Vec<f32> = (0..k * n)
                .map(|i| ((i * 17 % 97) as f32 - 48.0) / 24.0)
                .collect();
            let bias: Vec<f32> = (0..blen)
                .map(|j| ((j * 13 % 17) as f32 - 8.0) / 10.0)
                .collect();
            let (bq, scales) = q8_pack_weight(&w, k, n);
            let got = matmul_q8(&a, m, &bq, &scales, k, n, &bias);
            let mut want = naive_matmul(&a, &w, m, k, n);
            for r in 0..m {
                for j in 0..n {
                    if j < bias.len() {
                        want[r * n + j] += bias[j];
                    }
                    let err = (got[r * n + j] - want[r * n + j]).abs();
                    assert!(
                        err < 1.5 + 0.03 * want[r * n + j].abs(),
                        "q8 m={m} k={k} n={n} blen={blen} at {r},{j}: {err}"
                    );
                }
            }
        }
        // All-zero input rows still receive the bias term.
        let (m, k, n) = (5usize, 12usize, 13usize);
        let mut a = vec![0.0f32; m * k];
        for r in 1..m - 1 {
            for i in 0..k {
                a[r * k + i] = (((r * k + i) * 7 % 23) as f32 - 11.0) / 11.0;
            }
        }
        let w: Vec<f32> = (0..k * n)
            .map(|i| ((i * 19 % 31) as f32 - 15.0) / 15.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|j| j as f32 * 0.25 - 1.0).collect();
        let (bq, scales) = q8_pack_weight(&w, k, n);
        let got = matmul_q8(&a, m, &bq, &scales, k, n, &bias);
        for j in 0..n {
            assert!((got[j] - bias[j]).abs() < 1e-6, "zero row bias at {j}");
            assert!((got[(m - 1) * n + j] - bias[j]).abs() < 1e-6);
        }
    }

    #[test]
    fn transpose_2d_and_rank4_match_naive() {
        for &(r, c) in &[
            (0usize, 0usize),
            (0, 5),
            (5, 0),
            (1, 1),
            (1, 7),
            (7, 1),
            (2, 3),
            (31, 47),
            (65, 33),
            (128, 128),
            (1024, 64),
        ] {
            let src: Vec<f32> = (0..r * c).map(|i| i as f32).collect();
            let mut dst = vec![-1f32; r * c];
            transpose_2d_tiled(&src, &mut dst, r, c);
            for i in 0..r {
                for j in 0..c {
                    assert_eq!(dst[j * r + i], src[i * c + j], "2d {r}x{c}");
                }
            }
        }
        let mut perms = Vec::new();
        for a in 0..4 {
            for b in 0..4 {
                if b == a {
                    continue;
                }
                for c in 0..4 {
                    if c == a || c == b {
                        continue;
                    }
                    let d = 6 - a - b - c;
                    perms.push([a, b, c, d]);
                }
            }
        }
        assert_eq!(perms.len(), 24);
        for &dims in &[
            [2usize, 3, 4, 5],
            [1, 3, 4, 5],
            [3, 1, 2, 4],
            [2, 3, 1, 5],
            [1, 2, 1, 3],
            [0, 3, 4, 5],
        ] {
            let total: usize = dims.iter().product();
            let src: Vec<f32> = (0..total).map(|i| i as f32 * 0.5).collect();
            let in_st = [dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1];
            for p in &perms {
                let mut got = vec![-1f32; total];
                transpose_4d(&src, &mut got, &dims, p);
                let od = [dims[p[0]], dims[p[1]], dims[p[2]], dims[p[3]]];
                for a0 in 0..od[0] {
                    for a1 in 0..od[1] {
                        for a2 in 0..od[2] {
                            for a3 in 0..od[3] {
                                let out_idx =
                                    ((a0 * od[1] + a1) * od[2] + a2) * od[3] + a3;
                                let coords = [[a0, a1, a2, a3], [a0, a1, a2, a3]];
                                let mut ii = [0usize; 4];
                                for k in 0..4 {
                                    ii[p[k]] = coords[0][k];
                                }
                                let in_idx = ii[0] * in_st[0]
                                    + ii[1] * in_st[1]
                                    + ii[2] * in_st[2]
                                    + ii[3] * in_st[3];
                                assert_eq!(
                                    got[out_idx], src[in_idx],
                                    "perm {p:?} dims {dims:?} at {a0},{a1},{a2},{a3}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn naive_broadcast(
        op: BinOp,
        a: &[f32],
        ad: &[usize],
        b: &[f32],
        bd: &[usize],
    ) -> Vec<f32> {
        let rank = ad.len().max(bd.len());
        let mut ai = vec![1usize; rank];
        let mut bi = vec![1usize; rank];
        ai[rank - ad.len()..].copy_from_slice(ad);
        bi[rank - bd.len()..].copy_from_slice(bd);
        let od: Vec<usize> = (0..rank).map(|i| ai[i].max(bi[i])).collect();
        let ast = broadcast_strides(ad, &od);
        let bst = broadcast_strides(bd, &od);
        let total: usize = od.iter().product();
        let mut out = Vec::with_capacity(total);
        for idx in 0..total {
            let mut rem = idx;
            let mut ao = 0usize;
            let mut bo = 0usize;
            for d in (0..rank).rev() {
                let c = rem % od[d];
                rem /= od[d];
                ao += c * ast[d];
                bo += c * bst[d];
            }
            out.push(scalar_bin(op, a[ao], b[bo]));
        }
        out
    }

    #[test]
    fn elementwise_and_broadcast_tails() {
        let lens = [0usize, 1, 3, 4, 5, 7, 15, 16, 17, 31, 63, 100];
        for &n in &lens {
            let a: Vec<f32> = (0..n)
                .map(|i| ((i * 13 % 23) as f32 - 10.5) / 7.0)
                .collect();
            let b: Vec<f32> = (0..n)
                .map(|i| ((i * 5 % 19) as f32 - 9.0) / 11.0 + 0.5)
                .collect();
            let ap: Vec<f32> = a.iter().map(|v| v.abs() + 0.01).collect();
            for &op in &[
                BinOp::Add,
                BinOp::Sub,
                BinOp::Mul,
                BinOp::Max,
                BinOp::Div,
            ] {
                let mut got = vec![0f32; n];
                binary_same(op, &a, &b, &mut got);
                for i in 0..n {
                    let want = scalar_bin(op, a[i], b[i]);
                    assert!((got[i] - want).abs() < 1e-6, "same n={n} i={i}");
                }
                let s = 1.5f32;
                binary_scalar_right(op, &a, s, &mut got);
                for i in 0..n {
                    let want = scalar_bin(op, a[i], s);
                    assert!((got[i] - want).abs() < 1e-6, "sr n={n} i={i}");
                }
                binary_scalar_left(op, s, &a, &mut got);
                for i in 0..n {
                    let want = scalar_bin(op, s, a[i]);
                    assert!((got[i] - want).abs() < 1e-6, "sl n={n} i={i}");
                }
            }
            let clipped = clip_slice(&a, -0.4, 0.6);
            let sq = square_slice(&a);
            let le = leaky_relu(&a, 0.2);
            let mut le_ip = a.clone();
            leaky_relu_inplace(&mut le_ip, 0.2);
            let rt = sqrt_slice(&ap);
            for i in 0..n {
                assert!((clipped[i] - a[i].clamp(-0.4, 0.6)).abs() < 1e-6);
                assert!((sq[i] - a[i] * a[i]).abs() < 1e-5);
                let want_le = a[i].max(0.0) + 0.2 * a[i].min(0.0);
                assert!((le[i] - want_le).abs() < 1e-6);
                assert!((le_ip[i] - want_le).abs() < 1e-6);
                assert!((rt[i] - ap[i].sqrt()).abs() < 1e-5);
            }
        }
        // Unary activations at lengths hitting vector/tail boundaries.
        for &n in &[0usize, 1, 3, 4, 5, 7, 15, 16, 17, 33, 129] {
            let x: Vec<f32> = (0..n)
                .map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.3)
                .collect();
            let sig = sigmoid_slice(&x);
            let ex = exp_slice(&x);
            let ev = erf_slice(&x);
            for i in 0..n {
                let rs = 1.0 / (1.0 + (-x[i]).exp());
                assert!((sig[i] - rs).abs() < 2e-6, "sigmoid tail {n} {i}");
                let re = x[i].exp();
                assert!(
                    (ex[i] - re).abs() < 1e-5 * re.abs().max(1e-6),
                    "exp tail {n} {i}"
                );
                assert!((ev[i] - erf_scalar(x[i])).abs() < 1e-5, "erf tail {n} {i}");
            }
        }
        // Softmax tails and rows.
        for &n in &[1usize, 3, 4, 7, 16, 17] {
            let rows = 3usize;
            let x: Vec<f32> = (0..rows * n)
                .map(|i| ((i * 5 % 17) as f32 - 8.0) * 0.2)
                .collect();
            let y = softmax_last(&x, rows, n);
            for r in 0..rows {
                let m = x[r * n..(r + 1) * n]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut denom = 0f32;
                for j in 0..n {
                    denom += (x[r * n + j] - m).exp();
                }
                for j in 0..n {
                    let want = (x[r * n + j] - m).exp() / denom;
                    assert!((y[r * n + j] - want).abs() < 1e-5);
                }
            }
        }
        // Broadcast shapes including scalar/vector and NCHW channel bias.
        let ad = [2usize, 3, 4, 5];
        let a_len: usize = ad.iter().product();
        let a: Vec<f32> = (0..a_len)
            .map(|i| ((i * 3 % 17) as f32 - 8.0) / 5.0)
            .collect();
        for &bd in &[[1usize, 3, 1, 5], [1, 1, 1, 1], [2, 3, 4, 5]] {
            let b_len: usize = bd.iter().product();
            let b: Vec<f32> = (0..b_len)
                .map(|i| ((i * 7 % 13) as f32 - 6.0) / 4.0 + 0.25)
                .collect();
            for &op in &[BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::Max] {
                let got = binary_broadcast(op, &a, &ad, &b, &bd).unwrap();
                let want = naive_broadcast(op, &a, &ad, &b, &bd);
                for i in 0..a_len {
                    assert!((got[i] - want[i]).abs() < 1e-6, "bcast {bd:?} i={i}");
                }
            }
        }
        let b_chan: Vec<f32> = (0..3).map(|i| i as f32 * 0.5).collect();
        let got = binary_broadcast(BinOp::Add, &a, &ad, &b_chan, &[1, 3, 1, 1]).unwrap();
        let want = naive_broadcast(BinOp::Add, &a, &ad, &b_chan, &[1, 3, 1, 1]);
        for i in 0..a_len {
            assert!((got[i] - want[i]).abs() < 1e-6);
        }
        assert!(binary_broadcast(BinOp::Add, &a, &[2, 3], &[1f32; 5], &[2, 4]).is_err());
    }

    #[test]
    fn reductions_match_naive() {
        for &(outer, n) in &[(1usize, 1usize), (3, 1), (2, 4), (3, 5), (4, 17), (2, 64)] {
            let x: Vec<f32> = (0..outer * n)
                .map(|i| ((i * 13 % 29) as f32 - 14.0) / 7.0)
                .collect();
            for mode in 0..=3u8 {
                let got = reduce_last(&x, outer, n, mode);
                for o in 0..outer {
                    let row = &x[o * n..(o + 1) * n];
                    let want = match mode {
                        0 => row.iter().sum::<f32>() / n as f32,
                        1 => row.iter().sum::<f32>(),
                        2 => row.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                        _ => row.iter().map(|v| v * v).sum::<f32>().sqrt(),
                    };
                    assert!(
                        (got[o] - want).abs() < 2e-4,
                        "reduce last mode={mode} outer={outer} n={n} o={o}"
                    );
                }
            }
        }
        for &(outer, n, inner) in &[
            (1usize, 1usize, 1usize),
            (2, 5, 7),
            (3, 1, 4),
            (2, 4, 1),
            (2, 3, 17),
            (1, 64, 3),
        ] {
            let x: Vec<f32> = (0..outer * n * inner)
                .map(|i| ((i * 11 % 31) as f32 - 15.0) / 9.0)
                .collect();
            for mode in 0..=3u8 {
                let got = reduce_axis(&x, outer, n, inner, mode);
                assert_eq!(got.len(), outer * inner);
                for o in 0..outer {
                    for i in 0..inner {
                        let values = (0..n).map(|j| x[(o * n + j) * inner + i]);
                        let want = match mode {
                            0 => values.clone().sum::<f32>() / n as f32,
                            1 => values.clone().sum::<f32>(),
                            2 => values
                                .clone()
                                .fold(f32::NEG_INFINITY, f32::max),
                            _ => values.map(|v| v * v).sum::<f32>().sqrt(),
                        };
                        assert!(
                            (got[o * inner + i] - want).abs() < 2e-4,
                            "reduce axis mode={mode} {outer}x{n}x{inner}"
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn attention_matches_scalar_and_head_layout() {
        for &(b, sq, sk, h, d, scale) in &[
            (1usize, 3usize, 5usize, 2usize, 4usize, 0.3f32),
            (1, 5, 17, 3, 8, 0.125),
            (2, 4, 9, 2, 8, 0.2),
        ] {
            let hid = h * d;
            let q: Vec<f32> = (0..b * sq * hid)
                .map(|i| (((i * 37) % 101) as i64 - 50) as f32 / 50.0)
                .collect();
            let k: Vec<f32> = (0..b * sk * hid)
                .map(|i| (((i * 53) % 97) as i64 - 48) as f32 / 48.0)
                .collect();
            let v: Vec<f32> = (0..b * sk * hid)
                .map(|i| (((i * 71) % 89) as i64 - 44) as f32 / 44.0)
                .collect();
            let mut got = vec![0f32; b * sq * hid];
            attention_f32(&q, &k, &v, &mut got, b, sq, sk, h, d, scale, false);
            let mut scores = vec![0f32; sq * sk];
            let mut want = vec![0f32; b * sq * hid];
            attention_scalar(
                &q, &k, &v, &mut want, b, sq, sk, h, d, scale, false, &mut scores,
            );
            let mut max_err = 0f32;
            for (a, e) in got.iter().zip(want.iter()) {
                max_err = max_err.max((a - e).abs());
            }
            assert!(max_err < 3e-4, "attention mismatch {max_err} for {:?}", (b, sq, sk, h, d));
            if b == 1 {
                let mut km = vec![0f32; k.len()];
                let mut vm = vec![0f32; v.len()];
                for hh in 0..h {
                    for t in 0..sk {
                        for c in 0..d {
                            km[(hh * sk + t) * d + c] = k[t * hid + hh * d + c];
                            vm[(hh * sk + t) * d + c] = v[t * hid + hh * d + c];
                        }
                    }
                }
                let mut gotm = vec![0f32; sq * hid];
                attention_f32(&q, &km, &vm, &mut gotm, 1, sq, sk, h, d, scale, true);
                let mut max_err = 0f32;
                for (a, e) in gotm.iter().zip(want.iter()) {
                    max_err = max_err.max((a - e).abs());
                }
                assert!(max_err < 3e-4, "head-major mismatch {max_err} for {:?}", (sq, sk, h, d));
            }
        }
    }

}
