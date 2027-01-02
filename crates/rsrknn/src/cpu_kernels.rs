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
        let mut i = 0usize;
        while i + 4 <= n {
            let vx = vld1q_f32(p.add(i));
            let ax = vabsq_f32(vx);
            let sign = vandq_u32(vreinterpretq_u32_f32(vx), sign_mask);
            let d = vfmaq_f32(one, ax, vdupq_n_f32(0.327_591_1));
            let t = vdivq_f32(one, d);
            let mut poly = vdupq_n_f32(1.061_405_4);
            poly = vfmaq_f32(vdupq_n_f32(-1.453_152_1), poly, t);
            poly = vfmaq_f32(vdupq_n_f32(1.421_413_7), poly, t);
            poly = vfmaq_f32(vdupq_n_f32(-0.284_496_74), poly, t);
            poly = vfmaq_f32(vdupq_n_f32(0.254_829_6), poly, t);
            poly = vmulq_f32(poly, t);
            let ex = exp_vec(vnegq_f32(vmulq_f32(ax, ax)));
            let res = vsubq_f32(one, vmulq_f32(poly, ex));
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
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_7) * t - 0.284_496_74)
        * t
        + 0.254_829_6)
        * t;
    sign * (1.0 - poly * fast_exp(-ax * ax))
}

pub(crate) fn softmax_last(x: &[f32], rows: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * n];
    if n == 0 {
        return out;
    }
    for r in 0..rows {
        let row = &x[r * n..(r + 1) * n];
        let orow = &mut out[r * n..(r + 1) * n];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            if v > m {
                m = v;
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let p = row.as_ptr();
            let q = orow.as_mut_ptr();
            let mv = vdupq_n_f32(m);
            let mut i = 0usize;
            let mut sacc = vdupq_n_f32(0.0);
            while i + 4 <= n {
                let e = exp_vec(vsubq_f32(vld1q_f32(p.add(i)), mv));
                vst1q_f32(q.add(i), e);
                sacc = vaddq_f32(sacc, e);
                i += 4;
            }
            let mut sum = vaddvq_f32(sacc);
            while i < n {
                let e = fast_exp(*p.add(i) - m);
                *q.add(i) = e;
                sum += e;
                i += 1;
            }
            let inv = 1.0 / sum;
            let iv = vdupq_n_f32(inv);
            let mut j = 0usize;
            while j + 4 <= n {
                vst1q_f32(q.add(j), vmulq_f32(vld1q_f32(q.add(j)), iv));
                j += 4;
            }
            while j < n {
                *q.add(j) *= inv;
                j += 1;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut sum = 0f32;
            for (o, &v) in orow.iter_mut().zip(row.iter()) {
                let e = fast_exp(v - m);
                *o = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for o in orow.iter_mut() {
                *o *= inv;
            }
        }
    }
    out
}

#[inline(always)]
fn op8(op: BinOp, o: &mut [f32], a: &[f32], b: &[f32]) {
    match op {
        BinOp::Add => {
            for i in 0..8 { o[i] = a[i] + b[i]; }
        }
        BinOp::Sub => {
            for i in 0..8 { o[i] = a[i] - b[i]; }
        }
        BinOp::Mul => {
            for i in 0..8 { o[i] = a[i] * b[i]; }
        }
        BinOp::Max => {
            for i in 0..8 { o[i] = a[i].max(b[i]); }
        }
        BinOp::Div => {
            for i in 0..8 { o[i] = a[i] / b[i]; }
        }
    }
}

pub(crate) fn binary_same(op: BinOp, a: &[f32], b: &[f32], o: &mut [f32]) {
    let n = o.len();
    debug_assert!(a.len() == n && b.len() == n);
    let mut i = 0usize;
    while i + 8 <= n {
        op8(op, &mut o[i..i + 8], &a[i..i + 8], &b[i..i + 8]);
        i += 8;
    }
    while i < n {
        o[i] = scalar_bin(op, a[i], b[i]);
        i += 1;
    }
}

pub(crate) fn binary_scalar_right(op: BinOp, a: &[f32], s: f32, o: &mut [f32]) {
    let n = o.len();
    let mut i = 0usize;
    while i + 8 <= n {
        match op {
            BinOp::Add => for k in 0..8 { o[i + k] = a[i + k] + s; },
            BinOp::Sub => for k in 0..8 { o[i + k] = a[i + k] - s; },
            BinOp::Mul => for k in 0..8 { o[i + k] = a[i + k] * s; },
            BinOp::Max => for k in 0..8 { o[i + k] = a[i + k].max(s); },
            BinOp::Div => for k in 0..8 { o[i + k] = a[i + k] / s; },
        }
        i += 8;
    }
    while i < n {
        o[i] = scalar_bin(op, a[i], s);
        i += 1;
    }
}

pub(crate) fn binary_scalar_left(op: BinOp, s: f32, b: &[f32], o: &mut [f32]) {
    let n = o.len();
    let mut i = 0usize;
    while i + 8 <= n {
        match op {
            BinOp::Add => for k in 0..8 { o[i + k] = s + b[i + k]; },
            BinOp::Sub => for k in 0..8 { o[i + k] = s - b[i + k]; },
            BinOp::Mul => for k in 0..8 { o[i + k] = s * b[i + k]; },
            BinOp::Max => for k in 0..8 { o[i + k] = s.max(b[i + k]); },
            BinOp::Div => for k in 0..8 { o[i + k] = s / b[i + k]; },
        }
        i += 8;
    }
    while i < n {
        o[i] = scalar_bin(op, s, b[i]);
        i += 1;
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
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let mut out = vec![0f32; n];
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let mut i = 0usize;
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
    x.iter().map(|&v| v * v).collect()
}

pub(crate) fn clip_slice(x: &[f32], lo: f32, hi: f32) -> Vec<f32> {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let mut out = vec![0f32; n];
        let p = x.as_ptr();
        let q = out.as_mut_ptr();
        let lov = vdupq_n_f32(lo);
        let hiv = vdupq_n_f32(hi);
        let mut i = 0usize;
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
    x.iter().map(|&v| v.clamp(lo, hi)).collect()
}

pub(crate) fn leaky_relu(x: &[f32], alpha: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    let mut i = 0usize;
    let n = x.len();
    while i + 8 <= n {
        for k in 0..8 {
            let v = x[i + k];
            out[i + k] = v.max(0.0) + alpha * v.min(0.0);
        }
        i += 8;
    }
    while i < n {
        let v = x[i];
        out[i] = v.max(0.0) + alpha * v.min(0.0);
        i += 1;
    }
    out
}

/// Add `A (m x k) * B (k x n)` into `C (m x n)`.
pub(crate) fn matmul_f32_add(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if m <= 3 {
        for r in 0..m {
            let arow = &a[r * k..(r + 1) * k];
            let crow = &mut c[r * n..(r + 1) * n];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let cp = crow.as_mut_ptr();
                let bp = b.as_ptr();
                for kk in 0..k {
                    let av = vdupq_n_f32(arow[kk]);
                    let bpk = bp.add(kk * n);
                    let mut j = 0usize;
                    while j + 8 <= n {
                        let b0 = vld1q_f32(bpk.add(j));
                        let b1 = vld1q_f32(bpk.add(j + 4));
                        let c0 = vld1q_f32(cp.add(j));
                        let c1 = vld1q_f32(cp.add(j + 4));
                        vst1q_f32(cp.add(j), vfmaq_f32(c0, av, b0));
                        vst1q_f32(cp.add(j + 4), vfmaq_f32(c1, av, b1));
                        j += 8;
                    }
                    while j < n {
                        *cp.add(j) += arow[kk] * *bpk.add(j);
                        j += 1;
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for kk in 0..k {
                let av = arow[kk];
                let brow = &b[kk * n..(kk + 1) * n];
                for (o, &bv) in crow.iter_mut().zip(brow.iter()) {
                    *o += av * bv;
                }
            }
        }
        return;
    }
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
                let mut jc = jc0;
                while jc < j_end {
                    let cols = (j_end - jc).min(8);
                    let mut i = ic;
                    if cols == 8 {
                        while i + 4 <= i_end {
                            #[cfg(target_arch = "aarch64")]
                            unsafe {
                                use std::arch::aarch64::*;
                                let cp0 = c.as_mut_ptr().add(i * n + jc);
                                let cp1 = cp0.add(n);
                                let cp2 = cp0.add(2 * n);
                                let cp3 = cp0.add(3 * n);
                                let mut c00 = vld1q_f32(cp0);
                                let mut c01 = vld1q_f32(cp0.add(4));
                                let mut c10 = vld1q_f32(cp1);
                                let mut c11 = vld1q_f32(cp1.add(4));
                                let mut c20 = vld1q_f32(cp2);
                                let mut c21 = vld1q_f32(cp2.add(4));
                                let mut c30 = vld1q_f32(cp3);
                                let mut c31 = vld1q_f32(cp3.add(4));
                                let ap = a.as_ptr();
                                let bp = b.as_ptr();
                                for kk in pc..k_end {
                                    let bv = bp.add(kk * n + jc);
                                    let b0 = vld1q_f32(bv);
                                    let b1 = vld1q_f32(bv.add(4));
                                    let av0 = vdupq_n_f32(*ap.add(i * k + kk));
                                    let av1 = vdupq_n_f32(*ap.add((i + 1) * k + kk));
                                    let av2 = vdupq_n_f32(*ap.add((i + 2) * k + kk));
                                    let av3 = vdupq_n_f32(*ap.add((i + 3) * k + kk));
                                    c00 = vfmaq_f32(c00, av0, b0);
                                    c01 = vfmaq_f32(c01, av0, b1);
                                    c10 = vfmaq_f32(c10, av1, b0);
                                    c11 = vfmaq_f32(c11, av1, b1);
                                    c20 = vfmaq_f32(c20, av2, b0);
                                    c21 = vfmaq_f32(c21, av2, b1);
                                    c30 = vfmaq_f32(c30, av3, b0);
                                    c31 = vfmaq_f32(c31, av3, b1);
                                }
                                vst1q_f32(cp0, c00);
                                vst1q_f32(cp0.add(4), c01);
                                vst1q_f32(cp1, c10);
                                vst1q_f32(cp1.add(4), c11);
                                vst1q_f32(cp2, c20);
                                vst1q_f32(cp2.add(4), c21);
                                vst1q_f32(cp3, c30);
                                vst1q_f32(cp3.add(4), c31);
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                let mut acc = [[0f32; 8]; 4];
                                for r in 0..4 {
                                    let row = &c[(i + r) * n + jc..(i + r) * n + jc + 8];
                                    acc[r].copy_from_slice(row);
                                }
                                for kk in pc..k_end {
                                    let bv = &b[kk * n + jc..kk * n + jc + 8];
                                    let av0 = a[i * k + kk];
                                    let av1 = a[(i + 1) * k + kk];
                                    let av2 = a[(i + 2) * k + kk];
                                    let av3 = a[(i + 3) * k + kk];
                                    for t in 0..8 {
                                        let bt = bv[t];
                                        acc[0][t] += av0 * bt;
                                        acc[1][t] += av1 * bt;
                                        acc[2][t] += av2 * bt;
                                        acc[3][t] += av3 * bt;
                                    }
                                }
                                for r in 0..4 {
                                    c[(i + r) * n + jc..(i + r) * n + jc + 8]
                                        .copy_from_slice(&acc[r]);
                                }
                            }
                            i += 4;
                        }
                    }
                    while i < i_end {
                        let mut acc = [0f32; 8];
                        let row = &c[i * n + jc..i * n + jc + cols];
                        acc[..cols].copy_from_slice(row);
                        let abase = i * k;
                        for kk in pc..k_end {
                            let av = a[abase + kk];
                            let bv = &b[kk * n + jc..kk * n + jc + cols];
                            for t in 0..cols {
                                acc[t] += av * bv[t];
                            }
                        }
                        c[i * n + jc..i * n + jc + cols]
                            .copy_from_slice(&acc[..cols]);
                        i += 1;
                    }
                    jc += 8;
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
    let ng = n.div_ceil(4);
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
            out[r * n..(r + 1) * n].fill(0.0);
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
    if n % 4 == 0 && std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe {
            q8_rows_dotprod(&arep, &sas, m, bq, scales, bias, &mut out, kg, ng, n);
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
                for t in 0..4 {
                    if g * 4 + t < k {
                        acc += bq[b + t] as i32
                            * arep[base + g * 16 + t] as i32;
                    }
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
            let bv0 = if bias.len() > j0 { vld1q_f32(bias.as_ptr().add(j0)) } else { vdupq_n_f32(0.0) };
            let bv1 = if bias.len() > j0 + 4 { vld1q_f32(bias.as_ptr().add(j0 + 4)) } else { vdupq_n_f32(0.0) };
            let bv2 = if bias.len() > j0 + 8 { vld1q_f32(bias.as_ptr().add(j0 + 8)) } else { vdupq_n_f32(0.0) };
            let bv3 = if bias.len() > j0 + 12 { vld1q_f32(bias.as_ptr().add(j0 + 12)) } else { vdupq_n_f32(0.0) };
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
            let bv = if bias.len() > j0 { vld1q_f32(bias.as_ptr().add(j0)) } else { vdupq_n_f32(0.0) };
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
                    let mut v = vmulq_f32(vcvtq_f32_s32($acc), vmulq_n_f32(sc, sa));
                    if bias.len() > jj {
                        v = vaddq_f32(v, vld1q_f32(bias.as_ptr().add(jj)));
                    }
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
            let mut v = vmulq_f32(vcvtq_f32_s32(acc), vmulq_n_f32(sc, sa));
            if bias.len() > j0 {
                v = vaddq_f32(v, vld1q_f32(bias.as_ptr().add(j0)));
            }
            vst1q_f32(outp.add(j0), v);
            jg += 1;
        }
        r0 += 1;
    }
    }
}

/// Last-axis contiguous reduction: mode 0=mean, 1=sum, 2=max, 3=l2.
pub(crate) fn reduce_last(x: &[f32], outer: usize, n: usize, mode: u8) -> Vec<f32> {
    let mut out = vec![0f32; outer];
    if n == 0 {
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        for o in 0..outer {
            let row = x.as_ptr().add(o * n);
            if mode == 2 {
                let mut m = vdupq_n_f32(f32::NEG_INFINITY);
                let mut i = 0usize;
                while i + 4 <= n {
                    m = vmaxq_f32(m, vld1q_f32(row.add(i)));
                    i += 4;
                }
                let mut best = vmaxvq_f32(m);
                while i < n {
                    best = best.max(*row.add(i));
                    i += 1;
                }
                out[o] = best;
            } else {
                let mut acc = vdupq_n_f32(0.0);
                let mut i = 0usize;
                while i + 4 <= n {
                    let v = vld1q_f32(row.add(i));
                    let v = if mode == 3 { vmulq_f32(v, v) } else { v };
                    acc = vaddq_f32(acc, v);
                    i += 4;
                }
                let mut sum = vaddvq_f32(acc);
                while i < n {
                    let v = *row.add(i);
                    sum += if mode == 3 { v * v } else { v };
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
}
