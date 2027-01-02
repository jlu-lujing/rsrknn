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
