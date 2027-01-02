//! W8A8 int8 fast plan for MobileNetV2-style sequential graphs.
//!
//! Calibrates per-layer activation ranges with one generic forward pass,
//! quantizes conv weights/bias per tensor (symmetric weights), and runs every
//! conv on the native int8 `ConvI8Model` path with direct int8 layer chaining,
//! fused ReLU6 (quantization range [0, max] with zp = -128), CPU int8 Add,
//! int8 GAP (dequantized to f32) and the existing fp16 Gemm classifier.
//!
//! Opt-in through `RSRCNN_INT8=1` in `Program::run`, or call
//! [`Int8Plan::build`] / [`Int8Plan::run`] directly.

use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::Arc;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::half;
use crate::ioctl::{RKNPU_MEM_CACHEABLE, RKNPU_MEM_IOMMU, RKNPU_MEM_NON_CONTIGUOUS};
use crate::ops::conv::{Conv2dShape, ConvModel};
use crate::ops::conv_i8::{
    prepare_chained_i8_job, ChainedI8Job, ConvI8Model, DirectInputI8, I8EwAdd, I8Quant,
};
use crate::ops::gemm::GemmModel;
use crate::program::{LayerOp, Program, Tensor};

#[derive(Debug, Clone, Copy)]
struct Q {
    scale: f32,
    zp: i32,
}

fn minmax(vals: &[f32]) -> Option<(f32, f32)> {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            mn = mn.min(v);
            mx = mx.max(v);
        }
    }
    if mn <= mx {
        Some((mn, mx))
    } else {
        None
    }
}

fn quant_range(mn: f32, mx: f32) -> Option<Q> {
    if !mn.is_finite() || !mx.is_finite() || mx <= mn {
        return None;
    }
    // The int8 affine grid must keep the zero point inside [-128, 127].
    // Ranges that do not contain zero are expanded to include it; the old
    // formula clamped zp and then saturated all values at one rail.
    if mn >= 0.0 {
        let scale = mx / 255.0;
        if scale > 0.0 && scale.is_finite() {
            return Some(Q { scale, zp: -128 });
        }
        return None;
    }
    if mx <= 0.0 {
        let scale = (-mn) / 255.0;
        if scale > 0.0 && scale.is_finite() {
            return Some(Q { scale, zp: 127 });
        }
        return None;
    }
    let scale = (mx - mn) / 255.0;
    if !(scale > 0.0) || !scale.is_finite() {
        return None;
    }
    let zp = (-128.0 - mn / scale).round().clamp(-128.0, 127.0) as i32;
    Some(Q { scale, zp })
}

fn fb_quant_range(mn: f32, mx: f32) -> Option<Q> {
    quant_range(mn, mx)
}

fn relu6_q(max: f32) -> Q {
    Q {
        scale: max / 255.0,
        zp: -128,
    }
}

fn quantize_weight_perc(w: &[u16], out_c: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let wf: Vec<f32> = w.iter().map(|&x| half::to_f32(x)).collect();
    let mut max_abs = vec![0f32; out_c];
    let mut max_scale = 0f32;
    for oc in 0..out_c {
        for &x in &wf[oc * k..(oc + 1) * k] {
            max_abs[oc] = max_abs[oc].max(x.abs());
        }
        max_scale = max_scale.max(max_abs[oc] / 127.0);
    }
    if max_scale <= 0.0 {
        max_scale = 1.0;
    }
    // The hardware per-channel weight multiplier is a 16-bit fixed-point
    // value (C = m / g_hw * 32768, clamped to >= 1). A channel whose weight
    // scale is more than ~30000x below the per-model maximum would clamp to
    // C=1 and get a wildly wrong gain; f16 underflow can also produce exact
    // zero rows (dead channels after BN folding), whose fallback scale must
    // not poison the maximum. Give such channels the full max_scale so their
    // bias stays exact and their (negligible) weights quantize to ~0.
    let floor_scale = max_scale / 30000.0;
    let mut scales = vec![0f32; out_c];
    let mut q = vec![0i8; wf.len()];
    for oc in 0..out_c {
        let raw = max_abs[oc] / 127.0;
        let scale = if raw >= floor_scale { raw } else { max_scale };
        scales[oc] = scale;
        let inv = 1.0 / scale;
        for i in 0..k {
            q[oc * k + i] = (wf[oc * k + i] * inv)
                .round()
                .clamp(-127.0, 127.0) as i8;
        }
    }
    (q, scales)
}

/// Fuse two consecutive linear 1x1 pointwise convs (no activation or
/// residual Add between them): y = B(A(x)). A weight is `[mid][ac]` and B
/// weight `[oc][mid]`, both row-major f16 bits; returns f16 fused weight
/// `[oc][ac]` and f32 fused bias.
fn fuse_pw_weights(
    a_shape: &Conv2dShape,
    a_w: &[u16],
    a_b: Option<&[f32]>,
    b_shape: &Conv2dShape,
    b_w: &[u16],
    b_b: Option<&[f32]>,
) -> (Vec<u16>, Vec<f32>) {
    let ac = a_shape.in_c;
    let mid = a_shape.out_c;
    let oc = b_shape.out_c;
    let aw: Vec<f64> = a_w.iter().map(|&x| half::to_f32(x) as f64).collect();
    let bw: Vec<f64> = b_w.iter().map(|&x| half::to_f32(x) as f64).collect();
    let mut wf = vec![0f64; oc * ac];
    for o in 0..oc {
        for j in 0..mid {
            let wbj = bw[o * mid + j];
            if wbj == 0.0 {
                continue;
            }
            let arow = j * ac;
            let orow = o * ac;
            for i in 0..ac {
                wf[orow + i] += wbj * aw[arow + i];
            }
        }
    }
    let w16: Vec<u16> = wf.iter().map(|&v| half::from_f32(v as f32)).collect();
    let mut fb = vec![0f32; oc];
    for o in 0..oc {
        let mut b = b_b.map(|x| x[o] as f64).unwrap_or(0.0);
        if let Some(ab) = a_b {
            for j in 0..mid {
                b += bw[o * mid + j] * ab[j] as f64;
            }
        }
        fb[o] = b as f32;
    }
    (w16, fb)
}

#[derive(Debug, Clone, Copy)]
enum Base {
    Conv(usize),
    Add(usize),
}

#[derive(Debug, Clone, Copy)]
struct NativeVal {
    base: Base,
    c: usize,
    h: usize,
    w: usize,
    out_ws: usize,
    c1_alloc: usize,
    q: Q,
}

#[derive(Debug, Clone)]
enum PlanVal {
    Native(NativeVal),
    F32 { len: usize },
}

#[derive(Debug, Clone)]
enum FbInput {
    Native { val: NativeVal, dims: Vec<usize> },
    Const { data: Arc<Vec<f32>>, dims: Vec<usize> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FbBin {
    Add,
    Sub,
    Mul,
    Max,
}

#[derive(Debug, Clone)]
enum FbOp {
    Lut(Arc<[u8; 256]>),
    Binary(FbBin),
    AvgPool {
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pads: [usize; 4],
    },
    ResizeBilinear {
        out_h: usize,
        out_w: usize,
        half_pixel: bool,
    },
    Reduce {
        mean: bool,
        axis: usize,
        keepdims: bool,
    },
    GlobalAvgPool,
    Concat {
        axis: usize,
    },
    Conv1x1 {
        weight: Arc<Vec<f32>>,
        bias: Arc<Vec<f32>>,
    },
    ConvF16 {
        shape: Conv2dShape,
        weight: Arc<Vec<u16>>,
        bias: Arc<Vec<f32>>,
    },
    ConvCached {
        idx: usize,
    },
}

struct FbConvCache {
    models: Vec<ConvModel>,
    chunk: usize,
    out_c: usize,
    in_h: usize,
    in_w: usize,
    bias: Vec<f32>,
}

impl FbConvCache {
    fn run(&mut self, dev: &Device, data: &[f32]) -> io::Result<Vec<f32>> {
        let pixels = self.in_h * self.in_w;
        let out_c = self.out_c;
        let mut out = vec![0f32; out_c * pixels];
        let mut ic0 = 0usize;
        for m in self.models.iter_mut() {
            let c_in = m.shape.in_c;
            let slice = &data[ic0 * pixels..(ic0 + c_in) * pixels];
            m.fill_from_nchw_f32(slice, self.in_h, self.in_w, None)?;
            m.submit_with_sync(dev, true)?;
            let part = m.read_out_f32();
            for (o, v) in out.iter_mut().zip(part.iter()) {
                *o += *v;
            }
            ic0 += c_in;
        }
        for oc in 0..out_c {
            if let Some(&bv) = self.bias.get(oc) {
                let row = &mut out[oc * pixels..(oc + 1) * pixels];
                for v in row {
                    *v += bv;
                }
            }
        }
        Ok(out)
    }
}

struct AddBuf {
    buffer: Buffer,
    c: usize,
    out_ws: usize,
    c1_alloc: usize,
    q: Q,
    /// True when an NPU conv writes directly into this buffer (shared concat
    /// output), so a CPU consumer must invalidate its cache range first.
    /// CPU-produced buffers need no from-device sync before CPU reads.
    np_dirty: bool,
}

#[derive(Debug, Clone)]
struct BnParams {
    /// Per-channel `x*mul + add` from input int8 to output int8, padded to
    /// 16-channel atom groups.
    mul: Vec<f32>,
    add: Vec<f32>,
    /// Fixed-point version `(x*mul_i + add_i) >> shift` when it fits.
    use_int: bool,
    mul_i: Vec<i16>,
    add_i: Vec<i32>,
    shift: u32,
}

#[derive(Debug, Clone)]
enum Step {
    Conv { model: usize, fill: bool, name: Arc<str> },
    ConvChain { models: Arc<[usize]>, job: usize, fill: bool, name: Arc<str> },
    Add {
        a: Base,
        b: Base,
        out: usize,
        c: usize,
        plane: usize,
        qa: Q,
        qb: Q,
        qout: Q,
        name: Arc<str>,
    },
    BatchNorm {
        src: Base,
        out: usize,
        c: usize,
        plane: usize,
        q: Q,
        params: Arc<BnParams>,
        name: Arc<str>,
    },
    MaxPool {
        src: Base,
        out: usize,
        c: usize,
        h: usize,
        w: usize,
        out_h: usize,
        out_w: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pt: usize,
        pl: usize,
        q: Q,
        name: Arc<str>,
    },
    Concat {
        inputs: Vec<(Base, usize, Q)>,
        out: usize,
        c: usize,
        h: usize,
        w: usize,
        q: Q,
        name: Arc<str>,
    },
    ResizeNearest {
        src: Base,
        out: usize,
        c: usize,
        in_h: usize,
        in_w: usize,
        fy: usize,
        fx: usize,
        q: Q,
        name: Arc<str>,
    },
    Output {
        src: Base,
        out_idx: usize,
        c: usize,
        h: usize,
        w: usize,
        q: Q,
        sigmoid: bool,
    },
    Gap { src: Base, c: usize, h: usize, w: usize, q: Q, name: Arc<str> },
    F32Pass,
    Gemm {
        model: usize,
        k: usize,
        n: usize,
        bias: Option<Vec<f32>>,
        alpha: f32,
        beta: f32,
    },
    GemmI8 {
        model: usize,
        k: usize,
        n: usize,
        alpha: f32,
    },
    Fallback {
        op: Arc<FbOp>,
        inputs: Vec<FbInput>,
        out: usize,
        c: usize,
        h: usize,
        w: usize,
        q: Q,
        name: Arc<str>,
        orig_cpu: Option<Arc<crate::program::CpuOp>>,
    },
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_atoms16_neon(
    a: *const u8,
    b: *const u8,
    d: *mut u8,
    base: usize,
    plane: usize,
    ma: f32,
    mb: f32,
    cc: f32,
) { unsafe {
    use std::arch::aarch64::*;
    let vma = vdupq_n_f32(ma);
    let vmb = vdupq_n_f32(mb);
    let vcc = vdupq_n_f32(cc);
    for p in 0..plane {
        let off = base + p * 16;
        let va8 = vld1q_u8(a.add(off));
        let vb8 = vld1q_u8(b.add(off));
        let va_s8 = vreinterpretq_s8_u8(va8);
        let vb_s8 = vreinterpretq_s8_u8(vb8);
        let a_lo = vmovl_s8(vget_low_s8(va_s8));
        let a_hi = vmovl_s8(vget_high_s8(va_s8));
        let b_lo = vmovl_s8(vget_low_s8(vb_s8));
        let b_hi = vmovl_s8(vget_high_s8(vb_s8));
        let a0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo)));
        let a1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_lo)));
        let a2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi)));
        let a3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(a_hi)));
        let b0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo)));
        let b1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_lo)));
        let b2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi)));
        let b3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b_hi)));
        let y0 = vaddq_f32(vaddq_f32(vmulq_f32(a0, vma), vmulq_f32(b0, vmb)), vcc);
        let y1 = vaddq_f32(vaddq_f32(vmulq_f32(a1, vma), vmulq_f32(b1, vmb)), vcc);
        let y2 = vaddq_f32(vaddq_f32(vmulq_f32(a2, vma), vmulq_f32(b2, vmb)), vcc);
        let y3 = vaddq_f32(vaddq_f32(vmulq_f32(a3, vma), vmulq_f32(b3, vmb)), vcc);
        let i0 = vcvtnq_s32_f32(y0);
        let i1 = vcvtnq_s32_f32(y1);
        let i2 = vcvtnq_s32_f32(y2);
        let i3 = vcvtnq_s32_f32(y3);
        let p0 = vqmovn_s32(i0);
        let p1 = vqmovn_s32(i1);
        let p2 = vqmovn_s32(i2);
        let p3 = vqmovn_s32(i3);
        let lo = vqmovn_s16(vcombine_s16(p0, p1));
        let hi = vqmovn_s16(vcombine_s16(p2, p3));
        let out = vcombine_s8(lo, hi);
        vst1q_s8(d.add(off) as *mut i8, out);
    }
}}


#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_atoms16_i16_neon(
    a: *const u8,
    b: *const u8,
    d: *mut u8,
    base: usize,
    plane: usize,
    qa: i16,
    qb: i16,
    kc: i32,
    shift: u32,
) { unsafe {
    use std::arch::aarch64::*;
    let vqa = vdup_n_s16(qa);
    let vqb = vdup_n_s16(qb);
    let vkc = vdupq_n_s32(kc);
    let vhalf = vdupq_n_s32(1i32 << (shift - 1));
    let vshift = vdupq_n_s32(-(shift as i32));
    for p in 0..plane {
        let off = base + p * 16;
        let va = vld1q_s8(a.add(off) as *const i8);
        let vb = vld1q_s8(b.add(off) as *const i8);
        let al = vmovl_s8(vget_low_s8(va));
        let ah = vmovl_s8(vget_high_s8(va));
        let bl = vmovl_s8(vget_low_s8(vb));
        let bh = vmovl_s8(vget_high_s8(vb));
        let r0 = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(al), vqa),
                vmull_s16(vget_low_s16(bl), vqb),
            ),
            vkc,
        );
        let r1 = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_high_s16(al), vqa),
                vmull_s16(vget_high_s16(bl), vqb),
            ),
            vkc,
        );
        let r2 = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(ah), vqa),
                vmull_s16(vget_low_s16(bh), vqb),
            ),
            vkc,
        );
        let r3 = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_high_s16(ah), vqa),
                vmull_s16(vget_high_s16(bh), vqb),
            ),
            vkc,
        );
        let r0 = vshlq_s32(vaddq_s32(r0, vhalf), vshift);
        let r1 = vshlq_s32(vaddq_s32(r1, vhalf), vshift);
        let r2 = vshlq_s32(vaddq_s32(r2, vhalf), vshift);
        let r3 = vshlq_s32(vaddq_s32(r3, vhalf), vshift);
        let p0 = vqmovn_s32(r0);
        let p1 = vqmovn_s32(r1);
        let p2 = vqmovn_s32(r2);
        let p3 = vqmovn_s32(r3);
        let lo = vqmovn_s16(vcombine_s16(p0, p1));
        let hi = vqmovn_s16(vcombine_s16(p2, p3));
        vst1q_s8(d.add(off) as *mut i8, vcombine_s8(lo, hi));
    }
}}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_atoms16_fast_neon(
    a: *const u8,
    b: *const u8,
    d: *mut u8,
    base: usize,
    plane: usize,
    ma: i16,
    mb: i16,
    cc: i16,
) { unsafe {
    use std::arch::aarch64::*;
    let vma = vdupq_n_s16(ma);
    let vmb = vdupq_n_s16(mb);
    let vcc = vdupq_n_s16(cc);
    for p in 0..plane {
        let off = base + p * 16;
        let va = vld1q_s8(a.add(off) as *const i8);
        let vb = vld1q_s8(b.add(off) as *const i8);
        let al = vmovl_s8(vget_low_s8(va));
        let ah = vmovl_s8(vget_high_s8(va));
        let bl = vmovl_s8(vget_low_s8(vb));
        let bh = vmovl_s8(vget_high_s8(vb));
        let rl = vaddq_s16(
            vaddq_s16(vqrdmulhq_s16(al, vma), vqrdmulhq_s16(bl, vmb)),
            vcc,
        );
        let rh = vaddq_s16(
            vaddq_s16(vqrdmulhq_s16(ah, vma), vqrdmulhq_s16(bh, vmb)),
            vcc,
        );
        let o8 = vcombine_s8(vqmovn_s16(rl), vqmovn_s16(rh));
        vst1q_s8(d.add(off) as *mut i8, o8);
    }
}}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn requant_atoms16_i16_neon(
    a: *const u8,
    d: *mut u8,
    base: usize,
    plane: usize,
    ma: i16,
    ca: i32,
    shift: u32,
) { unsafe {
    use std::arch::aarch64::*;
    let vma = vdup_n_s16(ma);
    let vca = vdupq_n_s32(ca);
    let vhalf = vdupq_n_s32(1i32 << (shift - 1));
    let vshift = vdupq_n_s32(-(shift as i32));
    for p in 0..plane {
        let off = base + p * 16;
        let va = vld1q_s8(a.add(off) as *const i8);
        let al = vmovl_s8(vget_low_s8(va));
        let ah = vmovl_s8(vget_high_s8(va));
        let r0 = vaddq_s32(vmull_s16(vget_low_s16(al), vma), vca);
        let r1 = vaddq_s32(vmull_s16(vget_high_s16(al), vma), vca);
        let r2 = vaddq_s32(vmull_s16(vget_low_s16(ah), vma), vca);
        let r3 = vaddq_s32(vmull_s16(vget_high_s16(ah), vma), vca);
        let r0 = vshlq_s32(vaddq_s32(r0, vhalf), vshift);
        let r1 = vshlq_s32(vaddq_s32(r1, vhalf), vshift);
        let r2 = vshlq_s32(vaddq_s32(r2, vhalf), vshift);
        let r3 = vshlq_s32(vaddq_s32(r3, vhalf), vshift);
        let p0 = vqmovn_s32(r0);
        let p1 = vqmovn_s32(r1);
        let p2 = vqmovn_s32(r2);
        let p3 = vqmovn_s32(r3);
        let lo = vqmovn_s16(vcombine_s16(p0, p1));
        let hi = vqmovn_s16(vcombine_s16(p2, p3));
        vst1q_s8(d.add(off) as *mut i8, vcombine_s8(lo, hi));
    }
}}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn requant_atoms16_fast_neon(
    a: *const u8,
    d: *mut u8,
    base: usize,
    plane: usize,
    ma: i16,
    ca: i16,
) { unsafe {
    use std::arch::aarch64::*;
    let vma = vdupq_n_s16(ma);
    let vca = vdupq_n_s16(ca);
    for p in 0..plane {
        let off = base + p * 16;
        let va = vld1q_s8(a.add(off) as *const i8);
        let al = vmovl_s8(vget_low_s8(va));
        let ah = vmovl_s8(vget_high_s8(va));
        let rl = vaddq_s16(vqrdmulhq_s16(al, vma), vca);
        let rh = vaddq_s16(vqrdmulhq_s16(ah, vma), vca);
        let o8 = vcombine_s8(vqmovn_s16(rl), vqmovn_s16(rh));
        vst1q_s8(d.add(off) as *mut i8, o8);
    }
}}

fn debug_compare(name: &str, got: &[f32]) {
    if let Ok(dir) = std::env::var("RSRCNN_INT8_DUMP_GOT") {
        let path = format!("{dir}/{name}.f32");
        if let Some(parent) = std::path::Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut bytes = Vec::with_capacity(got.len() * 4);
        for v in got {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let _ = std::fs::write(path, bytes);
    }
    let path = format!("/tmp/mn_ref/{name}.bin");
    let Ok(bytes) = std::fs::read(&path) else { return };
    if bytes.len() != got.len() * 4 {
        eprintln!("dbg {name}: len {} vs got {}", bytes.len() / 4, got.len());
        return;
    }
    let want: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let (mut dot, mut na, mut nb, mut maxd) = (0f64, 0f64, 0f64, 0f32);
    let (mut gmin, mut gmax, mut wmin, mut wmax) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
    for (a, b) in got.iter().zip(want.iter()) {
        dot += (*a as f64) * (*b as f64);
        na += (*a as f64) * (*a as f64);
        nb += (*b as f64) * (*b as f64);
        maxd = maxd.max((a - b).abs());
        gmin = gmin.min(*a); gmax = gmax.max(*a);
        wmin = wmin.min(*b); wmax = wmax.max(*b);
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
    eprintln!("dbg {name}: cos={cos:.5} maxd={maxd:.4} got=[{gmin:.3},{gmax:.3}] ref=[{wmin:.3},{wmax:.3}]");
}

#[cfg(target_arch = "aarch64")]
fn fb_tr4_f32(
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
    unsafe {
        use std::arch::aarch64::*;
        let t0 = vtrn1q_f32(r0, r1);
        let t1 = vtrn2q_f32(r0, r1);
        let t2 = vtrn1q_f32(r2, r3);
        let t3 = vtrn2q_f32(r2, r3);
        let u0 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let u2 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let u1 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));
        let u3 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));
        (u0, u1, u2, u3)
    }
}

fn fb_dequant_nchw(raw: &[u8], c: usize, plane: usize, q: Q, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            use std::arch::aarch64::*;
            let groups = c.div_ceil(16);
            let off = -(q.zp as f32) * q.scale;
            let vscale = vdupq_n_f32(q.scale);
            let voff = vdupq_n_f32(off);
            const TILE: usize = 512;
            const STR: usize = TILE + 8;
            let mut tmp = vec![0f32; 16 * STR];
            for g in 0..groups {
                let nch = (c - g * 16).min(16);
                let gbase = g * plane * 16;
                let rawp = raw.as_ptr().add(gbase);
                let mut p0 = 0usize;
                while p0 < plane {
                    let cnt = (plane - p0).min(TILE);
                    let mut lp = 0usize;
                    while lp + 4 <= cnt {
                        macro_rules! cv {
                            ($k:expr) => {{
                                let b = vld1q_u8(rawp.add((p0 + lp + $k) * 16));
                                let sv = vreinterpretq_s8_u8(b);
                                let l16 = vmovl_s8(vget_low_s8(sv));
                                let h16 = vmovl_s8(vget_high_s8(sv));
                                let i0 = vmovl_s16(vget_low_s16(l16));
                                let i1 = vmovl_s16(vget_high_s16(l16));
                                let i2 = vmovl_s16(vget_low_s16(h16));
                                let i3 = vmovl_s16(vget_high_s16(h16));
                                [
                                    vfmaq_f32(voff, vcvtq_f32_s32(i0), vscale),
                                    vfmaq_f32(voff, vcvtq_f32_s32(i1), vscale),
                                    vfmaq_f32(voff, vcvtq_f32_s32(i2), vscale),
                                    vfmaq_f32(voff, vcvtq_f32_s32(i3), vscale),
                                ]
                            }};
                        }
                        let a0 = cv!(0);
                        let a1 = cv!(1);
                        let a2 = cv!(2);
                        let a3 = cv!(3);
                        let tp = tmp.as_mut_ptr();
                        for qg in 0..4 {
                            let (c0, c1, c2, c3) =
                                fb_tr4_f32(a0[qg], a1[qg], a2[qg], a3[qg]);
                            let base_ch = qg * 4;
                            vst1q_f32(tp.add(base_ch * STR + lp), c0);
                            vst1q_f32(tp.add((base_ch + 1) * STR + lp), c1);
                            vst1q_f32(tp.add((base_ch + 2) * STR + lp), c2);
                            vst1q_f32(tp.add((base_ch + 3) * STR + lp), c3);
                        }
                        lp += 4;
                    }
                    while lp < cnt {
                        let pp = p0 + lp;
                        for lane in 0..nch {
                            tmp[lane * STR + lp] =
                                (raw[gbase + pp * 16 + lane] as i8 as f32 - q.zp as f32)
                                    * q.scale;
                        }
                        lp += 1;
                    }
                    for lane in 0..nch {
                        out[(g * 16 + lane) * plane + p0..(g * 16 + lane) * plane + p0 + cnt]
                            .copy_from_slice(&tmp[lane * STR..lane * STR + cnt]);
                    }
                    p0 += cnt;
                }
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let groups = c.div_ceil(16);
        for g in 0..groups {
            let nch = (c - g * 16).min(16);
            for lane in 0..nch {
                let ch = g * 16 + lane;
                for pp in 0..plane {
                    out[ch * plane + pp] =
                        (raw[(g * plane + pp) * 16 + lane] as i8 as f32 - q.zp as f32)
                            * q.scale;
                }
            }
        }
    }
}

fn fb_encode_nchw(data: &[f32], c: usize, plane: usize, q: Q, dst: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            use std::arch::aarch64::*;
            let groups = c.div_ceil(16);
            let inv = 1.0f32 / q.scale;
            let vinv = vdupq_n_f32(inv);
            let vzp = vdupq_n_f32(q.zp as f32);
            let pad_val = -(q.zp as f32) * q.scale;
            const TILE: usize = 512;
            const STR: usize = TILE + 8;
            let mut tmp = vec![0f32; 16 * STR];
            for g in 0..groups {
                let nch = (c - g * 16).min(16);
                let gbase = g * plane * 16;
                let dstp = dst.as_mut_ptr().add(gbase);
                let mut p0 = 0usize;
                while p0 < plane {
                    let cnt = (plane - p0).min(TILE);
                    for lane in 0..nch {
                        tmp[lane * STR..lane * STR + cnt].copy_from_slice(
                            &data[(g * 16 + lane) * plane + p0
                                ..(g * 16 + lane) * plane + p0 + cnt],
                        );
                    }
                    for lane in nch..16 {
                        tmp[lane * STR..lane * STR + cnt].fill(pad_val);
                    }
                    let mut lp = 0usize;
                    while lp + 4 <= cnt {
                        let mut py = [[0u8; 16]; 4];
                        for qg in 0..4 {
                            let ch0 = qg * 4;
                            let v0 = vld1q_f32(tmp.as_ptr().add(ch0 * STR + lp));
                            let v1 = vld1q_f32(tmp.as_ptr().add((ch0 + 1) * STR + lp));
                            let v2 = vld1q_f32(tmp.as_ptr().add((ch0 + 2) * STR + lp));
                            let v3 = vld1q_f32(tmp.as_ptr().add((ch0 + 3) * STR + lp));
                            let (r0, r1, r2, r3) = fb_tr4_f32(v0, v1, v2, v3);
                            macro_rules! put {
                                ($r:expr, $pix:expr) => {{
                                    let sv = vfmaq_f32(vzp, $r, vinv);
                                    let iv = vcvtnq_s32_f32(sv);
                                    let i16v = vqmovn_s32(iv);
                                    let i16x8 = vcombine_s16(i16v, vdup_n_s16(0));
                                    let i8v = vqmovn_s16(i16x8);
                                    let low = vget_lane_u32(vreinterpret_u32_s8(i8v), 0);
                                    py[$pix][qg * 4..qg * 4 + 4]
                                        .copy_from_slice(&low.to_le_bytes());
                                }};
                            }
                            put!(r0, 0);
                            put!(r1, 1);
                            put!(r2, 2);
                            put!(r3, 3);
                        }
                        for pix in 0..4 {
                            vst1q_u8(
                                dstp.add((p0 + lp + pix) * 16),
                                vld1q_u8(py[pix].as_ptr()),
                            );
                        }
                        lp += 4;
                    }
                    while lp < cnt {
                        let pp = p0 + lp;
                        for lane in 0..16 {
                            let v = tmp[lane * STR + lp];
                            let qv = (v * inv + q.zp as f32).round().clamp(-128.0, 127.0)
                                as i8 as u8;
                            dst[gbase + pp * 16 + lane] = qv;
                        }
                        lp += 1;
                    }
                    p0 += cnt;
                }
            }
            return;
        }
    }
    #[allow(unreachable_code)]
    {
        let groups = c.div_ceil(16);
        let inv = 1.0f32 / q.scale;
        for g in 0..groups {
            let nch = (c - g * 16).min(16);
            for pp in 0..plane {
                for lane in 0..nch {
                    let v = data[(g * 16 + lane) * plane + pp];
                    let qv = (v * inv + q.zp as f32).round().clamp(-128.0, 127.0)
                        as i8 as u8;
                    dst[(g * plane + pp) * 16 + lane] = qv;
                }
                for lane in nch..16 {
                    dst[(g * plane + pp) * 16 + lane] = 0;
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn fb_avgpool_i8(
    raw: &[u8],
    src: &NativeVal,
    oh: usize,
    ow: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
    qout: Q,
    dst: &mut [u8],
) {
    unsafe {
        use std::arch::aarch64::*;
        let (c, h, w) = (src.c, src.h, src.w);
        let plane_in = h * w;
        let groups = c.div_ceil(16);
        let ratio = src.q.scale / qout.scale;
        let off = qout.zp as f32 - src.q.zp as f32 * ratio;
        let voff = vdupq_n_f32(off);
        for g in 0..groups {
            let src_g = raw.as_ptr().add(g * plane_in * 16);
            let dst_g = dst.as_mut_ptr().add(g * oh * ow * 16);
            for oy in 0..oh {
                let y0 = (oy * sh) as isize - pt as isize;
                let ky_lo = (-y0).max(0) as usize;
                let ky_hi = (h as isize - y0).clamp(0, kh as isize) as usize;
                for ox in 0..ow {
                    let x0 = (ox * sw) as isize - pl as isize;
                    let kx_lo = (-x0).max(0) as usize;
                    let kx_hi = (w as isize - x0).clamp(0, kw as isize) as usize;
                    let cnt = ((ky_hi.saturating_sub(ky_lo))
                        * (kx_hi.saturating_sub(kx_lo)))
                    .max(1);
                    let mut lo16 = vdupq_n_s16(0);
                    let mut hi16 = vdupq_n_s16(0);
                    for ky in ky_lo..ky_hi {
                        let iy = (y0 + ky as isize) as usize;
                        for kx in kx_lo..kx_hi {
                            let ix = (x0 + kx as isize) as usize;
                            let v = vld1q_s8(src_g.add((iy * w + ix) * 16) as *const i8);
                            lo16 = vaddw_s8(lo16, vget_low_s8(v));
                            hi16 = vaddw_s8(hi16, vget_high_s8(v));
                        }
                    }
                    let vfac = vdupq_n_f32(ratio / cnt as f32);
                    let l0 = vmovl_s16(vget_low_s16(lo16));
                    let l1 = vmovl_s16(vget_high_s16(lo16));
                    let h0 = vmovl_s16(vget_low_s16(hi16));
                    let h1 = vmovl_s16(vget_high_s16(hi16));
                    let f0 = vfmaq_f32(voff, vcvtq_f32_s32(l0), vfac);
                    let f1 = vfmaq_f32(voff, vcvtq_f32_s32(l1), vfac);
                    let f2 = vfmaq_f32(voff, vcvtq_f32_s32(h0), vfac);
                    let f3 = vfmaq_f32(voff, vcvtq_f32_s32(h1), vfac);
                    let p0 = vqmovn_s32(vcvtnq_s32_f32(f0));
                    let p1 = vqmovn_s32(vcvtnq_s32_f32(f1));
                    let p2 = vqmovn_s32(vcvtnq_s32_f32(f2));
                    let p3 = vqmovn_s32(vcvtnq_s32_f32(f3));
                    let lo = vqmovn_s16(vcombine_s16(p0, p1));
                    let hi = vqmovn_s16(vcombine_s16(p2, p3));
                    vst1q_s8(
                        dst_g.add((oy * ow + ox) * 16) as *mut i8,
                        vcombine_s8(lo, hi),
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn fb_resize_bilinear_i8(
    raw: &[u8],
    src: &NativeVal,
    oh: usize,
    ow: usize,
    half_pixel: bool,
    qout: Q,
    dst: &mut [u8],
) {
    unsafe {
        use std::arch::aarch64::*;
        let (c, h, w) = (src.c, src.h, src.w);
        let groups = c.div_ceil(16);
        let ratio = src.q.scale / qout.scale;
        let off = qout.zp as f32 - src.q.zp as f32 * ratio;
        let vratio = vdupq_n_f32(ratio);
        let voff = vdupq_n_f32(off);
        let mut x0s = vec![0usize; ow];
        let mut x1s = vec![0usize; ow];
        let mut wxs = vec![0f32; ow];
        let wl = w.saturating_sub(1);
        for ox in 0..ow {
            let fx = if half_pixel {
                (ox as f64 + 0.5) * w as f64 / ow as f64 - 0.5
            } else {
                ox as f64 * w as f64 / ow as f64
            };
            let fx = fx.clamp(0.0, wl as f64);
            let x0 = fx.floor() as usize;
            x0s[ox] = x0;
            x1s[ox] = (x0 + 1).min(wl);
            wxs[ox] = (fx - x0 as f64) as f32;
        }
        let mut y0s = vec![0usize; oh];
        let mut y1s = vec![0usize; oh];
        let mut wys = vec![0f32; oh];
        let hl = h.saturating_sub(1);
        for oy in 0..oh {
            let fy = if half_pixel {
                (oy as f64 + 0.5) * h as f64 / oh as f64 - 0.5
            } else {
                oy as f64 * h as f64 / oh as f64
            };
            let fy = fy.clamp(0.0, hl as f64);
            let y0 = fy.floor() as usize;
            y0s[oy] = y0;
            y1s[oy] = (y0 + 1).min(hl);
            wys[oy] = (fy - y0 as f64) as f32;
        }
        let plane_in = h * w;
        let mut tmp = vec![0f32; groups * h * ow * 16];
        for g in 0..groups {
            let src_g = raw.as_ptr().add(g * plane_in * 16);
            for y in 0..h {
                for ox in 0..ow {
                    let b0 = vld1q_s8(src_g.add((y * w + x0s[ox]) * 16) as *const i8);
                    let b1 = vld1q_s8(src_g.add((y * w + x1s[ox]) * 16) as *const i8);
                    macro_rules! to_f32x4 {
                        ($sv:expr) => {{
                            let l16 = vmovl_s8(vget_low_s8($sv));
                            let h16 = vmovl_s8(vget_high_s8($sv));
                            [
                                vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16))),
                                vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16))),
                                vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16))),
                                vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16))),
                            ]
                        }};
                    }
                    let a = to_f32x4!(b0);
                    let b = to_f32x4!(b1);
                    let wx = vdupq_n_f32(wxs[ox]);
                    let tp = tmp.as_mut_ptr().add(((g * h + y) * ow + ox) * 16);
                    for q4 in 0..4 {
                        let v = vfmaq_f32(a[q4], vsubq_f32(b[q4], a[q4]), wx);
                        vst1q_f32(tp.add(q4 * 4), v);
                    }
                }
            }
        }
        for g in 0..groups {
            let dst_g = dst.as_mut_ptr().add(g * oh * ow * 16);
            for oy in 0..oh {
                let wy = vdupq_n_f32(wys[oy]);
                for ox in 0..ow {
                    let tp0 = tmp.as_ptr().add(((g * h + y0s[oy]) * ow + ox) * 16);
                    let tp1 = tmp.as_ptr().add(((g * h + y1s[oy]) * ow + ox) * 16);
                    let mut f = [vdupq_n_f32(0.0); 4];
                    for q4 in 0..4 {
                        let a = vld1q_f32(tp0.add(q4 * 4));
                        let b = vld1q_f32(tp1.add(q4 * 4));
                        let v = vfmaq_f32(a, vsubq_f32(b, a), wy);
                        f[q4] = vfmaq_f32(voff, v, vratio);
                    }
                    let p0 = vqmovn_s32(vcvtnq_s32_f32(f[0]));
                    let p1 = vqmovn_s32(vcvtnq_s32_f32(f[1]));
                    let p2 = vqmovn_s32(vcvtnq_s32_f32(f[2]));
                    let p3 = vqmovn_s32(vcvtnq_s32_f32(f[3]));
                    let lo = vqmovn_s16(vcombine_s16(p0, p1));
                    let hi = vqmovn_s16(vcombine_s16(p2, p3));
                    vst1q_s8(
                        dst_g.add((oy * ow + ox) * 16) as *mut i8,
                        vcombine_s8(lo, hi),
                    );
                }
            }
        }
    }
}

fn output_to_f32(
    raw: &[u8],
    c: usize,
    h: usize,
    w: usize,
    q: Q,
    sigmoid: bool,
    data: &mut [f32],
) {
    let plane = h * w;
    if !sigmoid {
        fb_dequant_nchw(raw, c, plane, q, &mut data[..c * plane]);
        return;
    }
    let mut lut = [0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let qv = i as u8 as i8 as f32;
        let mut v = (qv - q.zp as f32) * q.scale;
        if sigmoid {
            v = 1.0 / (1.0 + (-v).exp());
        }
        *slot = v;
    }
    let groups = c.div_ceil(16);
    let mut tile = [0u8; 512];
    for g in 0..groups {
        let nch = (c - g * 16).min(16);
        let gbase = g * plane * 16;
        let mut p0 = 0usize;
        while p0 + 32 <= plane {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr().add(gbase + p0 * 16),
                    tile.as_mut_ptr(),
                    512,
                );
            }
            let tile_ptr = tile.as_ptr();
            let lut_ptr = lut.as_ptr();
            for lane in 0..nch {
                let dst = unsafe { data.as_mut_ptr().add((g * 16 + lane) * plane + p0) };
                let src = unsafe { tile_ptr.add(lane) };
                let mut k = 0usize;
                while k < 32 {
                    unsafe {
                        *dst.add(k) = *lut_ptr.add(*src.add(k * 16) as usize);
                        *dst.add(k + 1) = *lut_ptr.add(*src.add((k + 1) * 16) as usize);
                        *dst.add(k + 2) = *lut_ptr.add(*src.add((k + 2) * 16) as usize);
                        *dst.add(k + 3) = *lut_ptr.add(*src.add((k + 3) * 16) as usize);
                    }
                    k += 4;
                }
            }
            p0 += 32;
        }
        while p0 + 16 <= plane {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    raw.as_ptr().add(gbase + p0 * 16),
                    tile.as_mut_ptr(),
                    256,
                );
            }
            let tile_ptr = tile.as_ptr();
            let lut_ptr = lut.as_ptr();
            for lane in 0..nch {
                let dst = unsafe { data.as_mut_ptr().add((g * 16 + lane) * plane + p0) };
                let src = unsafe { tile_ptr.add(lane) };
                let mut k = 0usize;
                while k < 16 {
                    unsafe {
                        *dst.add(k) = *lut_ptr.add(*src.add(k * 16) as usize);
                        *dst.add(k + 1) = *lut_ptr.add(*src.add((k + 1) * 16) as usize);
                        *dst.add(k + 2) = *lut_ptr.add(*src.add((k + 2) * 16) as usize);
                        *dst.add(k + 3) = *lut_ptr.add(*src.add((k + 3) * 16) as usize);
                    }
                    k += 4;
                }
            }
            p0 += 16;
        }
        if p0 < plane {
            let rem = plane - p0;
            for lane in 0..nch {
                let ch = g * 16 + lane;
                let dst = &mut data[ch * plane + p0..ch * plane + plane];
                for k in 0..rem {
                    dst[k] = lut[raw[gbase + (p0 + k) * 16 + lane] as usize];
                }
            }
        }
    }
}

pub struct Int8Plan {
    batch: bool,
    models: Vec<ConvI8Model>,
    chain_jobs: Vec<ChainedI8Job>,
    add_bufs: Vec<AddBuf>,
    gemms: Vec<GemmModel>,
    gemm_i8: Vec<ConvI8Model>,
    steps: Vec<Step>,
    input_dims: Vec<usize>,
    output_dims: Vec<Vec<usize>>,
    single_f32: bool,
    output_slots: Vec<Vec<f32>>,
    input_q: Q,
    gap_scratch: Vec<f32>,
    fb_convs: Vec<FbConvCache>,
}

fn fb_resolve_input(
    name: &str,
    vals: &HashMap<String, PlanVal>,
    prog: &Program,
) -> Option<FbInput> {
    if let Some(PlanVal::Native(v)) = vals.get(name) {
        let dims = prog
            .shapes
            .get(name)
            .cloned()
            .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
        return Some(FbInput::Native { val: *v, dims });
    }
    if let Some(t) = prog.constants.get(name) {
        return Some(FbInput::Const {
            data: Arc::new(t.data.clone()),
            dims: t.dims.clone(),
        });
    }
    if let Some(t) = prog.initializers.get(name) {
        let data = t.as_f32().ok()?;
        return Some(FbInput::Const {
            data: Arc::new(data),
            dims: t.dims.clone(),
        });
    }
    None
}

fn fb_out_c_h_w(dims: &[usize]) -> Option<(usize, usize, usize)> {
    match dims {
        [1, c, h, w] => Some((*c, *h, *w)),
        [c, h, w] => Some((*c, *h, *w)),
        _ => None,
    }
}

fn fb_add_step(
    dev: &Device,
    add_bufs: &mut Vec<AddBuf>,
    steps: &mut Vec<Step>,
    out: &str,
    dims: &[usize],
    qout: Q,
    op: FbOp,
    inputs: Vec<FbInput>,
    data_flags: u32,
) -> Option<NativeVal> {
    let (c, h, w) = fb_out_c_h_w(dims)?;
    if c == 0 || h == 0 || w == 0 {
        return None;
    }
    let out_ws = h * w;
    let c1_alloc = (c.div_ceil(64) * 64 / 16).max(1);
    let mut buffer = dev.alloc(c1_alloc * out_ws * 16 + 65536, data_flags).ok()?;
    for x in buffer.as_mut_slice().iter_mut() {
        *x = 0;
    }
    buffer.sync_to_device().ok()?;
    let out_idx = add_bufs.len();
    add_bufs.push(AddBuf {
        buffer,
        c,
        out_ws,
        c1_alloc,
        q: qout,
        np_dirty: false,
    });
    steps.push(Step::Fallback {
        op: Arc::new(op),
        inputs,
        out: out_idx,
        c,
        h,
        w,
        q: qout,
        name: Arc::from(out),
        orig_cpu: None,
    });
    Some(NativeVal {
        base: Base::Add(out_idx),
        c,
        h,
        w,
        out_ws,
        c1_alloc,
        q: qout,
    })
}

fn fb_make_lut(qin: Q, qout: Q, f: impl Fn(f32) -> f32) -> Arc<[u8; 256]> {
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let xi = i as u8 as i8 as f32;
        let x = (xi - qin.zp as f32) * qin.scale;
        let y = f(x);
        let q = (y / qout.scale + qout.zp as f32).round().clamp(-128.0, 127.0) as i8 as u8;
        *slot = q;
    }
    Arc::new(lut)
}

impl Int8Plan {
    pub fn model_count(&self) -> usize {
        self.models.len()
    }

    /// Build an int8 plan for `prog`, calibrating activation ranges using the
    /// provided input sample. Returns `None` if the graph does not fit the
    /// supported template.
    pub fn build(prog: &Program, dev: &Device, calib: &[f32]) -> Option<Int8Plan> {
        if dev.is_rk356x() {
            // The int8 plan targets RK3588 CNA/DPU encodings only.
            return None;
        }
        if prog.inputs.len() != 1 || calib.len() != prog.input_dims.iter().product::<usize>() {
            return None;
        }
        let ranges = match prog.observe_ranges(dev, calib) {
            Ok(r) => r,
            Err(e) => {
                if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                    eprintln!("int8 observe_ranges failed: {e}");
                }
                return None;
            }
        };
        if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
            eprintln!("int8 ranges: {} entries", ranges.len());
        }
        let (imn, imx) = minmax(calib)?;
        let input_q = quant_range(imn, imx)?;

        // Kernel batch-submit capability (patched rknpu driver >= 0.9.9).
        let batch_cap = match std::env::var("RSRCNN_I8_BATCH").ok().as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => dev.driver_version().map(|v| v >= 909).unwrap_or(false),
        };
        // Which Conv outputs are followed immediately by a single-consumer
        // Clip(0, max)? Those fuse into the conv's int8 output range.
        let mut clip_after: HashMap<usize, usize> = HashMap::new();
        for i in 0..prog.layers.len().saturating_sub(1) {
            let l = &prog.layers[i];
            let n = &prog.layers[i + 1];
            if !matches!(l.op, LayerOp::Conv { .. }) {
                continue;
            }
            if let LayerOp::Clip { min, max } = &n.op
                && *min == 0.0 && *max > 0.0 {
                    let uses = prog
                        .layers
                        .iter()
                        .filter(|ll| ll.inputs.iter().any(|x| x == &l.output))
                        .count();
                    if uses == 1 && n.inputs.len() == 1 && n.inputs[0] == l.output {
                        clip_after.insert(i, i + 1);
                    }
                }
        }

        // ReLU immediately after an int8 CPU Add can be fused into the Add's
        // output quantization (range [0, max], saturation clamps at 0).
        let mut add_clip_after: HashMap<usize, usize> = HashMap::new();
        for i in 0..prog.layers.len().saturating_sub(1) {
            let l = &prog.layers[i];
            let n = &prog.layers[i + 1];
            if !matches!(l.op, LayerOp::Eltwise { op } if matches!(op, crate::ops::eltwise::EltwiseOp::Add)) {
                continue;
            }
            if let LayerOp::Clip { min, max } = &n.op
                && *min == 0.0 && *max > 0.0 && n.inputs.len() == 1 && n.inputs[0] == l.output {
                    let uses = prog
                        .layers
                        .iter()
                        .filter(|ll| ll.inputs.iter().any(|x| x == &l.output))
                        .count();
                    if uses == 1 {
                        add_clip_after.insert(i, i + 1);
                    }
                }
        }

        // BN followed directly by ReLU/Clip fuses into the BatchNorm step's
        // output quantization (the observed post-clip range clamps the tail).
        let mut bn_clip_after: HashMap<usize, usize> = HashMap::new();
        for i in 0..prog.layers.len().saturating_sub(1) {
            let l = &prog.layers[i];
            let n = &prog.layers[i + 1];
            if !matches!(
                l.op,
                LayerOp::Cpu {
                    kind: crate::program::CpuOp::BatchNorm { .. }
                }
            ) {
                continue;
            }
            if let LayerOp::Clip { min, max } = &n.op
                && *min == 0.0 && *max > 0.0 && n.inputs.len() == 1 && n.inputs[0] == l.output {
                    let uses = prog
                        .layers
                        .iter()
                        .filter(|ll| ll.inputs.iter().any(|x| x == &l.output))
                        .count();
                    if uses == 1 {
                        bn_clip_after.insert(i, i + 1);
                    }
                }
        }

        // For NCHW channel Concat whose inputs are produced by convs (possibly
        // with fused ReLU clips), force all branch convs to share the concat
        // output quantization so the concat itself is a pure byte copy.
        let mut forced_conv_q: HashMap<usize, Q> = HashMap::new();
        let mut concat_layer_q: HashMap<usize, Q> = HashMap::new();
        {
            let mut out_to_conv: HashMap<String, usize> = HashMap::new();
            for (li, l) in prog.layers.iter().enumerate() {
                if matches!(l.op, LayerOp::Conv { .. }) {
                    out_to_conv.insert(l.output.clone(), li);
                    if let Some(&ci) = clip_after.get(&li) {
                        out_to_conv.insert(prog.layers[ci].output.clone(), li);
                    }
                }
            }
            for (li, l) in prog.layers.iter().enumerate() {
                if let LayerOp::Concat { axis } = &l.op {
                    if *axis != 1 || l.inputs.is_empty() {
                        continue;
                    }
                    let mut convs = Vec::new();
                    let mut ok = true;
                    for inp in &l.inputs {
                        if let Some(&ci) = out_to_conv.get(inp) {
                            convs.push(ci);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok || convs.is_empty() {
                        continue;
                    }
                    let &(mn, mx) = match ranges.get(&l.output) {
                        Some(r) => r,
                        None => continue,
                    };
                    let lo = mn.min(0.0);
                    let q = match quant_range(lo, mx) {
                        Some(q) => q,
                        None => continue,
                    };
                    if convs.iter().any(|c| {
                        forced_conv_q.get(c).map(|x| (x.scale.to_bits(), x.zp))
                            .iter()
                            .any(|&(sb, zp)| sb != q.scale.to_bits() || zp != q.zp)
                    }) {
                        continue;
                    }
                    for &c in &convs {
                        forced_conv_q.insert(c, q);
                    }
                    concat_layer_q.insert(li, q);
                }
            }
        }

        // Pre-plan safe cross-layer chains: a later dense pointwise conv whose
        // input is directly the previous conv's output only depends on the
        // same spatial rows. Force all layers in such a chain to one common
        // single-block row-tile partition so each core's tasks line up.
        let mut forced_nt: HashMap<usize, usize> = HashMap::new();
        let mut chains: Vec<Vec<usize>> = Vec::new();
        let mut forced_single_chains: Vec<Vec<usize>> = Vec::new();
        let mut forced_single_layers: HashSet<usize> = HashSet::new();
        let mut forced_channel_chains: Vec<Vec<usize>> = Vec::new();
        let mut custom_bands_by_layer: HashMap<usize, Vec<(usize, usize)>> =
            HashMap::new();
        let mut preserve_order_layers: HashSet<usize> = HashSet::new();
        let mut merged_chain_pairs: Vec<Vec<usize>> = Vec::new();
        let mut fuse_pairs: HashMap<usize, usize> = HashMap::new();
        let mut fused_a_layers: HashSet<usize> = HashSet::new();
        {
            let mut owner: HashMap<String, usize> = HashMap::new();
            let mut native_shapes: HashMap<String, (usize, usize, usize)> = HashMap::new();
            let mut fused_add_conv: HashMap<usize, usize> = HashMap::new();
            let mut conv_prev: HashMap<usize, Option<usize>> = HashMap::new();
            let mut conv_order: Vec<usize> = Vec::new();
            let mut open: Vec<usize> = Vec::new();
            for (li, layer) in prog.layers.iter().enumerate() {
                if clip_after.values().any(|&ci| ci == li) {
                    continue;
                }
                match &layer.op {
                    LayerOp::Conv { shape, .. } => {
                        let out_shape = (shape.out_c, shape.out_h(), shape.out_w());
                        if !clip_after.contains_key(&li)
                            && !shape.is_depthwise()
                            && shape.kh == 1
                            && shape.kw == 1
                            && let Some(nl) = prog.layers.get(li + 1)
                                && let LayerOp::Eltwise { op } = &nl.op
                                    && matches!(op, crate::ops::eltwise::EltwiseOp::Add)
                                        && nl.inputs.len() == 2
                                        && nl.inputs.iter().any(|x| x == &layer.output)
                                    {
                                        let only_this_use = prog.layers.iter().all(|ll| {
                                            ll.inputs
                                                .iter()
                                                .filter(|x| *x == &layer.output)
                                                .count()
                                                == 0
                                                || std::ptr::eq(ll, nl)
                                        });
                                        let other = nl
                                            .inputs
                                            .iter()
                                            .find(|x| *x != &layer.output)
                                            .cloned();
                                        if only_this_use
                                            && let Some(one) = other
                                                && native_shapes.get(&one)
                                                    == Some(&out_shape)
                                                {
                                                    fused_add_conv.insert(li + 1, li);
                                                }
                                    }
                        let prev = owner.get(&layer.inputs[0]).copied();
                        conv_prev.insert(li, prev);
                        conv_order.push(li);
                        let prev_in_open = prev.map(|p| open.last() == Some(&p)).unwrap_or(false);
                        let linkable = prev_in_open
                            && prev
                            .and_then(|p| match &prog.layers[p].op {
                                LayerOp::Conv { shape: ps, .. } => Some(ps),
                                _ => None,
                            })
                            .map(|ps| {
                                !shape.is_depthwise()
                                    && shape.kh == 1
                                    && shape.kw == 1
                                    && shape.groups == 1
                                    && shape.stride_h == 1
                                    && shape.stride_w == 1
                                    && shape.pad_top == 0
                                    && shape.pad_left == 0
                                    && shape.pad_bottom == 0
                                    && shape.pad_right == 0
                                    && ps.out_h() == shape.out_h()
                                    && ps.out_w() == shape.out_w()
                                    && shape.in_h == ps.out_h()
                                    && shape.in_w == ps.out_w()
                            })
                            .unwrap_or(false);
                        if linkable {
                            if open.is_empty() {
                                open.push(prev.unwrap());
                            }
                            open.push(li);
                        } else {
                            if open.len() >= 2 {
                                chains.push(std::mem::take(&mut open));
                            } else {
                                open.clear();
                            }
                            open.push(li);
                        }
                        owner.insert(layer.output.clone(), li);
                        native_shapes.insert(layer.output.clone(), out_shape);
                        if let Some(&ci) = clip_after.get(&li) {
                            owner.insert(prog.layers[ci].output.clone(), li);
                            native_shapes
                                .insert(prog.layers[ci].output.clone(), out_shape);
                        }
                    }
                    LayerOp::Eltwise { op }
                        if matches!(op, crate::ops::eltwise::EltwiseOp::Add)
                            && fused_add_conv.contains_key(&li) =>
                    {
                        // Fused residual Add: output aliases its conv's buffer,
                        // so a following pointwise conv can stay in the chain.
                        let conv_li = fused_add_conv[&li];
                        owner.insert(layer.output.clone(), conv_li);
                        if let Some(sh) =
                            native_shapes.get(&prog.layers[conv_li].output).copied()
                        {
                            native_shapes.insert(layer.output.clone(), sh);
                        }
                    }
                    _ => {
                        if matches!(layer.op, LayerOp::Eltwise { .. })
                            && let Some(sh) = layer
                                .inputs
                                .iter()
                                .find_map(|n| native_shapes.get(n).copied())
                            {
                                native_shapes.insert(layer.output.clone(), sh);
                            }
                        if open.len() >= 2 {
                            chains.push(std::mem::take(&mut open));
                        } else {
                            open.clear();
                        }
                    }
                }
            }
            if open.len() >= 2 {
                chains.push(open);
            }
            // Small-spatial direct chains (the 7x7 tail): chaining them on
            // one core is safe and removes a dozen job launches; 3-way channel
            // splitting at 7x7 costs more in launch overhead than compute.
            let mut single_chains: Vec<Vec<usize>> = Vec::new();
            let mut single_core_layers: HashSet<usize> = HashSet::new();
            let mut small_runs: Vec<Vec<usize>> = Vec::new();
            {
                let mut run: Vec<usize> = Vec::new();
                for &li in &conv_order {
                    let out_h = match &prog.layers[li].op {
                        LayerOp::Conv { shape, .. } => shape.out_h(),
                        _ => 0,
                    };
                    let small = out_h <= 7;
                    let linked = run
                        .last()
                        .map(|&p| conv_prev.get(&li).copied().flatten() == Some(p))
                        .unwrap_or(false);
                    if small && (run.is_empty() || linked) {
                        run.push(li);
                    } else {
                        if run.len() >= 2 {
                            small_runs.push(std::mem::take(&mut run));
                        } else {
                            run.clear();
                        }
                        if small {
                            run.push(li);
                        }
                    }
                }
                if run.len() >= 2 {
                    small_runs.push(run);
                }
            }
            let tail_mc = match std::env::var("RSRCNN_I8_TAIL_MC").ok().as_deref() {
                Some("1") => true,
                Some("0") => false,
                _ => batch_cap,
            };
            if tail_mc {
                for run in &small_runs {
                    for w in run.windows(2) {
                        let (a, b) = (w[0], w[1]);
                        let shapes = match (&prog.layers[a].op, &prog.layers[b].op) {
                            (LayerOp::Conv { shape: sa, .. }, LayerOp::Conv { shape: sb, .. }) => {
                                Some((sa, sb))
                            }
                            _ => None,
                        };
                        if let Some((sa, sb)) = shapes
                            && conv_prev.get(&b).copied().flatten() == Some(a)
                                && !sa.is_depthwise()
                                && sa.kh == 1
                                && sa.kw == 1
                                && sa.out_c == sb.in_c
                                && sb.is_depthwise()
                            {
                                forced_channel_chains.push(vec![a, b]);
                            }
                    }
                }
            } else {
                // Optionally pull the heaviest final dense layers out of the
                // single-core 7x7 chain so they can use 3-core channel-split
                // jobs; the remaining prefix stays one single-core chain.
                let split_last: usize = std::env::var("RSRCNN_I8_TAIL_SPLIT")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(2);
                for run in &small_runs {
                    let keep_len = if split_last == 0 || split_last >= run.len() {
                        if split_last == 0 { run.len() } else { 0 }
                    } else {
                        run.len() - split_last
                    };
                    let keep = &run[..keep_len];
                    if keep.len() >= 2 {
                        single_chains.push(keep.to_vec());
                    }
                    for &li in keep {
                        single_core_layers.insert(li);
                    }
                }
            }
            forced_single_chains.extend(single_chains.iter().cloned());
            forced_single_layers.extend(single_core_layers.iter().copied());
            // Find one common row-tile count (multiple of 3) feasible for
            // every layer of each chain.
            let mut viable: Vec<Vec<usize>> = Vec::new();
            for group in chains {
                if group.iter().any(|li| single_core_layers.contains(li)) {
                    continue;
                }
                let out_h = match &prog.layers[group[0]].op {
                    LayerOp::Conv { shape, .. } => shape.out_h(),
                    _ => continue,
                };
                let max_nt = (out_h / 4).min(60);
                let mut chosen = None;
                if max_nt >= 3 {
                    'nt: for nt in (3..=max_nt).step_by(3) {
                        for &li in &group {
                            match &prog.layers[li].op {
                                LayerOp::Conv { shape, .. } => {
                                    if !ConvI8Model::forced_nt_feasible(shape, nt) {
                                        continue 'nt;
                                    }
                                }
                                _ => continue 'nt,
                            }
                        }
                        chosen = Some(nt);
                        break;
                    }
                }
                if let Some(nt) = chosen {
                    for &li in &group {
                        forced_nt.insert(li, nt);
                    }
                    viable.push(group);
                }
            }
            if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                for g in &viable {
                    eprintln!(
                        "chain nt={:?} layers={:?}",
                        g.iter().map(|li| forced_nt.get(li)).collect::<Vec<_>>(),
                        g
                    );
                }
                for g in &forced_single_chains {
                    eprintln!("chain single-core layers={:?}", g);
                }
                for g in &forced_channel_chains {
                    eprintln!("chain channel layers={:?}", g);
                }
            }
            // Pair adjacent row-split chains when the previous chain directly
            // feeds the next chain's leading depthwise conv (stride 1 or 2)
            // and their spatial sizes are compatible. Extend the previous
            // chain's per-core output bands to cover the following depthwise
            // layer's input rows (including halo rows); both chains then run
            // on the same core with no cross-core dependency.
            let merge_chains = match std::env::var("RSRCNN_I8_MERGE_CHAINS")
                .ok()
                .as_deref()
            {
                Some("1") => true,
                Some("0") => false,
                _ => !batch_cap,
            };
            if merge_chains {
                let conv_shape = |li: usize| -> Option<&Conv2dShape> {
                    match &prog.layers[li].op {
                        LayerOp::Conv { shape, .. } => Some(shape),
                        _ => None,
                    }
                };
                let mut used = vec![false; viable.len()];
                let mut idx = 0usize;
                while idx + 1 < viable.len() {
                    if used[idx] || used[idx + 1] {
                        idx += 1;
                        continue;
                    }
                    let a = &viable[idx];
                    let b = &viable[idx + 1];
                    let mut chosen_n: Option<usize> = None;
                    let mut chosen_custom: Vec<(usize, usize)> = Vec::new();
                    let mut ok = a.len() >= 2;
                    let (mut h_in, mut w_in, mut h_out, mut w_out) = (0, 0, 0, 0);
                    if ok {
                        let Some(sa) = conv_shape(*a.last().unwrap()) else {
                            ok = false;
                            idx += 1;
                            continue;
                        };
                        let Some(sb) = conv_shape(b[0]) else {
                            ok = false;
                            idx += 1;
                            continue;
                        };
                        h_in = sb.in_h;
                        w_in = sb.in_w;
                        h_out = sb.out_h();
                        w_out = sb.out_w();
                        if !sb.is_depthwise()
                            || sb.kh != 3
                            || sb.kw != 3
                            || (sb.stride_h != 1 && sb.stride_h != 2)
                            || sb.stride_h != sb.stride_w
                            || sb.out_h() != sb.in_h / sb.stride_h
                            || sb.out_w() != sb.in_w / sb.stride_w
                            || sa.out_h() != h_in
                            || sa.out_w() != w_in
                        {
                            ok = false;
                        }
                        if ok {
                            for &li in a {
                                let Some(sh) = conv_shape(li) else {
                                    ok = false;
                                    break;
                                };
                                if sh.out_h() != h_in || sh.out_w() != w_in {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            for &li in b {
                                let Some(sh) = conv_shape(li) else {
                                    ok = false;
                                    break;
                                };
                                if sh.out_h() != h_out || sh.out_w() != w_out {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            let max_nt = (h_out / 4).min(60);
                            for n in (3..=max_nt).step_by(3) {
                                if !b.iter().all(|&li| {
                                    conv_shape(li)
                                        .map(|sh| ConvI8Model::forced_nt_feasible(sh, n))
                                        .unwrap_or(false)
                                }) {
                                    continue;
                                }
                                let base = h_out / n;
                                let rem = h_out % n;
                                if base == 0 {
                                    continue;
                                }
                                let mut custom = Vec::with_capacity(n);
                                let mut oy0 = 0usize;
                                let mut good = true;
                                for ti in 0..n {
                                    let m = base + usize::from(ti < rem);
                                    let iy_min = oy0 as isize * sb.stride_h as isize
                                        - sb.pad_top as isize;
                                    let iy_max = ((oy0 + m - 1) * sb.stride_h + sb.kh - 1)
                                        as isize
                                        - sb.pad_top as isize;
                                    let rs = iy_min.max(0) as usize;
                                    let re = ((iy_max + 1).min(h_in as isize))
                                        .max(rs as isize)
                                        as usize;
                                    let h_sub = re - rs;
                                    let pt = (-iy_min).max(0) as usize;
                                    let need = (m - 1) * sb.stride_h + sb.kh;
                                    if h_sub < pt || h_sub < 4 || h_sub + pt > need {
                                        good = false;
                                        break;
                                    }
                                    custom.push((rs, h_sub));
                                    oy0 += m;
                                }
                                if !good || custom.len() != n {
                                    continue;
                                }
                                // B's contiguous core assignment gives each core
                                // n/3 adjacent output bands. Try feeding each
                                // core's B input bands from a single coarser A
                                // output band first (3 A bands total), which
                                // removes halo rows and tasks from A; fall back
                                // to one A band per B band if A needs finer tiles.
                                let g = n / 3;
                                let mut coarse = Vec::with_capacity(3);
                                if n % 3 == 0 && g > 0 {
                                    for c in 0..3 {
                                        let sl = &custom[c * g..(c + 1) * g];
                                        let s0 = sl.iter().map(|x| x.0).min().unwrap_or(0);
                                        let e0 = sl.iter().map(|x| x.0 + x.1).max().unwrap_or(0);
                                        if e0 <= s0 {
                                            coarse.clear();
                                            break;
                                        }
                                        coarse.push((s0, e0 - s0));
                                    }
                                }
                                let a_ok = |bands: &[(usize, usize)]| -> bool {
                                    a.iter().all(|&li| {
                                        conv_shape(li)
                                            .map(|sh| {
                                                ConvI8Model::forced_bands_feasible(sh, bands)
                                            })
                                            .unwrap_or(false)
                                    })
                                };
                                let a_bands = if coarse.len() == 3 && a_ok(&coarse) {
                                    coarse
                                } else if a_ok(&custom) {
                                    custom
                                } else {
                                    continue;
                                };
                                chosen_n = Some(n);
                                chosen_custom = a_bands;
                                break;
                            }
                        }
                    }
                    if let (Some(n), true) = (chosen_n, ok) {
                        for &li in a {
                            custom_bands_by_layer.insert(li, chosen_custom.clone());
                        }
                        for &li in b {
                            forced_nt.insert(li, n);
                            preserve_order_layers.insert(li);
                        }
                        let merged: Vec<usize> =
                            a.iter().chain(b.iter()).copied().collect();
                        if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                            eprintln!(
                                "chain merged-pair b_nt={} a_nt={} custom={:?} layers={:?} + {:?}",
                                n, chosen_custom.len(), chosen_custom, a, b
                            );
                        }
                        merged_chain_pairs.push(merged);
                        used[idx] = true;
                        used[idx + 1] = true;
                        idx += 2;
                    } else {
                        idx += 1;
                    }
                }
            }
            // Fuse consecutive linear 1x1 pointwise layers with no clip/Add
            // between them (projection of a non-residual block followed by the
            // next block's expand conv). Only accept when the eliminated
            // intermediate feature write+read outweighs the extra fused
            // weight bytes streamed per task; `RSRCNN_I8_FUSE_PW=0` disables,
            // `all` forces all candidates, numeric overrides the threshold.
            let fuse_env = std::env::var("RSRCNN_I8_FUSE_PW").ok();
            if fuse_env.as_deref() != Some("0") {
                let force = fuse_env.as_deref() == Some("all");
                let factor = fuse_env
                    .as_deref()
                    .and_then(|v| v.parse::<f64>().ok())
                    .unwrap_or(1.0);
                let dense1x1 = |sh: &Conv2dShape| -> bool {
                    !sh.is_depthwise()
                        && sh.kh == 1
                        && sh.kw == 1
                        && sh.groups == 1
                        && sh.stride_h == 1
                        && sh.stride_w == 1
                        && sh.pad_top == 0
                        && sh.pad_left == 0
                        && sh.pad_bottom == 0
                        && sh.pad_right == 0
                };
                let n_layers = prog.layers.len();
                let mut li = 0usize;
                while li + 1 < n_layers {
                    let mut accepted = false;
                    if let (
                        LayerOp::Conv { shape: sa, .. },
                        LayerOp::Conv { shape: sb, .. },
                    ) = (&prog.layers[li].op, &prog.layers[li + 1].op)
                    {
                        let out_a = &prog.layers[li].output;
                        let only_consumer = prog
                            .layers
                            .iter()
                            .filter(|ll| ll.inputs.iter().any(|x| x == out_a))
                            .count()
                            == 1;
                        if dense1x1(sa)
                            && dense1x1(sb)
                            && !clip_after.contains_key(&li)
                            && only_consumer
                            && prog.layers[li + 1].inputs.len() == 1
                            && &prog.layers[li + 1].inputs[0] == out_a
                            && sa.out_h() == sb.in_h
                            && sa.out_w() == sb.in_w
                            && sa.out_h() == sb.out_h()
                            && sa.out_w() == sb.out_w()
                            && sb.in_c == sa.out_c
                        {
                            let fused_shape = Conv2dShape { in_c: sa.in_c, ..*sb };
                            let layout_ok = if let Some(bands) =
                                custom_bands_by_layer.get(&(li + 1))
                            {
                                ConvI8Model::forced_bands_feasible(&fused_shape, bands)
                            } else if let Some(&nt) = forced_nt.get(&(li + 1)) {
                                ConvI8Model::forced_nt_feasible(&fused_shape, nt)
                            } else {
                                true
                            };
                            if layout_ok {
                                let fused_elems = sb.out_c * sa.in_c;
                                let sep_elems = sa.weight_len() + sb.weight_len();
                                let extra = fused_elems.saturating_sub(sep_elems);
                                let nt = if forced_single_layers.contains(&(li + 1)) {
                                    1
                                } else {
                                    custom_bands_by_layer
                                        .get(&(li + 1))
                                        .map(|b| b.len())
                                        .or_else(|| forced_nt.get(&(li + 1)).copied())
                                        .unwrap_or(3)
                                };
                                let saved =
                                    2 * sa.out_c * sa.out_h() * sa.out_w();
                                let approve = force
                                    || (saved as f64)
                                        > (extra.saturating_mul(nt)) as f64 * factor;
                                if approve {
                                    if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                                        eprintln!(
                                            "fuse pw layers {}+{} ({}->{}->{}) extra_w={} saved_feat={} nt={}",
                                            li, li + 1, sa.in_c, sa.out_c, sb.out_c,
                                            extra, saved, nt
                                        );
                                    }
                                    fuse_pairs.insert(li + 1, li);
                                    fused_a_layers.insert(li);
                                    accepted = true;
                                }
                            }
                        }
                    }
                    li += if accepted { 2 } else { 1 };
                }
            }
            // If the graph starts with a standalone dense conv (the ARGB
            // stem) feeding the first merged chain, extend the stem's output
            // row bands to cover the first chain model's input bands and fold
            // it into that chain job as well.
            if let Some(first_group) = merged_chain_pairs.first_mut() {
                let first_visible = first_group
                    .iter()
                    .copied()
                    .find(|li| !fused_a_layers.contains(li));
                if let Some(first_layer) = first_visible {
                    let stem_ok = matches!(prog.layers.first().map(|l| &l.op), Some(LayerOp::Conv { .. }))
                        && conv_prev.get(&first_layer).copied().flatten() == Some(0);
                    if stem_ok
                        && let (Some(stem_sh), Some(first_sh)) = (
                            match prog.layers.first().map(|l| &l.op) {
                                Some(LayerOp::Conv { shape, .. }) => Some(*shape),
                                _ => None,
                            },
                            match prog.layers.get(first_layer).map(|l| &l.op) {
                                Some(LayerOp::Conv { shape, .. }) => Some(*shape),
                                _ => None,
                            },
                        ) {
                            let bands = custom_bands_by_layer
                                .get(&first_layer)
                                .cloned()
                                .unwrap_or_default();
                            if bands.len() == 3
                                && stem_sh.out_h() == first_sh.in_h
                                && stem_sh.out_w() == first_sh.in_w
                            {
                                let mut stem_bands = Vec::with_capacity(3);
                                let mut good = true;
                                for &(oy0, m) in &bands {
                                    let iy_min = oy0 as isize * first_sh.stride_h as isize
                                        - first_sh.pad_top as isize;
                                    let iy_max = ((oy0 + m - 1) * first_sh.stride_h
                                        + first_sh.kh - 1)
                                        as isize
                                        - first_sh.pad_top as isize;
                                    let rs = iy_min.max(0) as usize;
                                    let re = ((iy_max + 1).min(first_sh.in_h as isize))
                                        .max(rs as isize)
                                        as usize;
                                    let h_sub = re - rs;
                                    let pt = (-iy_min).max(0) as usize;
                                    let need = (m - 1) * first_sh.stride_h + first_sh.kh;
                                    if h_sub < pt
                                        || h_sub < 4
                                        || h_sub + pt > need
                                        || oy0 + m > first_sh.out_h()
                                    {
                                        good = false;
                                        break;
                                    }
                                    stem_bands.push((rs, h_sub));
                                }
                                if good {
                                    let mut stem_ok2 = true;
                                    for &(oy0, m) in &stem_bands {
                                        if oy0 + m > stem_sh.out_h() {
                                            stem_ok2 = false;
                                        }
                                    }
                                    if stem_ok2 {
                                        custom_bands_by_layer.insert(0, stem_bands);
                                        preserve_order_layers.insert(0);
                                        first_group.insert(0, 0);
                                        if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                                            eprintln!(
                                                "chain prepended stem layer0 to {:?}",
                                                first_group
                                            );
                                        }
                                    }
                                }
                            }
                        }
                }
            }
            chains = viable;
        }

        let mut add_bufs: Vec<AddBuf> = Vec::new();
        let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;

        // Plan shared-output concats: when every input of a channel Concat is
        // a Conv (optionally with fused ReLU) whose output channels are
        // 64-aligned, point those convs at disjoint channel-group slices of a
        // single combined feature buffer.  Then the concat needs no CPU copy
        // or sync at all and the next conv reads the combined buffer directly.
        let mut shared_concat_add: HashMap<usize, usize> = HashMap::new();
        let mut conv_ext_out: HashMap<usize, (u64, usize)> = HashMap::new();
        {
            let mut out_to_conv: HashMap<String, usize> = HashMap::new();
            for (li, l) in prog.layers.iter().enumerate() {
                if matches!(l.op, LayerOp::Conv { .. }) {
                    out_to_conv.insert(l.output.clone(), li);
                    if let Some(&ci) = clip_after.get(&li) {
                        out_to_conv.insert(prog.layers[ci].output.clone(), li);
                    }
                }
            }
            let mut use_counts: HashMap<&str, usize> = HashMap::new();
            for l in &prog.layers {
                for inp in &l.inputs {
                    *use_counts.entry(inp.as_str()).or_insert(0) += 1;
                }
            }
            for (li, l) in prog.layers.iter().enumerate() {
                let LayerOp::Concat { axis } = &l.op else { continue };
                if *axis != 1 || l.inputs.len() < 2 {
                    continue;
                }
                let Some(&q) = concat_layer_q.get(&li) else { continue };
                let mut convs: Vec<(usize, usize)> = Vec::new();
                let mut total_c = 0usize;
                let (mut hh, mut ww) = (0usize, 0usize);
                let mut ok = true;
                for inp in &l.inputs {
                    let Some(&ci) = out_to_conv.get(inp) else {
                        ok = false;
                        break;
                    };
                    if use_counts.get(inp.as_str()).copied().unwrap_or(0) != 1 {
                        ok = false;
                        break;
                    }
                    let conv_out = prog.layers[ci].output.as_str();
                    if use_counts.get(conv_out).copied().unwrap_or(0) != 1 {
                        ok = false;
                        break;
                    }
                    if fused_a_layers.contains(&ci) || fuse_pairs.contains_key(&ci) {
                        ok = false;
                        break;
                    }
                    let LayerOp::Conv { shape, .. } = &prog.layers[ci].op else {
                        ok = false;
                        break;
                    };
                    if shape.out_c % 64 != 0 {
                        ok = false;
                        break;
                    }
                    if hh == 0 {
                        hh = shape.out_h();
                        ww = shape.out_w();
                    } else if hh != shape.out_h() || ww != shape.out_w() {
                        ok = false;
                        break;
                    }
                    if conv_ext_out.contains_key(&ci)
                        || convs.iter().any(|&(c, _)| c == ci)
                    {
                        ok = false;
                        break;
                    }
                    convs.push((ci, shape.out_c));
                    total_c += shape.out_c;
                }
                if !ok || total_c == 0 {
                    continue;
                }
                let out_ws = hh * ww;
                let c1_alloc = (total_c.div_ceil(64) * 64 / 16).max(1);
                let Ok(mut buffer) = dev.alloc(
                    c1_alloc * out_ws * 16 + 65536,
                    data_flags,
                ) else {
                    continue;
                };
                for x in buffer.as_mut_slice().iter_mut() {
                    *x = 0;
                }
                if buffer.sync_to_device().is_err() {
                    continue;
                }
                let idx = add_bufs.len();
                let base_dma = buffer.dma_addr();
                let base_ptr = buffer.as_slice().as_ptr() as usize;
                add_bufs.push(AddBuf {
                    buffer,
                    c: total_c,
                    out_ws,
                    c1_alloc,
                    q,
                    np_dirty: true,
                });
                shared_concat_add.insert(li, idx);
                let mut ch_off = 0usize;
                for (ci, ic) in convs {
                    let byte_off = (ch_off / 16) * out_ws * 16;
                    conv_ext_out
                        .insert(ci, (base_dma + byte_off as u64, base_ptr + byte_off));
                    ch_off += ic;
                }
            }
        }

        let mut models: Vec<ConvI8Model> = Vec::new();
        let mut fb_convs: Vec<FbConvCache> = Vec::new();
        let mut gemms: Vec<GemmModel> = Vec::new();
        let mut gemm_i8: Vec<ConvI8Model> = Vec::new();
        let mut steps: Vec<Step> = Vec::new();
        let mut vals: HashMap<String, PlanVal> = HashMap::new();
        let mut fused_clips: HashSet<usize> = HashSet::new();
        let mut fused_adds: HashSet<usize> = HashSet::new();
        let mut planned_outputs: HashSet<usize> = HashSet::new();
        let mut deferred_output_steps: Vec<Step> = Vec::new();
        let output_index: HashMap<String, usize> = prog
            .outputs
            .iter()
            .enumerate()
            .map(|(i, (n, _))| (n.clone(), i))
            .collect();
        let mut layer_to_model: HashMap<usize, usize> = HashMap::new();

        let input_name = prog.input_name.clone();
        for (li, layer) in prog.layers.iter().enumerate() {
            if fused_clips.contains(&li) || fused_adds.contains(&li) {
                continue;
            }
            let out = layer.output.clone();
            if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                eprintln!("int8 build layer {li} out={out} inputs={:?}", layer.inputs);
            }
            match &layer.op {
                LayerOp::Conv { shape, weight, bias } => {
                    if fused_a_layers.contains(&li) {
                        continue;
                    }
                    let fuse_a_li = fuse_pairs.get(&li).copied();
                    let in_name_orig = &layer.inputs[0];
                    let in_name = match fuse_a_li {
                        Some(a_li) => &prog.layers[a_li].inputs[0],
                        None => in_name_orig,
                    };
                    // Build the effective (possibly fused) conv.
                    let shape_owned;
                    let weight_owned;
                    let bias_owned: Option<Vec<f32>>;
                    let (shape, weight, bias): (&Conv2dShape, &[u16], Option<&[f32]>) =
                        if let Some(a_li) = fuse_a_li {
                            let (
                                LayerOp::Conv {
                                    shape: sa,
                                    weight: wa,
                                    bias: ba,
                                },
                                LayerOp::Conv {
                                    shape: sb,
                                    weight: wb,
                                    bias: bb,
                                },
                            ) = (&prog.layers[a_li].op, &layer.op)
                            else {
                                return None;
                            };
                            let (fw, fb) = fuse_pw_weights(
                                sa,
                                wa,
                                ba.as_deref(),
                                sb,
                                wb,
                                bb.as_deref(),
                            );
                            shape_owned = Conv2dShape { in_c: sa.in_c, ..*sb };
                            weight_owned = fw;
                            bias_owned = Some(fb);
                            (&shape_owned, &weight_owned, bias_owned.as_deref())
                        } else {
                            (shape, &weight[..], bias.as_deref())
                        };
                    let in_native: Option<NativeVal> = if in_name == &input_name {
                        None
                    } else {
                        match vals.get(in_name)? {
                            PlanVal::Native(v) => Some(*v),
                            _ => return None,
                        }
                    };
                    let (base_opt, fill, in_val_q, in_c, in_h, in_w) =
                        if in_name == &input_name {
                            (None, true, input_q, shape.in_c, shape.in_h, shape.in_w)
                        } else {
                            match vals.get(in_name)? {
                                PlanVal::Native(v) => (
                                    Some(v.base),
                                    false,
                                    v.q,
                                    v.c,
                                    v.h,
                                    v.w,
                                ),
                                _ => return None,
                            }
                        };
                    if (in_c, in_h, in_w) != (shape.in_c, shape.in_h, shape.in_w) {
                        return None;
                    }
                    // Try to fuse a following residual Add into this dense 1x1
                    // conv's DPU EW stage. Requires the conv output to be used
                    // only by that Add, no fused clip, and the other Add input
                    // already available as a native int8 tensor of the same
                    // shape. The conv then writes the Add output directly.
                    let mut ew_fuse: Option<(usize, Option<usize>, NativeVal, I8EwAdd)> = None;
                    if !shape.is_depthwise() && !forced_conv_q.contains_key(&li) {
                        let mut cand: Option<(usize, Option<usize>, String)> = None;
                        if !clip_after.contains_key(&li)
                            && let Some(nl) = prog.layers.get(li + 1)
                                && matches!(
                                    nl.op,
                                    LayerOp::Eltwise { op }
                                        if matches!(op, crate::ops::eltwise::EltwiseOp::Add)
                                ) && nl.inputs.len() == 2
                                    && nl.inputs.iter().any(|x| x == &out)
                                {
                                    cand = Some((li + 1, None, out.clone()));
                                }
                        if cand.is_none()
                            && let Some(&ci) = clip_after.get(&li) {
                                let clip = &prog.layers[ci];
                                if let LayerOp::Clip { min, max } = &clip.op
                                    && *min == 0.0
                                        && *max > 0.0
                                        && clip.inputs.len() == 1
                                        && clip.inputs[0] == out
                                    {
                                        let conv_uses = prog
                                            .layers
                                            .iter()
                                            .filter(|ll| {
                                                ll.inputs.iter().any(|x| x == &out)
                                            })
                                            .count();
                                        let clip_uses = prog
                                            .layers
                                            .iter()
                                            .filter(|ll| {
                                                ll.inputs
                                                    .iter()
                                                    .any(|x| x == &clip.output)
                                            })
                                            .count();
                                        if conv_uses == 1 && clip_uses == 1
                                            && let Some(al) = prog.layers.get(ci + 1)
                                                && matches!(
                                                    al.op,
                                                    LayerOp::Eltwise { op }
                                                        if matches!(
                                                            op,
                                                            crate::ops::eltwise::EltwiseOp::Add
                                                        )
                                                ) && al.inputs.len() == 2
                                                    && al
                                                        .inputs
                                                        .iter()
                                                        .any(|x| x == &clip.output)
                                                {
                                                    cand = Some((
                                                        ci + 1,
                                                        Some(ci),
                                                        clip.output.clone(),
                                                    ));
                                                }
                                    }
                            }
                        if let Some((add_li, conv_clip_li, main_out)) = cand {
                            let add_layer = &prog.layers[add_li];
                            let only_this_use = prog.layers.iter().all(|ll| {
                                ll.inputs
                                    .iter()
                                    .filter(|x| *x == &main_out)
                                    .count()
                                    == 0
                                    || std::ptr::eq(ll, add_layer)
                            });
                            let other_name = add_layer
                                .inputs
                                .iter()
                                .find(|x| *x != &main_out)
                                .cloned();
                            if only_this_use
                                && let Some(one) = other_name
                                    && let Some(PlanVal::Native(ov)) = vals.get(&one)
                                        && ov.c == shape.out_c
                                            && ov.h == shape.out_h()
                                            && ov.w == shape.out_w()
                                            && ov.out_ws == shape.out_h() * shape.out_w()
                                        {
                                            let add_clip_li =
                                                if let Some(cl) = prog.layers.get(add_li + 1) {
                                                    if let LayerOp::Clip { min, max } = &cl.op {
                                                        let uses = prog
                                                            .layers
                                                            .iter()
                                                            .filter(|ll| {
                                                                ll.inputs.iter().any(|x| {
                                                                    x == &add_layer.output
                                                                })
                                                            })
                                                            .count();
                                                        if *min == 0.0
                                                            && *max > 0.0
                                                            && cl.inputs.len() == 1
                                                            && cl.inputs[0] == add_layer.output
                                                            && uses == 1
                                                        {
                                                            Some(add_li + 1)
                                                        } else {
                                                            None
                                                        }
                                                    } else {
                                                        None
                                                    }
                                                } else {
                                                    None
                                                };
                                            let dma = match ov.base {
                                                Base::Conv(i) => models[i].out_dma(),
                                                Base::Add(i) => {
                                                    add_bufs[i].buffer.dma_addr()
                                                }
                                            };
                                            let ew = I8EwAdd {
                                                dma,
                                                plane_stride_atoms: ov.out_ws,
                                                skip_zp: ov.q.zp,
                                                skip_scale: ov.q.scale,
                                                relu_before: conv_clip_li.is_some(),
                                            };
                                            ew_fuse = Some((add_li, add_clip_li, *ov, ew));
                                        }
                        }
                    }
                    let q_out = if let Some(&q) = forced_conv_q.get(&li) {
                        if let Some(&ci) = clip_after.get(&li) {
                            fused_clips.insert(ci);
                        }
                        q
                    } else if let Some((add_li, add_clip_li, _ov, ew)) = ew_fuse {
                        if ew.relu_before
                            && let Some(&ci) = clip_after.get(&li) {
                                fused_clips.insert(ci);
                            }
                        if let Some(ci) = add_clip_li {
                            fused_clips.insert(ci);
                            if let LayerOp::Clip { max, .. } = &prog.layers[ci].op {
                                if let Some(&(_, mx)) = ranges.get(&prog.layers[ci].output) {
                                    let hi = mx.min(*max);
                                    if hi > 0.0 {
                                        quant_range(0.0, hi).unwrap_or(Q {
                                            scale: 6.0 / 255.0,
                                            zp: -128,
                                        })
                                    } else {
                                        Q { scale: 6.0 / 255.0, zp: -128 }
                                    }
                                } else {
                                    Q { scale: 6.0 / 255.0, zp: -128 }
                                }
                            } else {
                                return None;
                            }
                        } else {
                            let add_layer = &prog.layers[add_li];
                            let (mn, mx) = *ranges.get(&add_layer.output)?;
                            quant_range(mn, mx)?
                        }
                    } else if let Some(&ci) = clip_after.get(&li) {
                        if let LayerOp::Clip { max, .. } = prog.layers[ci].op {
                            fused_clips.insert(ci);
                            // Use the observed post-clip range (scaled to the
                            // actual calibration max, not the theoretical 6):
                            // saturation still clamps the low rail at 0.
                            if let Some(&(mn, mx)) = ranges.get(&prog.layers[ci].output) {
                                let mx = mx.min(max);
                                if mx > mn {
                                    quant_range(mn, mx).unwrap_or_else(|| relu6_q(max))
                                } else {
                                    relu6_q(max)
                                }
                            } else {
                                relu6_q(max)
                            }
                        } else {
                            return None;
                        }
                    } else {
                        let (mn, mx) = *ranges.get(&layer.output)?;
                        quant_range(mn, mx)?
                    };
                    let k_per_oc = shape.weight_len() / shape.out_c;
                    let (wq, w_scales) =
                        quantize_weight_perc(weight, shape.out_c, k_per_oc);
                    let bias_q: Vec<i32> = match bias {
                        Some(b) => (0..shape.out_c)
                            .map(|oc| {
                                let x = b.get(oc).copied().unwrap_or(0.0);
                                let v = (x as f64
                                    / (in_val_q.scale as f64 * w_scales[oc] as f64))
                                    .round();
                                v.clamp(i32::MIN as f64, i32::MAX as f64) as i32
                            })
                            .collect(),
                        None => vec![0i32; shape.out_c],
                    };
                    let q = I8Quant {
                        in_zp: in_val_q.zp,
                        w_zp: 0,
                        out_zp: q_out.zp,
                        in_scale: in_val_q.scale,
                        w_scale: w_scales[0],
                        out_scale: q_out.scale,
                    };
                    let direct = if let Some(base) = base_opt {
                        let (dma, ws, planes) = match base {
                            Base::Conv(i) => {
                                let m = &models[i];
                                (m.out_dma(), m.out_ws(), m.out_c1_alloc())
                            }
                            Base::Add(i) => {
                                let b = &add_bufs[i];
                                (b.buffer.dma_addr(), b.out_ws, b.c1_alloc)
                            }
                        };
                        Some(DirectInputI8 {
                            dma,
                            plane_stride_atoms: ws,
                            planes_avail: planes,
                        })
                    } else {
                        None
                    };
                    if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                        eprintln!(
                            "q {} in=(s={:.5},zp={}) w_s={:.5} out=(s={:.5},zp={}) range={:?} out_shape={}x{}x{} kost={}",
                            out, in_val_q.scale, in_val_q.zp, w_scales[0], q_out.scale, q_out.zp,
                            ranges.get(&out), shape.out_c, shape.out_h(), shape.out_w(),
                            shape.in_c * shape.kh * shape.kw
                        );
                    }
                    let ew_add_opt = ew_fuse.as_ref().map(|x| x.3);
                    let single_sc = forced_single_layers.contains(&li);
                    let nt_opt = if single_sc {
                        None
                    } else {
                        forced_nt.get(&li).copied()
                    };
                    let argb_ok = fill
                        && !shape.is_depthwise()
                        && shape.in_c <= 4
                        && shape.in_w % 16 == 0;
                    let row_bands = custom_bands_by_layer.get(&li).cloned();
                    let preserve_order =
                        row_bands.is_some() || preserve_order_layers.contains(&li);
                    let ext_out = conv_ext_out.get(&li).copied();
                    // Native ConvI8 has a single-output-channel corner case:
                    // dense 2x3x3->1 convs (PP-LiteSeg's attention gates)
                    // produce uncorrelated output (cos ~0.6). Route them
                    // through the existing fp16 fallback instead.
                    let single_out_channel =
                        !shape.is_depthwise() && shape.out_c == 1 && in_native.is_some();
                    let model_res = if single_out_channel {
                        Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            "out_c==1 dense conv uses fp16 fallback",
                        ))
                    } else {
                        ConvI8Model::new_with_plan_ext(
                            dev, shape, &wq, &bias_q, q, Some(&w_scales),
                            direct, nt_opt, single_sc, ew_add_opt, argb_ok, None, single_sc,
                            row_bands.clone(), preserve_order, ext_out,
                        )
                        .or_else(|e| {
                            if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                                eprintln!("model {out} fallback from argb/opt: {e}");
                            }
                            ConvI8Model::new_with_plan_ext(
                                dev, shape, &wq, &bias_q, q, Some(&w_scales),
                                direct, nt_opt, single_sc, ew_add_opt, false, None, false,
                                None, false, ext_out,
                            )
                        })
                    };
                    let model = match model_res {
                        Ok(m) => m,
                        Err(e) => {
                            if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                                eprintln!("model {out} build failed: {e}");
                            }
                            let is_1x1 = shape.kh == 1
                                && shape.kw == 1
                                && shape.groups == 1
                                && shape.stride_h == 1
                                && shape.stride_w == 1
                                && shape.pad_top == 0
                                && shape.pad_left == 0
                                && shape.pad_bottom == 0
                                && shape.pad_right == 0;
                            if is_1x1 && in_native.is_some() {
                                let v = in_native.unwrap();
                                let qout = if let Some(&ci) = clip_after.get(&li) {
                                    if let LayerOp::Clip { max, .. } = prog.layers[ci].op {
                                        fused_clips.insert(ci);
                                        if let Some(&(mn, mx)) =
                                            ranges.get(&prog.layers[ci].output)
                                        {
                                            let hi = mx.min(max);
                                            if hi > mn {
                                                fb_quant_range(mn, hi).unwrap_or_else(|| {
                                                    Q {
                                                        scale: 6.0 / 255.0,
                                                        zp: -128,
                                                    }
                                                })
                                            } else {
                                                Q {
                                                    scale: 6.0 / 255.0,
                                                    zp: -128,
                                                }
                                            }
                                        } else {
                                            Q {
                                                scale: 6.0 / 255.0,
                                                zp: -128,
                                            }
                                        }
                                    } else {
                                        let (mn, mx) = *ranges.get(&out)?;
                                        quant_range(mn, mx)?
                                    }
                                } else {
                                    let (mn, mx) = *ranges.get(&out)?;
                                    quant_range(mn, mx)?
                                };
                                let dims = prog.shapes.get(&out)?.clone();
                                let idims = prog
                                    .shapes
                                    .get(&layer.inputs[0])
                                    .cloned()
                                    .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                                let wf: Vec<f32> =
                                    weight.iter().map(|&u| half::to_f32(u)).collect();
                                let bf: Vec<f32> =
                                    bias.map(|b| b.to_vec()).unwrap_or_default();
                                let nv = fb_add_step(
                                    dev,
                                    &mut add_bufs,
                                    &mut steps,
                                    &out,
                                    &dims,
                                    qout,
                                    FbOp::Conv1x1 {
                                        weight: Arc::new(wf),
                                        bias: Arc::new(bf),
                                    },
                                    vec![FbInput::Native { val: v, dims: idims }],
                                    data_flags,
                                )?;
                                vals.insert(out.clone(), PlanVal::Native(nv));
                                if let Some(&ci) = clip_after.get(&li) {
                                    vals.insert(
                                        prog.layers[ci].output.clone(),
                                        PlanVal::Native(nv),
                                    );
                                }
                                continue;
                            }
                            if in_native.is_some() {
                                let v = in_native.unwrap();
                                let qout = if let Some(&ci) = clip_after.get(&li) {
                                    if let LayerOp::Clip { max, .. } = prog.layers[ci].op {
                                        fused_clips.insert(ci);
                                        if let Some(&(mn, mx)) =
                                            ranges.get(&prog.layers[ci].output)
                                        {
                                            let hi = mx.min(max);
                                            if hi > mn {
                                                fb_quant_range(mn, hi).unwrap_or_else(|| {
                                                    Q { scale: 6.0 / 255.0, zp: -128 }
                                                })
                                            } else {
                                                Q { scale: 6.0 / 255.0, zp: -128 }
                                            }
                                        } else {
                                            Q { scale: 6.0 / 255.0, zp: -128 }
                                        }
                                    } else {
                                        let (mn, mx) = *ranges.get(&out)?;
                                        quant_range(mn, mx)?
                                    }
                                } else {
                                    let (mn, mx) = *ranges.get(&out)?;
                                    quant_range(mn, mx)?
                                };
                                let dims = prog.shapes.get(&out)?.clone();
                                let idims = prog
                                    .shapes
                                    .get(&layer.inputs[0])
                                    .cloned()
                                    .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                                let bf: Vec<f32> =
                                    bias.map(|b| b.to_vec()).unwrap_or_default();
                                let mut cached_idx: Option<usize> = None;
                                if shape.groups == 1 {
                                    let total_ic = shape.in_c;
                                    let taps = shape.kh * shape.kw;
                                    let mut chunk = total_ic;
                                    loop {
                                        let mut cms: Vec<ConvModel> = Vec::new();
                                        let mut ok = true;
                                        let mut ic0 = 0usize;
                                        while ic0 < total_ic {
                                            let c = chunk.min(total_ic - ic0);
                                            let sub = Conv2dShape {
                                                in_c: c,
                                                ..*shape
                                            };
                                            if !crate::ops::conv::conv_model_eligible(&sub) {
                                                ok = false;
                                                break;
                                            }
                                            let mut ws =
                                                vec![0u16; shape.out_c * c * taps];
                                            for oc in 0..shape.out_c {
                                                let src =
                                                    (oc * total_ic + ic0) * taps;
                                                let dst = oc * c * taps;
                                                ws[dst..dst + c * taps].copy_from_slice(
                                                    &weight[src..src + c * taps],
                                                );
                                            }
                                            match ConvModel::new_fused(
                                                dev, sub, &ws, None, None,
                                            ) {
                                                Ok(m) => cms.push(m),
                                                Err(_) => {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            ic0 += c;
                                        }
                                        if ok && !cms.is_empty() {
                                            cached_idx = Some(fb_convs.len());
                                            fb_convs.push(FbConvCache {
                                                models: cms,
                                                chunk,
                                                out_c: shape.out_c,
                                                in_h: shape.in_h,
                                                in_w: shape.in_w,
                                                bias: bf.clone(),
                                            });
                                            break;
                                        }
                                        if chunk <= 1 {
                                            break;
                                        }
                                        chunk = chunk.div_ceil(2);
                                    }
                                }
                                let op = if let Some(idx) = cached_idx {
                                    FbOp::ConvCached { idx }
                                } else {
                                    FbOp::ConvF16 {
                                        shape: *shape,
                                        weight: Arc::new(weight.to_vec()),
                                        bias: Arc::new(bf),
                                    }
                                };
                                let nv = fb_add_step(
                                    dev,
                                    &mut add_bufs,
                                    &mut steps,
                                    &out,
                                    &dims,
                                    qout,
                                    op,
                                    vec![FbInput::Native { val: v, dims: idims }],
                                    data_flags,
                                )?;
                                vals.insert(out.clone(), PlanVal::Native(nv));
                                if let Some(&ci) = clip_after.get(&li) {
                                    vals.insert(
                                        prog.layers[ci].output.clone(),
                                        PlanVal::Native(nv),
                                    );
                                }
                                continue;
                            }
                            return None;
                        }
                    };
                    if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                        let bands: Vec<_> = (0..model.n_tasks())
                            .map(|j| model.job_band(j))
                            .collect();
                        eprintln!(
                            "model {} layer={} {out} shape={}x{}x{}->{} k{} g{} s{} dw={} tasks={} segs={:?} bands={:?}",
                            models.len(), li, shape.in_c, shape.in_h, shape.in_w, shape.out_c,
                            shape.kh, shape.groups, shape.stride_h, shape.is_depthwise(),
                            model.n_tasks(), [model.seg(0), model.seg(1), model.seg(2)], bands
                        );
                    }
                    let idx = models.len();
                    let nv = NativeVal {
                        base: Base::Conv(idx),
                        c: shape.out_c,
                        h: model.out_h,
                        w: model.out_w,
                        out_ws: model.out_ws(),
                        c1_alloc: model.out_c1_alloc(),
                        q: q_out,
                    };
                    models.push(model);
                    layer_to_model.insert(li, idx);
                    let step_name = if let Some((add_li, add_clip_li, _, _)) = ew_fuse {
                        fused_adds.insert(add_li);
                        if let Some(ci) = add_clip_li {
                            fused_clips.insert(ci);
                            prog.layers[ci].output.clone()
                        } else {
                            prog.layers[add_li].output.clone()
                        }
                    } else if let Some(&ci) = clip_after.get(&li) {
                        prog.layers[ci].output.clone()
                    } else {
                        out.clone()
                    };
                    steps.push(Step::Conv { model: idx, fill, name: Arc::from(step_name) });
                    vals.insert(out.clone(), PlanVal::Native(nv));
                    if let Some((add_li, add_clip_li, _, _)) = ew_fuse {
                        vals.insert(
                            prog.layers[add_li].output.clone(),
                            PlanVal::Native(nv),
                        );
                        if let Some(ci) = add_clip_li {
                            vals.insert(
                                prog.layers[ci].output.clone(),
                                PlanVal::Native(nv),
                            );
                        }
                    }
                    if let Some(&ci) = clip_after.get(&li)
                        && ci == li + 1 {
                            vals.insert(
                                prog.layers[ci].output.clone(),
                                PlanVal::Native(nv),
                            );
                        }
                }
                LayerOp::MaxPool { shape } => {
                    let v = match vals.get(&layer.inputs[0])? {
                        PlanVal::Native(v) => *v,
                        _ => return None,
                    };
                    let sh = shape;
                    let out_h = sh.out_h;
                    let out_w = sh.out_w;
                    let out_ws = out_h * out_w;
                    let c1_alloc = (v.c.div_ceil(64) * 64 / 16).max(1);
                    let mut buffer = dev
                        .alloc(c1_alloc * out_ws * 16 + 65536, data_flags)
                        .ok()?;
                    for x in buffer.as_mut_slice().iter_mut() {
                        *x = 0;
                    }
                    buffer.sync_to_device().ok()?;
                    let out_idx = add_bufs.len();
                    add_bufs.push(AddBuf {
                        buffer,
                        c: v.c,
                        out_ws,
                        c1_alloc,
                        q: v.q,
                        np_dirty: false,
                    });
                    let pt = sh.padding.0;
                    let pl = sh.padding.3;
                    steps.push(Step::MaxPool {
                        src: v.base,
                        out: out_idx,
                        c: v.c,
                        h: v.h,
                        w: v.w,
                        out_h,
                        out_w,
                        kh: sh.kernel_h,
                        kw: sh.kernel_w,
                        sh: sh.stride_h,
                        sw: sh.stride_w,
                        pt,
                        pl,
                        q: v.q,
                        name: Arc::from(out.as_str()),
                    });
                    vals.insert(
                        out,
                        PlanVal::Native(NativeVal {
                            base: Base::Add(out_idx),
                            c: v.c,
                            h: out_h,
                            w: out_w,
                            out_ws,
                            c1_alloc,
                            q: v.q,
                        }),
                    );
                }
                LayerOp::Concat { axis } => {
                    let fast_concat = if *axis == 1 && layer.inputs.len() >= 2 {
                        let mut hw: Option<(usize, usize)> = None;
                        let mut ok = true;
                        for inp in &layer.inputs {
                            match vals.get(inp) {
                                Some(PlanVal::Native(v)) if v.c % 16 == 0 => {
                                    if let Some(x) = hw {
                                        if x != (v.h, v.w) {
                                            ok = false;
                                            break;
                                        }
                                    } else {
                                        hw = Some((v.h, v.w));
                                    }
                                }
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        ok && hw.is_some()
                    } else {
                        false
                    };
                    if !fast_concat {
                        let mut fbins = Vec::with_capacity(layer.inputs.len());
                        for inp in &layer.inputs {
                            fbins.push(fb_resolve_input(inp, &vals, prog)?);
                        }
                        let (mn, mx) = *ranges.get(&out)?;
                        let qout = fb_quant_range(mn, mx)?;
                        let dims = prog.shapes.get(&out)?.clone();
                        let nv = fb_add_step(
                            dev,
                            &mut add_bufs,
                            &mut steps,
                            &out,
                            &dims,
                            qout,
                            FbOp::Concat { axis: *axis },
                            fbins,
                            data_flags,
                        )?;
                        vals.insert(out, PlanVal::Native(nv));
                        continue;
                    }
                    if *axis != 1 || layer.inputs.len() < 2 {
                        return None;
                    }
                    if let Some(&pre_idx) = shared_concat_add.get(&li) {
                        let first = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        let ab = &add_bufs[pre_idx];
                        if ab.c != first.c.max(ab.c) || ab.q.scale.to_bits() != first.q.scale.to_bits() {
                            // metadata consistency is checked below via ab
                        }
                        vals.insert(
                            out,
                            PlanVal::Native(NativeVal {
                                base: Base::Add(pre_idx),
                                c: ab.c,
                                h: first.h,
                                w: first.w,
                                out_ws: ab.out_ws,
                                c1_alloc: ab.c1_alloc,
                                q: ab.q,
                            }),
                        );
                        continue;
                    }
                    let mut ins: Vec<(Base, usize, Q)> = Vec::with_capacity(layer.inputs.len());
                    let mut total_c = 0usize;
                    let mut hh = 0usize;
                    let mut ww = 0usize;
                    for inp in &layer.inputs {
                        let v = match vals.get(inp)? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        if v.c % 16 != 0 {
                            return None;
                        }
                        if hh == 0 {
                            hh = v.h;
                            ww = v.w;
                        } else if hh != v.h || ww != v.w {
                            return None;
                        }
                        ins.push((v.base, v.c, v.q));
                        total_c += v.c;
                    }
                    let q = if let Some(&q) = concat_layer_q.get(&li) {
                        q
                    } else {
                        let (mn, mx) = *ranges.get(&out)?;
                        quant_range(mn, mx)?
                    };
                    let out_ws = hh * ww;
                    let c1_alloc = (total_c.div_ceil(64) * 64 / 16).max(1);
                    let mut buffer = dev
                        .alloc(c1_alloc * out_ws * 16 + 65536, data_flags)
                        .ok()?;
                    for x in buffer.as_mut_slice().iter_mut() {
                        *x = 0;
                    }
                    buffer.sync_to_device().ok()?;
                    let out_idx = add_bufs.len();
                    add_bufs.push(AddBuf {
                        buffer,
                        c: total_c,
                        out_ws,
                        c1_alloc,
                        q,
                        np_dirty: false,
                    });
                    steps.push(Step::Concat {
                        inputs: ins,
                        out: out_idx,
                        c: total_c,
                        h: hh,
                        w: ww,
                        q,
                        name: Arc::from(out.as_str()),
                    });
                    vals.insert(
                        out,
                        PlanVal::Native(NativeVal {
                            base: Base::Add(out_idx),
                            c: total_c,
                            h: hh,
                            w: ww,
                            out_ws,
                            c1_alloc,
                            q,
                        }),
                    );
                }
                LayerOp::Clip { min, max } => {
                    let v = match vals.get(&layer.inputs[0])? {
                        PlanVal::Native(v) => *v,
                        _ => return None,
                    };
                    let (mn, mx) = *ranges.get(&out)?;
                    let qout = fb_quant_range(mn, mx)?;
                    let dims = prog.shapes.get(&out)?.clone();
                    let idims = prog
                        .shapes
                        .get(&layer.inputs[0])
                        .cloned()
                        .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                    let lut = fb_make_lut(v.q, qout, |x| x.clamp(*min, *max));
                    let nv = fb_add_step(
                        dev,
                        &mut add_bufs,
                        &mut steps,
                        &out,
                        &dims,
                        qout,
                        FbOp::Lut(lut),
                        vec![FbInput::Native { val: v, dims: idims }],
                        data_flags,
                    )?;
                    vals.insert(out, PlanVal::Native(nv));
                }
                LayerOp::Eltwise { op } => {
                    let fast_add = matches!(op, crate::ops::eltwise::EltwiseOp::Add)
                        && layer.inputs.len() == 2
                        && match (
                            vals.get(&layer.inputs[0]),
                            vals.get(&layer.inputs[1]),
                        ) {
                            (Some(PlanVal::Native(a)), Some(PlanVal::Native(b))) => {
                                (a.c, a.h, a.w) == (b.c, b.h, b.w)
                            }
                            _ => false,
                        };
                    if !fast_add {
                        if layer.inputs.len() != 2 {
                            return None;
                        }
                        let fbi0 = fb_resolve_input(&layer.inputs[0], &vals, prog)?;
                        let fbi1 = fb_resolve_input(&layer.inputs[1], &vals, prog)?;
                        let (mn, mx) = *ranges.get(&out)?;
                        let qout = fb_quant_range(mn, mx)?;
                        let dims = prog.shapes.get(&out)?.clone();
                        let bin = match op {
                            crate::ops::eltwise::EltwiseOp::Add => FbBin::Add,
                            crate::ops::eltwise::EltwiseOp::Sub => FbBin::Sub,
                            crate::ops::eltwise::EltwiseOp::Mul => FbBin::Mul,
                            crate::ops::eltwise::EltwiseOp::Max => FbBin::Max,
                        };
                        let nv = fb_add_step(
                            dev,
                            &mut add_bufs,
                            &mut steps,
                            &out,
                            &dims,
                            qout,
                            FbOp::Binary(bin),
                            vec![fbi0, fbi1],
                            data_flags,
                        )?;
                        vals.insert(out, PlanVal::Native(nv));
                        continue;
                    }
                    if !matches!(op, crate::ops::eltwise::EltwiseOp::Add) {
                        return None;
                    }
                    if layer.inputs.len() != 2 {
                        return None;
                    }
                    let a = match vals.get(&layer.inputs[0])? {
                        PlanVal::Native(v) => *v,
                        _ => return None,
                    };
                    let b = match vals.get(&layer.inputs[1])? {
                        PlanVal::Native(v) => *v,
                        _ => return None,
                    };
                    if (a.c, a.h, a.w) != (b.c, b.h, b.w) {
                        return None;
                    }
                    let qout = if let Some(&ci) = add_clip_after.get(&li) {
                        fused_clips.insert(ci);
                        let (_, mx) = *ranges.get(&prog.layers[ci].output)?;
                        let max_cap = match &prog.layers[ci].op {
                            LayerOp::Clip { max, .. } if max.is_finite() => *max,
                            _ => f32::INFINITY,
                        };
                        let hi = mx.min(max_cap);
                        if hi > 0.0 {
                            quant_range(0.0, hi)?
                        } else {
                            Q { scale: 6.0 / 255.0, zp: -128 }
                        }
                    } else {
                        let (mn, mx) = *ranges.get(&layer.output)?;
                        quant_range(mn, mx)?
                    };
                    let c = a.c;
                    let h = a.h;
                    let w = a.w;
                    let out_ws = h * w;
                    let c1_alloc = (c.div_ceil(64) * 64 / 16).max(1);
                    let mut buffer = dev
                        .alloc(c1_alloc * out_ws * 16 + 65536, data_flags)
                        .ok()?;
                    for x in buffer.as_mut_slice().iter_mut() {
                        *x = 0;
                    }
                    buffer.sync_to_device().ok()?;
                    let out_idx = add_bufs.len();
                    add_bufs.push(AddBuf {
                        buffer,
                        c,
                        out_ws,
                        c1_alloc,
                        q: qout,
                        np_dirty: false,
                    });
                    steps.push(Step::Add {
                        a: a.base,
                        b: b.base,
                        out: out_idx,
                        c,
                        plane: out_ws,
                        qa: a.q,
                        qb: b.q,
                        qout,
                        name: Arc::from(out.as_str()),
                    });
                    vals.insert(
                        out.clone(),
                        PlanVal::Native(NativeVal {
                            base: Base::Add(out_idx),
                            c,
                            h,
                            w,
                            out_ws,
                            c1_alloc,
                            q: qout,
                        }),
                    );
                    if let Some(&ci) = add_clip_after.get(&li) {
                        vals.insert(
                            prog.layers[ci].output.clone(),
                            PlanVal::Native(NativeVal {
                                base: Base::Add(out_idx),
                                c,
                                h,
                                w,
                                out_ws,
                                c1_alloc,
                                q: qout,
                            }),
                        );
                    }
                }
                LayerOp::GlobalAveragePool => {
                    let v = match vals.get(&layer.inputs[0])? {
                        PlanVal::Native(v) => *v,
                        _ => return None,
                    };
                    let needs_native = prog.layers.iter().any(|ll| {
                        matches!(ll.op, LayerOp::Conv { .. })
                            && ll.inputs.iter().any(|x| x == &out)
                    });
                    if needs_native {
                        let (mn, mx) = *ranges.get(&out)?;
                        let qout = fb_quant_range(mn, mx)?;
                        let dims = prog.shapes.get(&out)?.clone();
                        let idims = prog
                            .shapes
                            .get(&layer.inputs[0])
                            .cloned()
                            .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                        let nv = fb_add_step(
                            dev,
                            &mut add_bufs,
                            &mut steps,
                            &out,
                            &dims,
                            qout,
                            FbOp::GlobalAvgPool,
                            vec![FbInput::Native { val: v, dims: idims }],
                            data_flags,
                        )?;
                        vals.insert(out, PlanVal::Native(nv));
                    } else {
                        steps.push(Step::Gap {
                            src: v.base,
                            c: v.c,
                            h: v.h,
                            w: v.w,
                            q: v.q,
                            name: Arc::from(out.as_str()),
                        });
                        vals.insert(out, PlanVal::F32 { len: v.c });
                    }
                }
                LayerOp::Reshape { dims } => {
                    match vals.get(&layer.inputs[0])? {
                        PlanVal::F32 { .. } => {}
                        _ => return None,
                    }
                    let len: usize = dims.iter().product();
                    steps.push(Step::F32Pass);
                    vals.insert(out, PlanVal::F32 { len });
                }
                LayerOp::Gemm {
                    k,
                    n,
                    weight_t,
                    bias,
                    alpha,
                    beta,
                } => {
                    match vals.get(&layer.inputs[0])? {
                        PlanVal::F32 { len } => {
                            if *len != *k {
                                return None;
                            }
                        }
                        _ => return None,
                    }
                    // Quantized int8 Gemv head: reshape the vector as a 4x1
                    // feature cube, run a 1x1 conv, dequantize the first row.
                    let mut built_i8 = false;
                    if *alpha != 0.0 && *k > 0 && *n > 0 {
                        let in_name = &layer.inputs[0];
                        if let Some(&(mn, mx)) = ranges.get(in_name)
                            && let Some(qin) = quant_range(mn, mx)
                                && let Some(&(omn, omx)) = ranges.get(&out)
                                    && let Some(qout) = quant_range(omn, omx) {
                                        let mut w_nk = vec![0u16; n * k];
                                        for i in 0..*k {
                                            for o in 0..*n {
                                                w_nk[o * k + i] = weight_t[i * n + o];
                                            }
                                        }
                                        let (wq, w_scales) =
                                            quantize_weight_perc(&w_nk, *n, *k);
                                        let mut bias_q = vec![0i32; *n];
                                        if let Some(b) = bias {
                                            for o in 0..*n {
                                                let br = *beta * b[o] / *alpha;
                                                let v = br as f64
                                                    / (qin.scale as f64
                                                        * w_scales[o] as f64);
                                                bias_q[o] = v.round().clamp(
                                                    i32::MIN as f64,
                                                    i32::MAX as f64,
                                                ) as i32;
                                            }
                                        }
                                        let iq = I8Quant {
                                            in_zp: qin.zp,
                                            w_zp: 0,
                                            out_zp: qout.zp,
                                            in_scale: qin.scale,
                                            w_scale: w_scales[0],
                                            out_scale: qout.scale,
                                        };
                                        let shape = Conv2dShape::valid(*k, 4, 1, *n, 1, 1);
                                        let gemm_tasks = std::env::var("RSRCNN_I8_GEMM_TASKS")
                                            .ok()
                                            .and_then(|v| v.parse().ok());
                                        let gemm_stream = std::env::var("RSRCNN_I8_GEMM_STREAM")
                                            .as_deref() != Ok("0");
                                        let gemm_model = ConvI8Model::new_with_plan(
                                            dev, &shape, &wq, &bias_q, iq,
                                            Some(&w_scales), None, None, false,
                                            None, false, gemm_tasks, gemm_stream,
                                            None, false,
                                        )
                                        .or_else(|_| {
                                            if gemm_stream {
                                                ConvI8Model::new_with_plan(
                                                    dev, &shape, &wq, &bias_q, iq,
                                                    Some(&w_scales), None, None, false,
                                                    None, false, gemm_tasks, false,
                                                    None, false,
                                                )
                                            } else {
                                                Err(io::Error::new(
                                                    io::ErrorKind::InvalidInput,
                                                    "gemv layout rejected",
                                                ))
                                            }
                                        });
                                        if let Ok(m) = gemm_model {
                                            let idx = gemm_i8.len();
                                            gemm_i8.push(m);
                                            steps.push(Step::GemmI8 {
                                                model: idx,
                                                k: *k,
                                                n: *n,
                                                alpha: *alpha,
                                            });
                                            vals.insert(out.clone(), PlanVal::F32 { len: *n });
                                            built_i8 = true;
                                        }
                                    }
                    }
                    if !built_i8 {
                        let gm = GemmModel::new(dev, *n, *k, weight_t).ok()?;
                        let idx = gemms.len();
                        gemms.push(gm);
                        steps.push(Step::Gemm {
                            model: idx,
                            k: *k,
                            n: *n,
                            bias: bias.clone(),
                            alpha: *alpha,
                            beta: *beta,
                        });
                        vals.insert(out, PlanVal::F32 { len: *n });
                    }
                }
                LayerOp::Cpu { kind } => match kind {
                    crate::program::CpuOp::Identity => {
                        let v = vals.get(&layer.inputs[0])?.clone();
                        if matches!(v, PlanVal::F32 { .. }) {
                            steps.push(Step::F32Pass);
                        }
                        vals.insert(out, v);
                    }
                    crate::program::CpuOp::ResizeNearest { fy, fx } => {
                        let src = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        if *fy == 1 && *fx == 1 {
                            vals.insert(out, PlanVal::Native(src));
                        } else {
                            let out_h = src.h * fy;
                            let out_w = src.w * fx;
                            let out_ws = out_h * out_w;
                            let c1_alloc = src.c1_alloc;
                            let mut buffer = dev
                                .alloc(c1_alloc * out_ws * 16 + 65536, data_flags)
                                .ok()?;
                            for x in buffer.as_mut_slice().iter_mut() {
                                *x = 0;
                            }
                            buffer.sync_to_device().ok()?;
                            let out_idx = add_bufs.len();
                            add_bufs.push(AddBuf {
                                buffer,
                                c: src.c,
                                out_ws,
                                c1_alloc,
                                q: src.q,
                                np_dirty: false,
                            });
                            steps.push(Step::ResizeNearest {
                                src: src.base,
                                out: out_idx,
                                c: src.c,
                                in_h: src.h,
                                in_w: src.w,
                                fy: *fy,
                                fx: *fx,
                                q: src.q,
                                name: Arc::from(out.as_str()),
                            });
                            vals.insert(
                                out,
                                PlanVal::Native(NativeVal {
                                    base: Base::Add(out_idx),
                                    c: src.c,
                                    h: out_h,
                                    w: out_w,
                                    out_ws,
                                    c1_alloc,
                                    q: src.q,
                                }),
                            );
                        }
                    }
                    crate::program::CpuOp::Sigmoid => {
                        let src = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        if let Some(&oi) = output_index.get(&out) {
                            deferred_output_steps.push(Step::Output {
                                src: src.base,
                                out_idx: oi,
                                c: src.c,
                                h: src.h,
                                w: src.w,
                                q: src.q,
                                sigmoid: true,
                            });
                            planned_outputs.insert(oi);
                            vals.insert(
                                out,
                                PlanVal::F32 {
                                    len: src.c * src.h * src.w,
                                },
                            );
                        } else {
                            let (mn, mx) = *ranges.get(&out)?;
                            let qout = fb_quant_range(mn, mx)?;
                            let dims = prog.shapes.get(&out)?.clone();
                            let idims = prog
                                .shapes
                                .get(&layer.inputs[0])
                                .cloned()
                                .unwrap_or_else(|| vec![1, src.c, src.h, src.w]);
                            let lut = fb_make_lut(src.q, qout, |x| 1.0 / (1.0 + (-x).exp()));
                            let nv = fb_add_step(
                                dev,
                                &mut add_bufs,
                                &mut steps,
                                &out,
                                &dims,
                                qout,
                                FbOp::Lut(lut),
                                vec![FbInput::Native { val: src, dims: idims }],
                                data_flags,
                            )?;
                            vals.insert(out, PlanVal::Native(nv));
                        }
                    }
                    crate::program::CpuOp::BatchNorm { g, b, m, v, eps } => {
                        let src = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        let qout = if let Some(&ci) = bn_clip_after.get(&li) {
                            fused_clips.insert(ci);
                            let (mn, mx) = *ranges.get(&prog.layers[ci].output)?;
                            let max_cap = match &prog.layers[ci].op {
                                LayerOp::Clip { max, .. } if max.is_finite() => *max,
                                _ => f32::INFINITY,
                            };
                            let mx = mx.min(max_cap);
                            if mx > mn {
                                quant_range(mn, mx)?
                            } else {
                                Q { scale: 6.0 / 255.0, zp: -128 }
                            }
                        } else {
                            let (mn, mx) = *ranges.get(&out)?;
                            quant_range(mn, mx)?
                        };
                        let c = src.c;
                        let h = src.h;
                        let w = src.w;
                        let out_ws = h * w;
                        let c1_alloc = (c.div_ceil(64) * 64 / 16).max(1);
                        let step_name = if let Some(&ci) = bn_clip_after.get(&li) {
                            prog.layers[ci].output.clone()
                        } else {
                            out.clone()
                        };
                        // BN + ReLU is a per-channel affine + clamp. Run it as a
                        // 1x1 depthwise int8 conv on the NPU using per-channel
                        // weight scales: much cheaper than a CPU pass + cache
                        // sync (ResNet50 has 17 such steps). Fall back to the
                        // CPU/NEON implementation when scales/bias don't fit
                        // the hardware per-channel multiplier or when disabled.
                        if std::env::var("RSRCNN_I8_BN_NPU").as_deref() != Ok("0") {
                            let mut fvals = vec![0f32; c];
                            let mut offs = vec![0f32; c];
                            let mut min_abs = f32::INFINITY;
                            let mut max_abs = 0f32;
                            let mut ok = c > 0 && h >= 4 && w > 0;
                            for ch in 0..c {
                                let gv = g.get(ch).copied().unwrap_or(1.0);
                                let vv = v.get(ch).copied().unwrap_or(1.0);
                                let f = gv / (vv + eps).sqrt();
                                let off = b.get(ch).copied().unwrap_or(0.0)
                                    - m.get(ch).copied().unwrap_or(0.0) * f;
                                fvals[ch] = f;
                                offs[ch] = off;
                                if !f.is_finite() || f.abs() < 1e-12 {
                                    ok = false;
                                    break;
                                }
                                min_abs = min_abs.min(f.abs());
                                max_abs = max_abs.max(f.abs());
                            }
                            if ok && max_abs <= min_abs * 30_000.0 {
                                let mut wq = vec![0i8; c];
                                let mut ws = vec![0f32; c];
                                let mut bq = vec![0i32; c];
                                for ch in 0..c {
                                    let f = fvals[ch];
                                    ws[ch] = f.abs() / 127.0;
                                    wq[ch] = if f >= 0.0 { 127 } else { -127 };
                                    let bv = offs[ch] as f64
                                        / (src.q.scale as f64 * ws[ch] as f64);
                                    if !bv.is_finite()
                                        || bv.abs() > (i32::MAX as f64) / 4.0
                                    {
                                        ok = false;
                                        break;
                                    }
                                    bq[ch] = bv.round() as i32;
                                }
                                if ok {
                                    let (dma, ws_atoms, planes) = match src.base {
                                        Base::Conv(i) => {
                                            let m = &models[i];
                                            (m.out_dma(), m.out_ws(), m.out_c1_alloc())
                                        }
                                        Base::Add(i) => {
                                            let b = &add_bufs[i];
                                            (b.buffer.dma_addr(), b.out_ws, b.c1_alloc)
                                        }
                                    };
                                    let direct = DirectInputI8 {
                                        dma,
                                        plane_stride_atoms: ws_atoms,
                                        planes_avail: planes,
                                    };
                                    let shape = Conv2dShape {
                                        in_c: c,
                                        in_h: h,
                                        in_w: w,
                                        out_c: c,
                                        kh: 1,
                                        kw: 1,
                                        groups: c,
                                        stride_h: 1,
                                        stride_w: 1,
                                        pad_top: 0,
                                        pad_left: 0,
                                        pad_bottom: 0,
                                        pad_right: 0,
                                    };
                                    let iq = I8Quant {
                                        in_zp: src.q.zp,
                                        w_zp: 0,
                                        out_zp: qout.zp,
                                        in_scale: src.q.scale,
                                        w_scale: ws[0],
                                        out_scale: qout.scale,
                                    };
                                    if let Ok(model) = ConvI8Model::new_with_scales(
                                        dev,
                                        &shape,
                                        &wq,
                                        &bq,
                                        iq,
                                        Some(&ws),
                                        Some(direct),
                                    ) {
                                        let idx = models.len();
                                        models.push(model);
                                        steps.push(Step::Conv {
                                            model: idx,
                                            fill: false,
                                            name: Arc::from(step_name.as_str()),
                                        });
                                        let nv = NativeVal {
                                            base: Base::Conv(idx),
                                            c,
                                            h,
                                            w,
                                            out_ws,
                                            c1_alloc,
                                            q: qout,
                                        };
                                        vals.insert(out.clone(), PlanVal::Native(nv));
                                        if let Some(&ci) = bn_clip_after.get(&li) {
                                            vals.insert(
                                                prog.layers[ci].output.clone(),
                                                PlanVal::Native(nv),
                                            );
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                        let mut buffer = dev
                            .alloc(c1_alloc * out_ws * 16 + 65536, data_flags)
                            .ok()?;
                        for x in buffer.as_mut_slice().iter_mut() {
                            *x = 0;
                        }
                        buffer.sync_to_device().ok()?;
                        let out_idx = add_bufs.len();
                        add_bufs.push(AddBuf {
                            buffer,
                            c,
                            out_ws,
                            c1_alloc,
                            q: qout,
                            np_dirty: false,
                        });
                        let groups = c.div_ceil(16);
                        let mut mul = vec![0f32; groups * 16];
                        let mut add = vec![0f32; groups * 16];
                        let mut max_mul = 0f32;
                        let mut max_add = 0f32;
                        for ch in 0..c {
                            let gv = g.get(ch).copied().unwrap_or(1.0);
                            let vv = v.get(ch).copied().unwrap_or(1.0);
                            let f = gv / (vv + eps).sqrt();
                            let offset = b.get(ch).copied().unwrap_or(0.0)
                                - m.get(ch).copied().unwrap_or(0.0) * f;
                            let s_in = src.q.scale;
                            mul[ch] = s_in * f / qout.scale;
                            add[ch] = qout.zp as f32
                                + (offset - s_in * src.q.zp as f32 * f) / qout.scale;
                            max_mul = max_mul.max(mul[ch].abs());
                            max_add = max_add.max(add[ch].abs());
                        }
                        let mut use_int = false;
                        let mut mul_i = vec![0i16; groups * 16];
                        let mut add_i = vec![0i32; groups * 16];
                        let mut shift = 12u32;
                        if max_mul.is_finite() && max_add.is_finite() {
                            while shift > 0
                                && (max_mul * (1u32 << shift) as f32 > 30000.0
                                    || max_add * (1u32 << shift) as f32 > 5e8)
                            {
                                shift -= 1;
                            }
                            let scale = (1u32 << shift) as f32;
                            if max_mul * scale <= 30000.0 && max_add * scale <= 5e8 {
                                use_int = true;
                                for ch in 0..c {
                                    mul_i[ch] = (mul[ch] * scale).round() as i16;
                                    add_i[ch] = (add[ch] * scale).round() as i32;
                                }
                            }
                        }
                        steps.push(Step::BatchNorm {
                            src: src.base,
                            out: out_idx,
                            c,
                            plane: out_ws,
                            q: qout,
                            params: Arc::new(BnParams {
                                mul,
                                add,
                                use_int,
                                mul_i,
                                add_i,
                                shift,
                            }),
                            name: Arc::from(step_name.as_str()),
                        });
                        let nv = NativeVal {
                            base: Base::Add(out_idx),
                            c,
                            h,
                            w,
                            out_ws,
                            c1_alloc,
                            q: qout,
                        };
                        vals.insert(out.clone(), PlanVal::Native(nv));
                        if let Some(&ci) = bn_clip_after.get(&li) {
                            vals.insert(
                                prog.layers[ci].output.clone(),
                                PlanVal::Native(nv),
                            );
                        }
                    }
                    crate::program::CpuOp::LeakyRelu { alpha } => {
                        let v = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        let (mn, mx) = *ranges.get(&out)?;
                        let qout = fb_quant_range(mn, mx)?;
                        let dims = prog.shapes.get(&out)?.clone();
                        let idims = prog
                            .shapes
                            .get(&layer.inputs[0])
                            .cloned()
                            .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                        let lut = fb_make_lut(v.q, qout, |x| {
                            if x < 0.0 {
                                x * *alpha
                            } else {
                                x
                            }
                        });
                        let nv = fb_add_step(
                            dev,
                            &mut add_bufs,
                            &mut steps,
                            &out,
                            &dims,
                            qout,
                            FbOp::Lut(lut),
                            vec![FbInput::Native { val: v, dims: idims }],
                            data_flags,
                        )?;
                        vals.insert(out, PlanVal::Native(nv));
                    }
                    crate::program::CpuOp::AvgPool { kh, kw, sh, sw, pads } => {
                        let v = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        if pads.len() != 4 {
                            return None;
                        }
                        let (mn, mx) = *ranges.get(&out)?;
                        let qout = fb_quant_range(mn, mx)?;
                        let dims = prog.shapes.get(&out)?.clone();
                        let idims = prog
                            .shapes
                            .get(&layer.inputs[0])
                            .cloned()
                            .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                        let nv = fb_add_step(
                            dev,
                            &mut add_bufs,
                            &mut steps,
                            &out,
                            &dims,
                            qout,
                            FbOp::AvgPool {
                                kh: *kh,
                                kw: *kw,
                                sh: *sh,
                                sw: *sw,
                                pads: [pads[0], pads[1], pads[2], pads[3]],
                            },
                            vec![FbInput::Native { val: v, dims: idims }],
                            data_flags,
                        )?;
                        vals.insert(out, PlanVal::Native(nv));
                    }
                    crate::program::CpuOp::ResizeBilinear {
                        out_h,
                        out_w,
                        half_pixel,
                    } => {
                        let v = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        let (mn, mx) = *ranges.get(&out)?;
                        let qout = fb_quant_range(mn, mx)?;
                        let dims = prog.shapes.get(&out)?.clone();
                        let idims = prog
                            .shapes
                            .get(&layer.inputs[0])
                            .cloned()
                            .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                        let nv = fb_add_step(
                            dev,
                            &mut add_bufs,
                            &mut steps,
                            &out,
                            &dims,
                            qout,
                            FbOp::ResizeBilinear {
                                out_h: *out_h,
                                out_w: *out_w,
                                half_pixel: *half_pixel,
                            },
                            vec![FbInput::Native { val: v, dims: idims }],
                            data_flags,
                        )?;
                        vals.insert(out, PlanVal::Native(nv));
                    }
                    crate::program::CpuOp::ReduceMean { axes, keepdims }
                    | crate::program::CpuOp::ReduceMax { axes, keepdims } => {
                        let mean = matches!(
                            kind,
                            crate::program::CpuOp::ReduceMean { .. }
                        );
                        if axes.len() != 1 || axes[0] != 1 || !*keepdims {
                            return None;
                        }
                        let v = match vals.get(&layer.inputs[0])? {
                            PlanVal::Native(v) => *v,
                            _ => return None,
                        };
                        let (mn, mx) = *ranges.get(&out)?;
                        let qout = fb_quant_range(mn, mx)?;
                        let dims = prog.shapes.get(&out)?.clone();
                        let idims = prog
                            .shapes
                            .get(&layer.inputs[0])
                            .cloned()
                            .unwrap_or_else(|| vec![1, v.c, v.h, v.w]);
                        let nv = fb_add_step(
                            dev,
                            &mut add_bufs,
                            &mut steps,
                            &out,
                            &dims,
                            qout,
                            FbOp::Reduce {
                                mean,
                                axis: 1,
                                keepdims: true,
                            },
                            vec![FbInput::Native { val: v, dims: idims }],
                            data_flags,
                        )?;
                        vals.insert(out, PlanVal::Native(nv));
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }
        // Build combined per-core chained jobs for viable chains where the
        // forced plans actually produced matching segment/band layouts.
        let mut chain_jobs: Vec<ChainedI8Job> = Vec::new();
        let mut chain_first: HashMap<usize, (Vec<usize>, usize)> = HashMap::new();
        let mut chain_drop: HashSet<usize> = HashSet::new();
        let mut merged_layers_used: HashSet<usize> = HashSet::new();
        let build_chains = std::env::var("RSRCNN_I8_CHAINS").as_deref() != Ok("0");
        for group in &merged_chain_pairs {
            if !build_chains { break; }
            let rem: Vec<usize> = group
                .iter()
                .copied()
                .filter(|li| !fused_a_layers.contains(li))
                .collect();
            let idxs: Vec<usize> = rem
                .iter()
                .filter_map(|li| layer_to_model.get(li).copied())
                .collect();
            if idxs.len() != rem.len() || idxs.len() < 2 {
                continue;
            }
            match prepare_chained_i8_job(dev, &mut models, &idxs) {
                Ok(job) => {
                    let jidx = chain_jobs.len();
                    chain_jobs.push(job);
                    for &mi in &idxs[1..] {
                        chain_drop.insert(mi);
                    }
                    chain_first.insert(idxs[0], (idxs, jidx));
                    for &li in group {
                        merged_layers_used.insert(li);
                    }
                }
                Err(e) => {
                    if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                        eprintln!("merged chain skipped: {e}");
                    }
                }
            }
        }
        for group in &chains {
            if !build_chains { break; }
            if group.iter().any(|li| merged_layers_used.contains(li)) {
                continue;
            }
            let rem: Vec<usize> = group
                .iter()
                .copied()
                .filter(|li| !fused_a_layers.contains(li))
                .collect();
            let idxs: Vec<usize> = rem
                .iter()
                .filter_map(|li| layer_to_model.get(li).copied())
                .collect();
            if idxs.len() != rem.len() || idxs.len() < 2 {
                continue;
            }
            match prepare_chained_i8_job(dev, &mut models, &idxs) {
                Ok(job) => {
                    let jidx = chain_jobs.len();
                    chain_jobs.push(job);
                    for &mi in &idxs[1..] {
                        chain_drop.insert(mi);
                    }
                    chain_first.insert(idxs[0], (idxs, jidx));
                }
                Err(e) => {
                    if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                        eprintln!("chain skipped: {e}");
                    }
                }
            }
        }
        for groups in [&forced_single_chains, &forced_channel_chains] {
            if !build_chains { break; }
            for group in groups {
                let rem: Vec<usize> = group
                    .iter()
                    .copied()
                    .filter(|li| !fused_a_layers.contains(li))
                    .collect();
                let idxs: Vec<usize> = rem
                    .iter()
                    .filter_map(|li| layer_to_model.get(li).copied())
                    .collect();
                if idxs.len() != rem.len() || idxs.len() < 2 {
                    continue;
                }
                match prepare_chained_i8_job(dev, &mut models, &idxs) {
                    Ok(job) => {
                        let jidx = chain_jobs.len();
                        chain_jobs.push(job);
                        for &mi in &idxs[1..] {
                            chain_drop.insert(mi);
                        }
                        chain_first.insert(idxs[0], (idxs, jidx));
                    }
                    Err(e) => {
                        if std::env::var("RSRCNN_INT8_DEBUG").is_ok() {
                            eprintln!("chain skipped: {e}");
                        }
                    }
                }
            }
        }
        if !chain_jobs.is_empty() {
            let mut new_steps = Vec::with_capacity(steps.len());
            for st in steps {
                match st {
                    Step::Conv { model, fill, name } => {
                        if let Some((idxs, jidx)) = chain_first.get(&model) {
                            new_steps.push(Step::ConvChain {
                                models: Arc::from(idxs.as_slice()),
                                job: *jidx,
                                fill,
                                name,
                            });
                        } else if !chain_drop.contains(&model) {
                            new_steps.push(Step::Conv { model, fill, name });
                        }
                    }
                    other => new_steps.push(other),
                }
            }
            steps = new_steps;
        }
        steps.extend(deferred_output_steps);
        let single_f32 = prog.outputs.len() == 1
            && matches!(vals.get(&prog.outputs[0].0), Some(PlanVal::F32 { .. }));
        if !single_f32 {
            for (oi, (oname, _dims)) in prog.outputs.iter().enumerate() {
                if planned_outputs.contains(&oi) {
                    continue;
                }
                match vals.get(oname)? {
                    PlanVal::Native(v) => {
                        steps.push(Step::Output {
                            src: v.base,
                            out_idx: oi,
                            c: v.c,
                            h: v.h,
                            w: v.w,
                            q: v.q,
                            sigmoid: false,
                        });
                    }
                    PlanVal::F32 { .. } => return None,
                }
            }
        }
        let output_dims = prog.outputs.iter().map(|(_, d)| d.clone()).collect();
        let output_slots = vec![Vec::new(); prog.outputs.len()];
        Some(Int8Plan {
            batch: batch_cap,
            models,
            chain_jobs,
            add_bufs,
            gemms,
            gemm_i8,
            steps,
            input_dims: prog.input_dims.clone(),
            output_dims,
            single_f32,
            output_slots,
            input_q,
            gap_scratch: Vec::new(),
            fb_convs,
        })
    }

    fn sync_base(&self, dev: &Device, base: Base) -> io::Result<()> {
        let _ = dev;
        match base {
            Base::Conv(i) => self.models[i].sync_out_cache(),
            Base::Add(i) => {
                let ab = &self.add_bufs[i];
                if !ab.np_dirty {
                    return Ok(());
                }
                let bytes = ab.c.div_ceil(16) * ab.out_ws * 16;
                ab.buffer.sync_from_device_range(0, bytes)
            }
        }
    }

    fn first_input_model(&self) -> Option<usize> {
        match self.steps.first()? {
            Step::Conv { model, fill, .. } if *fill => Some(*model),
            Step::ConvChain { models, fill, .. } if *fill => Some(models[0]),
            _ => None,
        }
    }

    /// Copy of the packed ARGB int8 input currently held by the plan's first
    /// model, if the plan starts from an ARGB int8 input.
    pub fn packed_input_snapshot(&self) -> Option<Vec<u8>> {
        let m = self.first_input_model()?;
        self.models[m].packed_input_snapshot()
    }

    /// Fill the plan's first input buffer from pre-quantized packed RGB int8
    /// bytes, then call [`run_prefilled`](Self::run_prefilled).
    pub fn fill_packed_input(&mut self, packed: &[u8]) -> io::Result<()> {
        let m = self.first_input_model().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Int8Plan::fill_packed_input: plan has no packed ARGB input",
            )
        })?;
        self.models[m].fill_packed_argb(packed)
    }

    /// Run with the input buffer already filled (e.g. via
    /// [`fill_packed_input`](Self::fill_packed_input)).
    pub fn run_prefilled(&mut self, dev: &Device) -> io::Result<Tensor> {
        Ok(self.run_inner(dev, None, None, None)?.remove(0))
    }

    /// Run with a pre-quantized packed RGB int8 input (`w*h*3` bytes),
    /// copying it into the input buffer each call.
    pub fn run_packed_argb(&mut self, dev: &Device, packed: &[u8]) -> io::Result<Tensor> {
        Ok(self.run_inner(dev, None, Some(packed), None)?.remove(0))
    }

    pub fn run(&mut self, dev: &Device, input: &[f32]) -> io::Result<Tensor> {
        Ok(self.run_inner(dev, Some(input), None, None)?.remove(0))
    }

    pub fn run_multi(&mut self, dev: &Device, input: &[f32]) -> io::Result<Vec<Tensor>> {
        self.run_inner(dev, Some(input), None, None)
    }

    pub fn run_multi_into(
        &mut self,
        dev: &Device,
        input: &[f32],
        out: &mut [Tensor],
    ) -> io::Result<()> {
        let _ = self.run_inner(dev, Some(input), None, Some(out))?;
        Ok(())
    }

    fn run_inner(
        &mut self,
        dev: &Device,
        input: Option<&[f32]>,
        packed: Option<&[u8]>,
        mut out_bufs: Option<&mut [Tensor]>,
    ) -> io::Result<Vec<Tensor>> {
        let _ = self.input_q;
        let timing = std::env::var("RSRCNN_TIMING").as_deref() == Ok("1");
        let verbose = std::env::var("RSRCNN_TIMING_VERBOSE").is_ok();
        let t_all = std::time::Instant::now();
        let (mut t_fill, mut t_submit, mut t_sync, mut t_add, mut t_misc, mut t_gap, mut t_gemm) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO,
             std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO,
             std::time::Duration::ZERO);
        let mut n_tasks_total = 0usize;
        let mut f32_buf: Vec<f32> = Vec::new();
        let debug_dump = std::env::var("RSRCNN_INT8_DUMP").is_ok();
        let sync_each = std::env::var("RSRCNN_INT8_SYNC_EACH").is_ok();
        let mut si = 0usize;
        while si < self.steps.len() {
            if self.batch
                && !debug_dump
                && !sync_each
                && matches!(
                    &self.steps[si],
                    Step::Conv { .. } | Step::ConvChain { .. }
                )
            {
                let mut n = 0usize;
                while let Some(step) = self.steps.get(si + n) {
                    match step {
                        Step::Conv { fill, .. } | Step::ConvChain { fill, .. } => {
                            if *fill && n > 0 {
                                break;
                            }
                            n += 1;
                        }
                        _ => break,
                    }
                }
                let t0 = std::time::Instant::now();
                let (fill_kind, fill_model) = match &self.steps[si] {
                    Step::Conv { model, fill, .. } if *fill => (0usize, *model),
                    Step::ConvChain { models, fill, .. } if *fill => (1usize, models[0]),
                    _ => (2usize, 0usize),
                };
                if fill_kind < 2 {
                    if let Some(input) = input {
                        let (h, w) = (
                            self.models[fill_model].in_h,
                            self.models[fill_model].in_w,
                        );
                        self.models[fill_model].fill_from_nchw_f32(input, h, w)?;
                    } else if let Some(packed) = packed {
                        self.models[fill_model].fill_packed_argb(packed)?;
                    } else if si != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "run_prefilled: later graph input needs explicit fill",
                        ));
                    }
                }
                let t1 = std::time::Instant::now();
                let mut phases: Vec<crate::ioctl::RknpuSubmit> = Vec::with_capacity(n);
                let mut batch_tasks = 0usize;
                for k in 0..n {
                    match &self.steps[si + k] {
                        Step::Conv { model, .. } => {
                            batch_tasks += self.models[*model].n_tasks();
                            phases.push(self.models[*model].make_submit(true));
                        }
                        Step::ConvChain { job, .. } => {
                            batch_tasks += self.chain_jobs[*job].n_tasks();
                            phases.push(self.chain_jobs[*job].make_submit(true));
                        }
                        _ => unreachable!(),
                    }
                }
                crate::ops::ensure_family(dev, crate::ops::FAMILY_CNA)?;
                let t2 = std::time::Instant::now();
                match dev.submit_batch(&mut phases, 6000) {
                    Ok(hw_ns) => {
                        let t3 = std::time::Instant::now();
                        if timing {
                            t_fill += t1 - t0;
                            t_submit += t3 - t2;
                            n_tasks_total += batch_tasks;
                            if verbose {
                                eprintln!(
                                    "  i8 batch {} phases tasks={} fill={:?} submit={:?} hw={}ns",
                                    n,
                                    batch_tasks,
                                    t1 - t0,
                                    t3 - t2,
                                    hw_ns
                                );
                            }
                        }
                        si += n;
                        continue;
                    }
                    Err(e)
                        if matches!(
                            e.raw_os_error(),
                            Some(1) | Some(13) | Some(16) | Some(22) | Some(25) | Some(38)
                        ) =>
                    {
                        // Old/unsupported kernel or busy queue: fall back to
                        // the normal per-step submission path.
                    }
                    Err(e) => return Err(e),
                }
            }
            let step = self.steps[si].clone();
            let next_is_compute = matches!(
                self.steps.get(si + 1),
                Some(Step::Conv { .. }) | Some(Step::ConvChain { .. })
            );
            let block_here = debug_dump || sync_each || !next_is_compute;
            match step {
                Step::Conv { model, fill, name } => {
                    let t0 = std::time::Instant::now();
                    if fill {
                        if let Some(input) = input {
                            let (h, w) = (self.models[model].in_h, self.models[model].in_w);
                            self.models[model].fill_from_nchw_f32(input, h, w)?;
                        } else if let Some(packed) = packed {
                            self.models[model].fill_packed_argb(packed)?;
                        } else if si != 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "run_prefilled: later graph input needs explicit fill",
                            ));
                        }
                    }
                    let t1 = std::time::Instant::now();
                    if block_here {
                        self.models[model].submit_with_sync(dev, false)?;
                    } else {
                        self.models[model].submit_async(dev)?;
                    }
                    let t2 = std::time::Instant::now();
                    if timing {
                        t_fill += t1 - t0;
                        t_submit += t2 - t1;
                        n_tasks_total += self.models[model].n_tasks();
                        if verbose {
                            eprintln!(
                                "  i8 step {si} {name}: tasks={} fill={:?} submit={:?}",
                                self.models[model].n_tasks(),
                                t1 - t0,
                                t2 - t1
                            );
                        }
                    }
                    if debug_dump {
                        self.models[model].sync_out_cache()?;
                        let m = &self.models[model];
                        let qv = m.read_out_nchw_i8();
                        let q = m.q;
                        let vals_f: Vec<f32> = qv
                            .iter()
                            .map(|&v| (v as f32 - q.out_zp as f32) * q.out_scale)
                            .collect();
                        debug_compare(&name, &vals_f);
                    }
                }
                Step::ConvChain { models, job, fill, name } => {
                    let t0 = std::time::Instant::now();
                    if fill {
                        if let Some(input) = input {
                            let (h, w) = (
                                self.models[models[0]].in_h,
                                self.models[models[0]].in_w,
                            );
                            self.models[models[0]]
                                .fill_from_nchw_f32(input, h, w)?;
                        } else if let Some(packed) = packed {
                            self.models[models[0]].fill_packed_argb(packed)?;
                        } else if si != 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "run_prefilled: later graph input needs explicit fill",
                            ));
                        }
                    }
                    let t1 = std::time::Instant::now();
                    if block_here {
                        self.chain_jobs[job].submit(dev)?;
                    } else {
                        self.chain_jobs[job].submit_async(dev)?;
                    }
                    let t2 = std::time::Instant::now();
                    if timing {
                        t_fill += t1 - t0;
                        t_submit += t2 - t1;
                        let nt = self.chain_jobs[job].n_tasks();
                        n_tasks_total += nt;
                        if verbose {
                            eprintln!(
                                "  i8 chain {name}: models={} tasks={} fill={:?} submit={:?}",
                                models.len(), nt, t1 - t0, t2 - t1
                            );
                        }
                    }
                    if debug_dump {
                        for &mi in models.iter() {
                            self.models[mi].sync_out_cache()?;
                            let m = &self.models[mi];
                            let qv = m.read_out_nchw_i8();
                            let q = m.q;
                            let vals_f: Vec<f32> = qv
                                .iter()
                                .map(|&v| (v as f32 - q.out_zp as f32) * q.out_scale)
                                .collect();
                            let _ = (&vals_f, m);
                        }
                    }
                }
                Step::Add {
                    a,
                    b,
                    out,
                    c,
                    plane,
                    qa,
                    qb,
                    qout,
                    name,
                } => {
                    let t0 = std::time::Instant::now();
                    self.sync_base(dev, a)?;
                    self.sync_base(dev, b)?;
                    let t1 = std::time::Instant::now();
                    if timing { t_sync += t1 - t0; }
                    let a_owned: Option<Vec<u8>> = match a {
                        Base::Add(i) => Some(self.add_bufs[i].buffer.as_slice().to_vec()),
                        Base::Conv(_) => None,
                    };
                    let b_owned: Option<Vec<u8>> = match b {
                        Base::Add(i) => Some(self.add_bufs[i].buffer.as_slice().to_vec()),
                        Base::Conv(_) => None,
                    };
                    let raw_a: &[u8] = match a {
                        Base::Conv(i) => self.models[i].out_raw(),
                        Base::Add(_) => a_owned.as_deref().unwrap(),
                    };
                    let raw_b: &[u8] = match b {
                        Base::Conv(i) => self.models[i].out_raw(),
                        Base::Add(_) => b_owned.as_deref().unwrap(),
                    };
                    let inv_out = 1.0f32 / qout.scale;
                    let a_off = qa.zp as f32;
                    let b_off = qb.zp as f32;
                    let out_zp = qout.zp as f32;
                    let ma = qa.scale * inv_out;
                    let mb = qb.scale * inv_out;
                    let cc = out_zp - a_off * ma - b_off * mb;
                    let _as_ = qa.scale;
                    let _bs_ = qb.scale;
                    let c1 = c.div_ceil(16);
                    // Fixed-point NEON fast path: coefficients in Q14 i16 and a
                    // matching i32 constant. Falls back to f32 when the scale
                    // ratio does not fit i16.
                    #[cfg(target_arch = "aarch64")]
                    let fast_coeffs: Option<(i16, i16, i16)> = {
                        if ma >= 0.0
                            && mb >= 0.0
                            && ma <= 1.0
                            && mb <= 1.0
                            && cc.abs() <= 32000.0
                        {
                            Some((
                                (ma * 32767.0).round() as i16,
                                (mb * 32767.0).round() as i16,
                                cc.round() as i16,
                            ))
                        } else {
                            None
                        }
                    };
                    let int_coeffs: Option<(i16, i16, i32, u32)> = {
                        const S: u32 = 14;
                        let qa_i = (ma as f64 * (1u32 << S) as f64).round();
                        let qb_i = (mb as f64 * (1u32 << S) as f64).round();
                        let kc_i = (cc as f64 * (1u32 << S) as f64).round();
                        if qa_i.abs() <= 32767.0
                            && qb_i.abs() <= 32767.0
                            && kc_i.abs() <= (i32::MAX as f64) / 2.0
                        {
                            Some((
                                qa_i as i16,
                                qb_i as i16,
                                kc_i as i32,
                                S,
                            ))
                        } else {
                            None
                        }
                    };
                    let ab = &mut self.add_bufs[out];
                    let dst = ab.buffer.as_mut_slice();
                    for g in 0..c1 {
                        let base = g * plane * 16;
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            if let Some((fa, fb, fc)) = fast_coeffs {
                                add_atoms16_fast_neon(
                                    raw_a.as_ptr(),
                                    raw_b.as_ptr(),
                                    dst.as_mut_ptr(),
                                    base,
                                    plane,
                                    fa,
                                    fb,
                                    fc,
                                );
                            } else if let Some((nia, nib, kc, sh)) = int_coeffs {
                                add_atoms16_i16_neon(
                                    raw_a.as_ptr(),
                                    raw_b.as_ptr(),
                                    dst.as_mut_ptr(),
                                    base,
                                    plane,
                                    nia,
                                    nib,
                                    kc,
                                    sh,
                                );
                            } else {
                                add_atoms16_neon(
                                    raw_a.as_ptr(),
                                    raw_b.as_ptr(),
                                    dst.as_mut_ptr(),
                                    base,
                                    plane,
                                    ma,
                                    mb,
                                    cc,
                                );
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        for p in 0..plane {
                            let off = base + p * 16;
                            let mut o = [0u8; 16];
                            for lane in 0..16 {
                                let va = raw_a[off + lane] as i8 as f32;
                                let vb = raw_b[off + lane] as i8 as f32;
                                let real = (va - a_off) * as_ + (vb - b_off) * bs_;
                                let qv = (real * inv_out + out_zp).round();
                                o[lane] = qv.clamp(-128.0, 127.0) as i8 as u8;
                            }
                            dst[off..off + 16].copy_from_slice(&o);
                        }
                    }
                    let loop_end = std::time::Instant::now();
                    let c1r = c.div_ceil(16);
                    ab.buffer.sync_to_device_range(0, c1r * plane * 16)?;
                    if timing { t_add += loop_end - t1; t_sync += loop_end.elapsed(); }
                    if timing && verbose {
                        eprintln!("  i8 add {name}: ms={:.3}", (loop_end - t1).as_secs_f64() * 1e3);
                    }
                    if debug_dump {
                        let mut vf = vec![0f32; c * plane];
                        for ch in 0..c {
                            let g = ch / 16;
                            let lane = ch % 16;
                            let base = (g * plane) * 16 + lane;
                            for p in 0..plane {
                                vf[ch * plane + p] =
                                    (ab.buffer.as_slice()[base + p * 16] as i8 as f32
                                        - qout.zp as f32)
                                        * qout.scale;
                            }
                        }
                        debug_compare(&name, &vf);
                    }
                }
                Step::BatchNorm {
                    src,
                    out,
                    c,
                    plane,
                    q,
                    params,
                    name,
                } => {
                    let tm0 = std::time::Instant::now();
                    self.sync_base(dev, src)?;
                    let src_ptr: *const u8 = match src {
                        Base::Conv(i) => self.models[i].out_raw().as_ptr(),
                        Base::Add(i) => self.add_bufs[i].buffer.as_slice().as_ptr(),
                    };
                    let groups = c.div_ceil(16);
                    let ab = &mut self.add_bufs[out];
                    let dst_ptr = ab.buffer.as_mut_slice().as_mut_ptr();
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        if params.use_int {
                            let sh = params.shift;
                            let half = if sh > 0 { 1i32 << (sh - 1) } else { 0 };
                            let vhalf = vdupq_n_s32(half);
                            let vshift = vdupq_n_s32(-(sh as i32));
                            for g in 0..groups {
                                let base = g * plane * 16;
                                let mp = params.mul_i.as_ptr().add(g * 16);
                                let ap = params.add_i.as_ptr().add(g * 16);
                                let mlo = vld1q_s16(mp);
                                let mhi = vld1q_s16(mp.add(8));
                                let a0 = vld1q_s32(ap);
                                let a1 = vld1q_s32(ap.add(4));
                                let a2 = vld1q_s32(ap.add(8));
                                let a3 = vld1q_s32(ap.add(12));
                                for p in 0..plane {
                                    let off = base + p * 16;
                                    let vin = vld1q_s8(src_ptr.add(off) as *const i8);
                                    let l16 = vmovl_s8(vget_low_s8(vin));
                                    let h16 = vmovl_s8(vget_high_s8(vin));
                                    let r0 = vaddq_s32(
                                        vmull_s16(vget_low_s16(l16), vget_low_s16(mlo)),
                                        a0,
                                    );
                                    let r1 = vaddq_s32(
                                        vmull_s16(vget_high_s16(l16), vget_high_s16(mlo)),
                                        a1,
                                    );
                                    let r2 = vaddq_s32(
                                        vmull_s16(vget_low_s16(h16), vget_low_s16(mhi)),
                                        a2,
                                    );
                                    let r3 = vaddq_s32(
                                        vmull_s16(vget_high_s16(h16), vget_high_s16(mhi)),
                                        a3,
                                    );
                                    let q0 = vshlq_s32(vaddq_s32(r0, vhalf), vshift);
                                    let q1 = vshlq_s32(vaddq_s32(r1, vhalf), vshift);
                                    let q2 = vshlq_s32(vaddq_s32(r2, vhalf), vshift);
                                    let q3 = vshlq_s32(vaddq_s32(r3, vhalf), vshift);
                                    let s0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                                    let s1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                                    let o8 = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
                                    vst1q_s8(dst_ptr.add(off) as *mut i8, o8);
                                }
                            }
                        } else {
                        for g in 0..groups {
                            let base = g * plane * 16;
                            let mulp = params.mul.as_ptr().add(g * 16);
                            let addp = params.add.as_ptr().add(g * 16);
                            let m0 = vld1q_f32(mulp);
                            let m1 = vld1q_f32(mulp.add(4));
                            let m2 = vld1q_f32(mulp.add(8));
                            let m3 = vld1q_f32(mulp.add(12));
                            let a0 = vld1q_f32(addp);
                            let a1 = vld1q_f32(addp.add(4));
                            let a2 = vld1q_f32(addp.add(8));
                            let a3 = vld1q_f32(addp.add(12));
                            for p in 0..plane {
                                let off = base + p * 16;
                                let vin = vld1q_s8(src_ptr.add(off) as *const i8);
                                let l16 = vmovl_s8(vget_low_s8(vin));
                                let h16 = vmovl_s8(vget_high_s8(vin));
                                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16)));
                                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16)));
                                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16)));
                                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16)));
                                let q0 = vcvtnq_s32_f32(vfmaq_f32(a0, f0, m0));
                                let q1 = vcvtnq_s32_f32(vfmaq_f32(a1, f1, m1));
                                let q2 = vcvtnq_s32_f32(vfmaq_f32(a2, f2, m2));
                                let q3 = vcvtnq_s32_f32(vfmaq_f32(a3, f3, m3));
                                let s0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                                let s1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                                let o8 = vcombine_s8(vqmovn_s16(s0), vqmovn_s16(s1));
                                vst1q_s8(dst_ptr.add(off) as *mut i8, o8);
                            }
                        }
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    unsafe {
                        for g in 0..groups {
                            let base = g * plane * 16;
                            for p in 0..plane {
                                let off = base + p * 16;
                                for lane in 0..16 {
                                    let ch = g * 16 + lane;
                                    let x = *src_ptr.add(off + lane) as i8 as f32;
                                    let y = (x * params.mul[ch] + params.add[ch])
                                        .round()
                                        .clamp(-128.0, 127.0)
                                        as i8 as u8;
                                    *dst_ptr.add(off + lane) = y;
                                }
                            }
                        }
                    }
                    ab.buffer.sync_to_device_range(0, groups * plane * 16)?;
                    if debug_dump {
                        let mut vf = vec![0f32; c * plane];
                        for ch in 0..c {
                            let gg = ch / 16;
                            let lane = ch % 16;
                            let base = (gg * plane) * 16 + lane;
                            for pp in 0..plane {
                                vf[ch * plane + pp] =
                                    (ab.buffer.as_slice()[base + pp * 16] as i8 as f32
                                        - q.zp as f32)
                                        * q.scale;
                            }
                        }
                        debug_compare(&name, &vf);
                    }
                    if timing {
                        let e = tm0.elapsed();
                        t_add += e;
                        if verbose {
                            eprintln!("  i8 bn {name}: {:?}", e);
                        }
                    }
                }
                Step::MaxPool {
                    src,
                    out,
                    c,
                    h,
                    w,
                    out_h,
                    out_w,
                    kh,
                    kw,
                    sh,
                    sw,
                    pt,
                    pl,
                    q,
                    name,
                } => {
                    let tm0 = std::time::Instant::now();
                    self.sync_base(dev, src)?;
                    let src_ptr: *const u8 = match src {
                        Base::Conv(i) => self.models[i].out_raw().as_ptr(),
                        Base::Add(i) => self.add_bufs[i].buffer.as_slice().as_ptr(),
                    };
                    let groups = c.div_ceil(16);
                    let out_ws = out_h * out_w;
                    let in_ws = h * w;
                    let dst_slice = self.add_bufs[out].buffer.as_mut_slice();
                    let dst_ptr = dst_slice.as_mut_ptr();
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        if kh == 3 && kw == 3 && sh == 2 && sw == 2 && pt == 0 && pl == 0 {
                            // Common unpadded 3x3/stride2 MaxPool: branchless unrolled.
                            for g in 0..groups {
                                let in_g = g * in_ws * 16;
                                let out_g = g * out_ws * 16;
                                for oy in 0..out_h {
                                    let y0 = oy * 2;
                                    let r0 = in_g + y0 * w * 16;
                                    let r1 = r0 + w * 16;
                                    let r2 = r1 + w * 16;
                                    let orow = out_g + oy * out_w * 16;
                                    for ox in 0..out_w {
                                        let x = ox * 2 * 16;
                                        let a = vld1q_s8(src_ptr.add(r0 + x) as *const i8);
                                        let b = vld1q_s8(src_ptr.add(r0 + x + 16) as *const i8);
                                        let c = vld1q_s8(src_ptr.add(r0 + x + 32) as *const i8);
                                        let d = vld1q_s8(src_ptr.add(r1 + x) as *const i8);
                                        let e = vld1q_s8(src_ptr.add(r1 + x + 16) as *const i8);
                                        let f = vld1q_s8(src_ptr.add(r1 + x + 32) as *const i8);
                                        let g0 = vld1q_s8(src_ptr.add(r2 + x) as *const i8);
                                        let h0 = vld1q_s8(src_ptr.add(r2 + x + 16) as *const i8);
                                        let i0 = vld1q_s8(src_ptr.add(r2 + x + 32) as *const i8);
                                        let m0 = vmaxq_s8(vmaxq_s8(a, b), c);
                                        let m1 = vmaxq_s8(vmaxq_s8(d, e), f);
                                        let m2 = vmaxq_s8(vmaxq_s8(g0, h0), i0);
                                        let m = vmaxq_s8(vmaxq_s8(m0, m1), m2);
                                        vst1q_s8(dst_ptr.add(orow + ox * 16) as *mut i8, m);
                                    }
                                }
                            }
                        } else if kh == 3 && kw == 3 && sh == 2 && sw == 2 {
                            // Padded 3x3/stride2 MaxPool: branchless interior,
                            // guarded boundary pixels.
                            for g in 0..groups {
                                let in_g = g * in_ws * 16;
                                let out_g = g * out_ws * 16;
                                for oy in 0..out_h {
                                    let y0 = (oy * 2) as isize - pt as isize;
                                    let orow = out_g + oy * out_w * 16;
                                    for ox in 0..out_w {
                                        let x0 = (ox * 2) as isize - pl as isize;
                                        let dst = dst_ptr.add(orow + ox * 16);
                                        if y0 >= 0 && y0 + 2 < h as isize && x0 >= 0 && x0 + 2 < w as isize {
                                            let r0 = in_g + (y0 as usize * w + x0 as usize) * 16;
                                            let r1 = r0 + w * 16;
                                            let r2 = r1 + w * 16;
                                            let a = vld1q_s8(src_ptr.add(r0) as *const i8);
                                            let b = vld1q_s8(src_ptr.add(r0 + 16) as *const i8);
                                            let c = vld1q_s8(src_ptr.add(r0 + 32) as *const i8);
                                            let d = vld1q_s8(src_ptr.add(r1) as *const i8);
                                            let e = vld1q_s8(src_ptr.add(r1 + 16) as *const i8);
                                            let f = vld1q_s8(src_ptr.add(r1 + 32) as *const i8);
                                            let g0 = vld1q_s8(src_ptr.add(r2) as *const i8);
                                            let h0 = vld1q_s8(src_ptr.add(r2 + 16) as *const i8);
                                            let i0 = vld1q_s8(src_ptr.add(r2 + 32) as *const i8);
                                            let m0 = vmaxq_s8(vmaxq_s8(a, b), c);
                                            let m1 = vmaxq_s8(vmaxq_s8(d, e), f);
                                            let m2 = vmaxq_s8(vmaxq_s8(g0, h0), i0);
                                            let m = vmaxq_s8(vmaxq_s8(m0, m1), m2);
                                            vst1q_s8(dst as *mut i8, m);
                                        } else {
                                            let mut acc = vdupq_n_s8(-128);
                                            for ky in 0..3usize {
                                                let iy = y0 + ky as isize;
                                                if iy < 0 || iy >= h as isize { continue; }
                                                for kx in 0..3usize {
                                                    let ix = x0 + kx as isize;
                                                    if ix < 0 || ix >= w as isize { continue; }
                                                    let off = in_g + (iy as usize * w + ix as usize) * 16;
                                                    let vv = vld1q_s8(src_ptr.add(off) as *const i8);
                                                    acc = vmaxq_s8(acc, vv);
                                                }
                                            }
                                            vst1q_s8(dst as *mut i8, acc);
                                        }
                                    }
                                }
                            }
                        } else if kh == 3
                            && kw == 3
                            && sh == 1
                            && sw == 1
                            && pt == 1
                            && pl == 1
                            && out_h == h
                            && out_w == w
                            && w >= 2
                        {
                            // Padded 3x3/stride1 MaxPool (SPPF): horizontal
                            // 3-window max computed once per input row with a
                            // sliding register window, then vertical max of
                            // three cached rows. ~2x fewer vector loads than
                            // recomputing the full 3x3 window per pixel.
                            let row_bytes = out_w * 16;
                            let mut hmax = vec![0u8; (h + 2) * row_bytes];
                            let hptr = hmax.as_mut_ptr();
                            unsafe {
                                let neg = vdupq_n_s8(-128);
                                for x in 0..out_w {
                                    vst1q_s8(hptr.add(x * 16) as *mut i8, neg);
                                    vst1q_s8(
                                        hptr.add((h + 1) * row_bytes + x * 16) as *mut i8,
                                        neg,
                                    );
                                }
                            }
                            for g in 0..groups {
                                let in_g = g * in_ws * 16;
                                let out_g = g * out_ws * 16;
                                for y in 0..h {
                                    let src_row = src_ptr.add(in_g + y * w * 16);
                                    let dst_row = hptr.add((y + 1) * row_bytes);
                                    let mut left = vdupq_n_s8(-128);
                                    let mut mid = vld1q_s8(src_row as *const i8);
                                    let mut right = vld1q_s8(src_row.add(16) as *const i8);
                                    for ox in 0..out_w {
                                        let m = vmaxq_s8(vmaxq_s8(left, mid), right);
                                        vst1q_s8(dst_row.add(ox * 16) as *mut i8, m);
                                        left = mid;
                                        mid = right;
                                        if ox + 2 < w {
                                            right = vld1q_s8(
                                                src_row.add((ox + 2) * 16) as *const i8,
                                            );
                                        } else {
                                            right = vdupq_n_s8(-128);
                                        }
                                    }
                                }
                                for oy in 0..out_h {
                                    let r0 = hptr.add(oy * row_bytes);
                                    let r1 = r0.add(row_bytes);
                                    let r2 = r1.add(row_bytes);
                                    let orow = out_g + oy * out_w * 16;
                                    for ox in 0..out_w {
                                        let a = vld1q_s8(r0.add(ox * 16) as *const i8);
                                        let b = vld1q_s8(r1.add(ox * 16) as *const i8);
                                        let c = vld1q_s8(r2.add(ox * 16) as *const i8);
                                        let m = vmaxq_s8(vmaxq_s8(a, b), c);
                                        vst1q_s8(
                                            dst_ptr.add(orow + ox * 16) as *mut i8,
                                            m,
                                        );
                                    }
                                }
                            }
                        } else {
                            for g in 0..groups {
                                let in_g = g * in_ws * 16;
                                let out_g = g * out_ws * 16;
                                for oy in 0..out_h {
                                    for ox in 0..out_w {
                                        let mut acc = vdupq_n_s8(-128);
                                        for ky in 0..kh {
                                            let iy = (oy * sh + ky) as isize - pt as isize;
                                            if iy < 0 || iy >= h as isize { continue; }
                                            let iy = iy as usize;
                                            for kx in 0..kw {
                                                let ix = (ox * sw + kx) as isize - pl as isize;
                                                if ix < 0 || ix >= w as isize { continue; }
                                                let off = in_g + (iy * w + ix as usize) * 16;
                                                let v = vld1q_s8(src_ptr.add(off) as *const i8);
                                                acc = vmaxq_s8(acc, v);
                                            }
                                        }
                                        let off = out_g + (oy * out_w + ox) * 16;
                                        vst1q_s8(dst_ptr.add(off) as *mut i8, acc);
                                    }
                                }
                            }
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    unsafe {
                        for g in 0..groups {
                            let in_g = g * in_ws * 16;
                            let out_g = g * out_ws * 16;
                            for oy in 0..out_h {
                                for ox in 0..out_w {
                                    for lane in 0..16 {
                                        let mut best = i8::MIN;
                                        for ky in 0..kh {
                                            let iy = (oy * sh + ky) as isize - pt as isize;
                                            if iy < 0 || iy >= h as isize {
                                                continue;
                                            }
                                            let iy = iy as usize;
                                            for kx in 0..kw {
                                                let ix = (ox * sw + kx) as isize - pl as isize;
                                                if ix < 0 || ix >= w as isize {
                                                    continue;
                                                }
                                                let off = in_g
                                                    + (iy * w + ix as usize) * 16
                                                    + lane;
                                                best = best.max(*src_ptr.add(off) as i8);
                                            }
                                        }
                                        let off = out_g + (oy * out_w + ox) * 16 + lane;
                                        *dst_ptr.add(off) = best as u8;
                                    }
                                }
                            }
                        }
                    }
                    self.add_bufs[out]
                        .buffer
                        .sync_to_device_range(0, groups * out_ws * 16)?;
                    if debug_dump {
                        let mut vf = vec![0f32; c * out_ws];
                        let raw = self.add_bufs[out].buffer.as_slice();
                        for ch in 0..c {
                            let gg = ch / 16;
                            let lane = ch % 16;
                            let base = (gg * out_ws) * 16 + lane;
                            for pp in 0..out_ws {
                                vf[ch * out_ws + pp] =
                                    (raw[base + pp * 16] as i8 as f32 - q.zp as f32)
                                        * q.scale;
                            }
                        }
                        debug_compare(&name, &vf);
                    }
                    if timing {
                        let e = tm0.elapsed();
                        t_misc += e;
                        if verbose {
                            eprintln!("  i8 maxpool c={} {}x{}->{}x{} took {:?}", c, h, w, out_h, out_w, e);
                        }
                    }
                }
                Step::Concat {
                    inputs,
                    out,
                    c,
                    h,
                    w,
                    q: qout,
                    name,
                } => {
                    let tm0 = std::time::Instant::now();
                    let out_ws = h * w;
                    let mut raw_ins: Vec<(*const u8, usize, Q)> = Vec::with_capacity(inputs.len());
                    for &(base, ic, qin) in &inputs {
                        self.sync_base(dev, base)?;
                        let ptr: *const u8 = match base {
                            Base::Conv(i) => self.models[i].out_raw().as_ptr(),
                            Base::Add(i) => self.add_bufs[i].buffer.as_slice().as_ptr(),
                        };
                        raw_ins.push((ptr, ic / 16, qin));
                    }
                    let t_sync_in = tm0.elapsed();
                    let t_cp = std::time::Instant::now();
                    {
                        let dst_ptr = self.add_bufs[out].buffer.as_mut_slice().as_mut_ptr();
                        let mut goff = 0usize;
                        for (ptr, ng, qin) in raw_ins {
                            let bytes = ng * out_ws * 16;
                            let dst_off = goff * out_ws * 16;
                            if qin.scale.to_bits() == qout.scale.to_bits() && qin.zp == qout.zp {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        ptr,
                                        dst_ptr.add(dst_off),
                                        bytes,
                                    );
                                }
                            } else {
                                let ma = qin.scale / qout.scale;
                                let ca = qout.zp as f32 - qin.zp as f32 * ma;
                                #[cfg(target_arch = "aarch64")]
                                {
                                    if ma > 0.0
                                        && ma <= 1.0
                                        && ca.abs() <= 32000.0
                                    {
                                        let ma_i = (ma * 32767.0).round() as i16;
                                        let ca_i = ca.round() as i16;
                                        for g in 0..ng {
                                            unsafe {
                                                requant_atoms16_fast_neon(
                                                    ptr,
                                                    dst_ptr.add(dst_off),
                                                    g * out_ws * 16,
                                                    out_ws,
                                                    ma_i,
                                                    ca_i,
                                                );
                                            }
                                        }
                                        goff += ng;
                                        continue;
                                    }
                                    const S: u32 = 14;
                                    let ma_i = (ma as f64 * (1u32 << S) as f64).round();
                                    let ca_i = (ca as f64 * (1u32 << S) as f64).round();
                                    if ma_i.abs() <= 32767.0
                                        && ca_i.abs() <= (i32::MAX as f64) / 2.0
                                    {
                                        for g in 0..ng {
                                            unsafe {
                                                requant_atoms16_i16_neon(
                                                    ptr,
                                                    dst_ptr.add(dst_off),
                                                    g * out_ws * 16,
                                                    out_ws,
                                                    ma_i as i16,
                                                    ca_i as i32,
                                                    S,
                                                );
                                            }
                                        }
                                        goff += ng;
                                        continue;
                                    }
                                }
                                unsafe {
                                    let dbase = dst_ptr.add(dst_off);
                                    for g in 0..ng {
                                        for p in 0..out_ws {
                                            let off = (g * out_ws + p) * 16;
                                            for lane in 0..16 {
                                                let x = *ptr.add(off + lane) as i8 as f32;
                                                let y = (x * ma + ca)
                                                    .round()
                                                    .clamp(-128.0, 127.0)
                                                    as i8 as u8;
                                                *dbase.add(off + lane) = y;
                                            }
                                        }
                                    }
                                }
                            }
                            goff += ng;
                        }
                    }
                    let t_copy = t_cp.elapsed();
                    let t_sout = std::time::Instant::now();
                    self.add_bufs[out]
                        .buffer
                        .sync_to_device_range(0, (c / 16) * out_ws * 16)?;
                    let t_sync_out = t_sout.elapsed();
                    if debug_dump {
                        let mut vf = vec![0f32; c * out_ws];
                        let raw = self.add_bufs[out].buffer.as_slice();
                        for ch in 0..c {
                            let g = ch / 16;
                            let lane = ch % 16;
                            let base = g * out_ws * 16 + lane;
                            for pp in 0..out_ws {
                                vf[ch * out_ws + pp] =
                                    (raw[base + pp * 16] as i8 as f32 - qout.zp as f32)
                                        * qout.scale;
                            }
                        }
                        debug_compare(&name, &vf);
                    }
                    if timing {
                        let e = tm0.elapsed();
                        t_misc += e;
                        if verbose {
                            eprintln!("  i8 concat {name} c={} {}x{} took {:?} (sync_in {:?} copy {:?} sync_out {:?})", c, h, w, e, t_sync_in, t_copy, t_sync_out);
                        }
                    }
                }
                Step::ResizeNearest {
                    src,
                    out,
                    c,
                    in_h,
                    in_w,
                    fy,
                    fx,
                    q: _,
                    name,
                } => {
                    let tm0 = std::time::Instant::now();
                    self.sync_base(dev, src)?;
                    let src_ptr: *const u8 = match src {
                        Base::Conv(i) => self.models[i].out_raw().as_ptr(),
                        Base::Add(i) => self.add_bufs[i].buffer.as_slice().as_ptr(),
                    };
                    let out_h = in_h * fy;
                    let out_w = in_w * fx;
                    let out_ws = out_h * out_w;
                    let in_ws = in_h * in_w;
                    let groups = c.div_ceil(16);
                    let ab = &mut self.add_bufs[out];
                    let dst_ptr = ab.buffer.as_mut_slice().as_mut_ptr();
                    unsafe {
                        if fy == 2 && fx == 2 {
                            #[cfg(target_arch = "aarch64")]
                            {
                                use std::arch::aarch64::*;
                                for g in 0..groups {
                                    let in_g = g * in_ws * 16;
                                    let out_g = g * out_ws * 16;
                                    for sy in 0..in_h {
                                        let in_row = src_ptr.add(in_g + sy * in_w * 16);
                                        for ry in 0..2 {
                                            let out_row = dst_ptr.add(
                                                out_g + ((sy * 2 + ry) * out_w) * 16,
                                            );
                                            for ix in 0..in_w {
                                                let v = vld1q_s8(
                                                    in_row.add(ix * 16) as *const i8,
                                                );
                                                vst1q_s8(
                                                    out_row.add(ix * 32) as *mut i8,
                                                    v,
                                                );
                                                vst1q_s8(
                                                    out_row.add(ix * 32 + 16) as *mut i8,
                                                    v,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                for g in 0..groups {
                                    let in_g = g * in_ws * 16;
                                    let out_g = g * out_ws * 16;
                                    for sy in 0..in_h {
                                        let in_row = src_ptr.add(in_g + sy * in_w * 16);
                                        for ry in 0..2 {
                                            let out_row = dst_ptr.add(
                                                out_g + ((sy * 2 + ry) * out_w) * 16,
                                            );
                                            for ix in 0..in_w {
                                                std::ptr::copy_nonoverlapping(
                                                    in_row.add(ix * 16),
                                                    out_row.add(ix * 32),
                                                    16,
                                                );
                                                std::ptr::copy_nonoverlapping(
                                                    in_row.add(ix * 16),
                                                    out_row.add(ix * 32 + 16),
                                                    16,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for g in 0..groups {
                                let in_g = g * in_ws * 16;
                                let out_g = g * out_ws * 16;
                                for oy in 0..out_h {
                                    let sy = oy / fy;
                                    let in_row = src_ptr.add(in_g + sy * in_w * 16);
                                    let out_row = dst_ptr.add(out_g + oy * out_w * 16);
                                    for ox in 0..out_w {
                                        let sx = ox / fx;
                                        std::ptr::copy_nonoverlapping(
                                            in_row.add(sx * 16),
                                            out_row.add(ox * 16),
                                            16,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    ab.buffer
                        .sync_to_device_range(0, groups * out_ws * 16)?;
                    if timing {
                        let e = tm0.elapsed();
                        t_misc += e;
                        if verbose {
                            eprintln!("  i8 resize {name} c={} {}x{}->{}x{} took {:?}", c, in_h, in_w, out_h, out_w, e);
                        }
                    }
                }
                Step::Output {
                    src,
                    out_idx,
                    c,
                    h,
                    w,
                    q,
                    sigmoid,
                } => {
                    let tm0 = std::time::Instant::now();
                    self.sync_base(dev, src)?;
                    let t_sync_o = tm0.elapsed();
                    let raw = match src {
                        Base::Conv(i) => self.models[i].out_raw(),
                        Base::Add(i) => self.add_bufs[i].buffer.as_slice(),
                    };
                    let plane = h * w;
                    if let Some(bufs) = out_bufs.as_deref_mut() {
                        let t = bufs.get_mut(out_idx).ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "run_multi_into: output slice too short",
                            )
                        })?;
                        let dims = self.output_dims[out_idx].clone();
                        if t.dims != dims || t.data.len() != c * plane {
                            t.dims = dims;
                            t.data.resize(c * plane, 0.0);
                        }
                        output_to_f32(raw, c, h, w, q, sigmoid, &mut t.data);
                    } else {
                        let mut data: Vec<f32> = Vec::with_capacity(c * plane);
                        unsafe {
                            data.set_len(c * plane);
                        }
                        output_to_f32(raw, c, h, w, q, sigmoid, &mut data);
                        self.output_slots[out_idx] = data;
                    }
                    if timing {
                        let e = tm0.elapsed();
                        t_misc += e;
                        if verbose {
                            eprintln!(
                                "  i8 output {out_idx} c={} {}x{} sigmoid={} took {:?} (sync {:?} rest {:?})",
                                c, h, w, sigmoid, e, t_sync_o, e - t_sync_o
                            );
                        }
                    }
                }
                Step::Gap { src, c, h, w, q, name } => {
                    let tg0 = std::time::Instant::now();
                    let ts = std::time::Instant::now();
                    self.sync_base(dev, src)?;
                    if timing { t_sync += ts.elapsed(); }
                    let raw = match src {
                        Base::Conv(i) => self.models[i].out_raw(),
                        Base::Add(i) => self.add_bufs[i].buffer.as_slice(),
                    };
                    let plane = h * w;
                    let c1 = c.div_ceil(16);
                    let mut out = std::mem::take(&mut self.gap_scratch);
                    out.clear();
                    out.resize(c, 0.0);
                    let inv = q.scale / plane as f32;
                    let zp_f = q.zp as f32 * plane as f32;
                    for g in 0..c1 {
                        let lanes = (c - g * 16).min(16);
                        let base = g * plane * 16;
                        let mut sums = [0i32; 16];
                        #[cfg(target_arch = "aarch64")]
                        let used_neon = plane <= 250 && unsafe {
                            use std::arch::aarch64::*;
                            let mut al0 = vdupq_n_s16(0);
                            let mut ah0 = vdupq_n_s16(0);
                            let mut al1 = vdupq_n_s16(0);
                            let mut ah1 = vdupq_n_s16(0);
                            let mut al2 = vdupq_n_s16(0);
                            let mut ah2 = vdupq_n_s16(0);
                            let mut al3 = vdupq_n_s16(0);
                            let mut ah3 = vdupq_n_s16(0);
                            let ptr = raw.as_ptr();
                            let mut p = 0usize;
                            while p + 4 <= plane {
                                let v0 = vld1q_s8(
                                    ptr.add(base + p * 16) as *const i8);
                                let v1 = vld1q_s8(
                                    ptr.add(base + (p + 1) * 16) as *const i8);
                                let v2 = vld1q_s8(
                                    ptr.add(base + (p + 2) * 16) as *const i8);
                                let v3 = vld1q_s8(
                                    ptr.add(base + (p + 3) * 16) as *const i8);
                                al0 = vaddw_s8(al0, vget_low_s8(v0));
                                ah0 = vaddw_s8(ah0, vget_high_s8(v0));
                                al1 = vaddw_s8(al1, vget_low_s8(v1));
                                ah1 = vaddw_s8(ah1, vget_high_s8(v1));
                                al2 = vaddw_s8(al2, vget_low_s8(v2));
                                ah2 = vaddw_s8(ah2, vget_high_s8(v2));
                                al3 = vaddw_s8(al3, vget_low_s8(v3));
                                ah3 = vaddw_s8(ah3, vget_high_s8(v3));
                                p += 4;
                            }
                            while p < plane {
                                let v = vld1q_s8(
                                    ptr.add(base + p * 16) as *const i8);
                                al0 = vaddw_s8(al0, vget_low_s8(v));
                                ah0 = vaddw_s8(ah0, vget_high_s8(v));
                                p += 1;
                            }
                            let slo = vaddq_s16(
                                vaddq_s16(al0, al1),
                                vaddq_s16(al2, al3),
                            );
                            let shi = vaddq_s16(
                                vaddq_s16(ah0, ah1),
                                vaddq_s16(ah2, ah3),
                            );
                            if lanes == 16 {
                                let vz = vdupq_n_f32(zp_f);
                                let vs = vdupq_n_f32(inv);
                                let op = out.as_mut_ptr().add(g * 16);
                                let cvt = |v16: std::arch::aarch64::int16x8_t,
                                           hi: bool|
                                 -> std::arch::aarch64::float32x4_t {
                                    let v32 = if hi {
                                        vmovl_s16(vget_high_s16(v16))
                                    } else {
                                        vmovl_s16(vget_low_s16(v16))
                                    };
                                    vmulq_f32(vsubq_f32(vcvtq_f32_s32(v32), vz), vs)
                                };
                                vst1q_f32(op, cvt(slo, false));
                                vst1q_f32(op.add(4), cvt(slo, true));
                                vst1q_f32(op.add(8), cvt(shi, false));
                                vst1q_f32(op.add(12), cvt(shi, true));
                            } else {
                                let mut tmp = [0i16; 16];
                                vst1q_s16(tmp.as_mut_ptr(), slo);
                                vst1q_s16(tmp.as_mut_ptr().add(8), shi);
                                for i in 0..lanes {
                                    sums[i] = tmp[i] as i32;
                                }
                            }
                            true
                        };
                        #[cfg(not(target_arch = "aarch64"))]
                        let used_neon = false;
                        if used_neon && lanes == 16 {
                            continue;
                        }
                        if !used_neon {
                            for p in 0..plane {
                                let off = base + p * 16;
                                let atom = &raw[off..off + 16];
                                for lane in 0..16 {
                                    sums[lane] += atom[lane] as i8 as i32;
                                }
                            }
                        }
                        for lane in 0..lanes {
                            let s = sums[lane] as f32 - zp_f;
                            out[g * 16 + lane] = s * inv;
                        }
                    }
                    if debug_dump {
                        debug_compare(&name, &out);
                    }
                    if timing { t_gap += tg0.elapsed(); }
                    let old = std::mem::replace(&mut f32_buf, out);
                    self.gap_scratch = old;
                }
                Step::Fallback {
                    op,
                    inputs,
                    out,
                    c,
                    h,
                    w,
                    q: qout,
                    name,
                    orig_cpu: _,
                } => {
                    let tm0 = std::time::Instant::now();
                    let plane = h * w;
                    let groups = c.div_ceil(16);
                    let bytes = groups * plane * 16;
                    let direct_quant = cfg!(target_arch = "aarch64")
                        && matches!(
                            op.as_ref(),
                            FbOp::AvgPool { .. } | FbOp::ResizeBilinear { .. }
                        )
                        && matches!(inputs.first(), Some(FbInput::Native { .. }));
                    if direct_quant {
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            let FbInput::Native { val, .. } = &inputs[0] else {
                                unreachable!()
                            };
                            self.sync_base(dev, val.base)?;
                            let in_bytes = val.c.div_ceil(16) * val.h * val.w * 16;
                            let src_ptr: *const u8 = match val.base {
                                Base::Conv(i) => self.models[i].out_raw().as_ptr(),
                                Base::Add(i) => self.add_bufs[i].buffer.as_slice().as_ptr(),
                            };
                            let src_slice =
                                std::slice::from_raw_parts(src_ptr, in_bytes);
                            let dst_slice =
                                &mut self.add_bufs[out].buffer.as_mut_slice()[..bytes];
                            match op.as_ref() {
                                FbOp::AvgPool { kh, kw, sh, sw, pads } => {
                                    fb_avgpool_i8(
                                        src_slice, val, h, w, *kh, *kw, *sh, *sw,
                                        pads[0], pads[1], qout, dst_slice,
                                    );
                                }
                                FbOp::ResizeBilinear {
                                    out_h,
                                    out_w,
                                    half_pixel,
                                } => {
                                    fb_resize_bilinear_i8(
                                        src_slice, val, *out_h, *out_w, *half_pixel,
                                        qout, dst_slice,
                                    );
                                }
                                _ => unreachable!(),
                            }
                            self.add_bufs[out]
                                .buffer
                                .sync_to_device_range(0, bytes)?;
                        }
                    } else if let FbOp::Lut(lut) = op.as_ref() {
                        let FbInput::Native { val, .. } = &inputs[0] else {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "int8 lut fallback expects native input",
                            ));
                        };
                        self.sync_base(dev, val.base)?;
                        let src_owned: Option<Vec<u8>> = match val.base {
                            Base::Add(i) => {
                                Some(self.add_bufs[i].buffer.as_slice()[..bytes].to_vec())
                            }
                            Base::Conv(_) => None,
                        };
                        let src_ptr: *const u8 = match val.base {
                            Base::Conv(i) => self.models[i].out_raw().as_ptr(),
                            Base::Add(_) => src_owned.as_deref().unwrap().as_ptr(),
                        };
                        let dst_ptr = self.add_bufs[out].buffer.as_mut_slice().as_mut_ptr();
                        for i in 0..bytes {
                            unsafe {
                                *dst_ptr.add(i) = *lut.get_unchecked(*src_ptr.add(i) as usize);
                            }
                        }
                        self.add_bufs[out].buffer.sync_to_device_range(0, bytes)?;
                    } else {
                        let mut datas: Vec<(Vec<f32>, Vec<usize>)> =
                            Vec::with_capacity(inputs.len());
                        for inp in inputs {
                            match inp {
                                FbInput::Const { data, dims } => {
                                    datas.push((data.as_ref().clone(), dims.clone()));
                                }
                                FbInput::Native { val, dims } => {
                                    self.sync_base(dev, val.base)?;
                                    let ci = val.c;
                                    let pi = val.h * val.w;
                                    let gi = ci.div_ceil(16);
                                    let nb = gi * pi * 16;
                                    let src_owned: Option<Vec<u8>> = match val.base {
                                        Base::Add(i) => Some(
                                            self.add_bufs[i].buffer.as_slice()[..nb].to_vec(),
                                        ),
                                        Base::Conv(_) => None,
                                    };
                                    let raw: &[u8] = match val.base {
                                        Base::Conv(i) => self.models[i].out_raw(),
                                        Base::Add(_) => src_owned.as_deref().unwrap(),
                                    };
                                    let mut data = vec![0f32; ci * pi];
                                    fb_dequant_nchw(raw, ci, pi, val.q, &mut data);
                                    datas.push((data, dims.clone()));
                                }
                            }
                        }
                        let outdata: Vec<f32> = match op.as_ref() {
                            FbOp::Lut(_) => unreachable!(),
                            FbOp::Binary(bin) => {
                                let (a, ad) = &datas[0];
                                let (b, bd) = &datas[1];
                                let bop = match bin {
                                    FbBin::Add => crate::cpu_kernels::BinOp::Add,
                                    FbBin::Sub => crate::cpu_kernels::BinOp::Sub,
                                    FbBin::Mul => crate::cpu_kernels::BinOp::Mul,
                                    FbBin::Max => crate::cpu_kernels::BinOp::Max,
                                };
                                crate::cpu_kernels::binary_broadcast(bop, a, ad, b, bd)?
                            }
                            FbOp::AvgPool { kh, kw, sh, sw, pads } => {
                                let (data, dims) = &datas[0];
                                if dims.len() != 4 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "avgpool fallback expects 4D input",
                                    ));
                                }
                                crate::cpu_kernels::avgpool_f32(
                                    data, dims[1], dims[2], dims[3], h, w, *kh, *kw, *sh,
                                    *sw, pads[0], pads[1],
                                )
                            }
                            FbOp::ResizeBilinear { out_h, out_w, half_pixel } => {
                                let (data, dims) = &datas[0];
                                let n = dims.first().copied().unwrap_or(1);
                                let ci = dims.get(1).copied().unwrap_or(1);
                                let hi = dims.get(2).copied().unwrap_or(1);
                                let wi = dims.get(3).copied().unwrap_or(1);
                                crate::cpu_kernels::resize_bilinear(
                                    data, n, ci, hi, wi, *out_h, *out_w, *half_pixel,
                                )
                            }
                            FbOp::Reduce { mean, axis, .. } => {
                                let (data, dims) = &datas[0];
                                if *axis != 1 || dims.len() != 4 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "reduce fallback expects 4D axis1",
                                    ));
                                }
                                let (ci, p) = (dims[1], dims[2] * dims[3]);
                                let mut o = vec![f32::NEG_INFINITY; p];
                                if *mean {
                                    o.fill(0.0);
                                    for ch in 0..ci {
                                        for q in 0..p {
                                            o[q] += data[ch * p + q];
                                        }
                                    }
                                    for v in &mut o {
                                        *v /= ci.max(1) as f32;
                                    }
                                } else {
                                    for ch in 0..ci {
                                        for q in 0..p {
                                            let v = data[ch * p + q];
                                            if v > o[q] {
                                                o[q] = v;
                                            }
                                        }
                                    }
                                }
                                o
                            }
                            FbOp::GlobalAvgPool => {
                                let (data, dims) = &datas[0];
                                if dims.len() != 4 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "gap fallback expects 4D input",
                                    ));
                                }
                                let (ci, p) = (dims[1], dims[2] * dims[3]);
                                let mut o = vec![0f32; ci];
                                for ch in 0..ci {
                                    let mut s = 0f32;
                                    for q in 0..p {
                                        s += data[ch * p + q];
                                    }
                                    o[ch] = s / p.max(1) as f32;
                                }
                                o
                            }
                            FbOp::Conv1x1 { weight, bias } => {
                                let (data, dims) = &datas[0];
                                if dims.len() != 4 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "conv1x1 fallback expects 4D input",
                                    ));
                                }
                                let (in_c, hi, wi) = (dims[1], dims[2], dims[3]);
                                let pixels = hi * wi;
                                let out_c = c;
                                if w != wi || h != hi || weight.len() < out_c * in_c {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "conv1x1 fallback shape mismatch",
                                    ));
                                }
                                let mut o = vec![0f32; out_c * pixels];
                                crate::cpu_kernels::matmul_f32_add(
                                    &weight[..out_c * in_c],
                                    data,
                                    &mut o,
                                    out_c,
                                    in_c,
                                    pixels,
                                );
                                for oc in 0..out_c {
                                    if let Some(&bv) = bias.get(oc) {
                                        let row = &mut o[oc * pixels..(oc + 1) * pixels];
                                        for v in row {
                                            *v += bv;
                                        }
                                    }
                                }
                                o
                            }
                            FbOp::ConvCached { idx } => {
                                let (data, dims) = &datas[0];
                                if dims.len() != 4 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "cached conv fallback expects 4D input",
                                    ));
                                }
                                let cache = &mut self.fb_convs[*idx];
                                cache.run(dev, data)?
                            }
                            FbOp::ConvF16 { shape, weight, bias } => {
                                let (data, dims) = &datas[0];
                                if dims.len() != 4 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "convf16 fallback expects 4D input",
                                    ));
                                }
                                let in16: Vec<u16> = data
                                    .iter()
                                    .map(|&v| crate::half::from_f32(v))
                                    .collect();
                                let mut part =
                                    crate::ops::conv::conv2d_f16(dev, *shape, &in16, weight)?;
                                let out_c = shape.out_c;
                                if !bias.is_empty() && out_c > 0 {
                                    let atoms = part.len() / out_c;
                                    for oc in 0..out_c {
                                        if let Some(&bv) = bias.get(oc) {
                                            let row = &mut part[oc * atoms..(oc + 1) * atoms];
                                            for v in row {
                                                *v += bv;
                                            }
                                        }
                                    }
                                }
                                part
                            }
                            FbOp::Concat { axis } => {
                                if *axis != 1 {
                                    return Err(io::Error::new(
                                        io::ErrorKind::InvalidInput,
                                        "concat fallback expects axis1",
                                    ));
                                }
                                let mut o = Vec::new();
                                for (data, _) in &datas {
                                    o.extend_from_slice(data);
                                }
                                o
                            }
                        };
                        if outdata.len() < c * plane {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "int8 fallback output length mismatch",
                            ));
                        }
                        if std::env::var("RSRCNN_FB_DEBUG").is_ok() {
                            let mn = outdata.iter().cloned().fold(f32::INFINITY, f32::min);
                            let mx = outdata.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let dims_s: Vec<_> =
                                datas.iter().map(|d| d.1.clone()).collect();
                            eprintln!(
                                "fb {name}: in={dims_s:?} out=[{mn:.4},{mx:.4}] q=({:.6},{})",
                                qout.scale, qout.zp
                            );
                        }
                        let ab = &mut self.add_bufs[out];
                        let dst = ab.buffer.as_mut_slice();
                        if dst.len() < bytes {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "int8 fallback buffer too small",
                            ));
                        }
                        fb_encode_nchw(&outdata, c, plane, qout, dst);
                        ab.buffer.sync_to_device_range(0, bytes)?;
                    }
                    if timing {
                        let e = tm0.elapsed();
                        t_misc += e;
                        if verbose {
                            eprintln!("  i8 fallback {name}: {e:?}");
                        }
                    }
                    if debug_dump {
                        let ab = &self.add_bufs[out];
                        let raw = ab.buffer.as_slice();
                        let mut vf = vec![0f32; c * plane];
                        fb_dequant_nchw(raw, c, plane, qout, &mut vf);
                        debug_compare(&name, &vf);
                    }
                }
                Step::F32Pass => {}
                Step::GemmI8 {
                    model,
                    k,
                    n,
                    alpha,
                } => {
                    let tg0 = std::time::Instant::now();
                    if f32_buf.len() != k {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "int8 plan gemv input {} != k {}",
                                f32_buf.len(),
                                k
                            ),
                        ));
                    }
                    let m = &mut self.gemm_i8[model];
                    m.fill_gemv_f32(&f32_buf)?;
                    if self.batch && !sync_each && !debug_dump {
                        crate::ops::ensure_family(dev, crate::ops::FAMILY_CNA)?;
                        let mut sub = m.make_submit(true);
                        dev.submit_batch(std::slice::from_mut(&mut sub), 6000)?;
                        m.sync_out_cache()?;
                    } else {
                        m.submit_with_sync(dev, true)?;
                    }
                    let mut out = m.read_gemv_dequant(n);
                    if alpha != 1.0 {
                        for v in out.iter_mut() {
                            *v *= alpha;
                        }
                    }
                    if timing {
                        t_gemm += tg0.elapsed();
                    }
                    self.gap_scratch = std::mem::replace(&mut f32_buf, out);
                }
                Step::Gemm {
                    model,
                    k,
                    n,
                    bias,
                    alpha,
                    beta,
                } => {
                    let tg0 = std::time::Instant::now();
                    if f32_buf.len() != k {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("int8 plan gemm input {} != k {}", f32_buf.len(), k),
                        ));
                    }
                    let a16: Vec<u16> = f32_buf.iter().map(|&x| half::from_f32(x)).collect();
                    let mut out = self.gemms[model].run(dev, &a16)?;
                    for (o, v) in out.iter_mut().enumerate() {
                        let mut y = *v * alpha;
                        if let Some(b) = &bias {
                            y += beta * b[o];
                        }
                        *v = y;
                    }
                    let _ = n;
                    if timing { t_gemm += tg0.elapsed(); }
                    self.gap_scratch = std::mem::replace(&mut f32_buf, out);
                }
            }
            si += 1;
        }
        if timing {
            eprintln!(
                "int8: models={} tasks={} fill={:?} submit={:?} sync={:?} add={:?} misc={:?} gap={:?} gemm={:?} wall={:?}",
                self.models.len(),
                n_tasks_total,
                t_fill,
                t_submit,
                t_sync,
                t_add,
                t_misc,
                t_gap,
                t_gemm,
                t_all.elapsed()
            );
        }
        if let Some(bufs) = out_bufs {
            if self.single_f32
                && let Some(t) = bufs.get_mut(0) {
                    t.dims = self.output_dims[0].clone();
                    t.data = f32_buf;
                }
            return Ok(Vec::new());
        }
        if self.single_f32 {
            Ok(vec![Tensor {
                dims: self.output_dims[0].clone(),
                data: f32_buf,
            }])
        } else {
            let mut outs = Vec::with_capacity(self.output_dims.len());
            for (i, slot) in self.output_slots.iter_mut().enumerate() {
                let data = std::mem::take(slot);
                outs.push(Tensor {
                    dims: self.output_dims[i].clone(),
                    data,
                });
            }
            Ok(outs)
        }
    }
}
