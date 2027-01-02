//! Fast executor: a compiled plan with persistent `ConvModel`s (prepacked
//! weights, prebuilt register programs, persistent device buffers) and a
//! native fp16 inter-layer layout (`[c1][ws][8]`), avoiding per-layer f32
//! round-trips.
//!
//! Built lazily on first use for graphs that fit the supported template
//! (single input, Conv/Clip/Add/GlobalAveragePool/Reshape/Gemm chains);
//! anything else falls back to the generic executor in `program.rs`.

use std::io;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::half::{from_f32, to_f32};
use crate::ioctl::{RKNPU_MEM_CACHEABLE, RKNPU_MEM_IOMMU, RKNPU_MEM_NON_CONTIGUOUS};
use crate::ops::conv::{
    build_merged_pair, conv_output_layout, direct_input_c1, ConvModel, Conv2dShape, DirectInput,
    DpuAdd, MergedConvPair,
};
use crate::ops::gemm::GemmModel;
use crate::ops::eltwise::EltwiseOp;
use crate::program::{LayerOp, Program, Tensor};

#[derive(Debug, Clone, Copy)]
struct Clamp {
    lo: f32,
    hi: f32,
}

fn combine_clamp(a: Option<Clamp>, lo: f32, hi: f32) -> Option<Clamp> {
    Some(match a {
        None => Clamp { lo, hi },
        Some(c) => Clamp {
            lo: c.lo.max(lo),
            hi: c.hi.min(hi),
        },
    })
}

/// Reference to a native fp16 activation buffer plus pending transforms.
#[derive(Clone, Copy)]
enum NativeRef {
    Conv(usize),
    Add(usize),
}

#[derive(Clone, Copy)]
struct SrcRef {
    base: NativeRef,
    bias: Option<usize>, // index into FastPlan::biases
    clamp: Option<Clamp>,
}

impl SrcRef {
    fn clamp_with(self, lo: f32, hi: f32) -> SrcRef {
        SrcRef {
            clamp: combine_clamp(self.clamp, lo, hi),
            ..self
        }
    }
}

#[derive(Clone, Copy)]
enum Val {
    Native(SrcRef),
    F32 { len: usize, rank: usize },
}

#[derive(Clone, Copy)]
struct AddStep {
    a: SrcRef,
    b: SrcRef,
    out: usize,
    len: usize,
}

enum Step {
    Conv {
        model: usize,
        input: Option<SrcRef>, // None => graph input f32 (or direct input)
        direct: bool,          // input read straight from the producer's output
        source_model: Option<usize>,
        merged: Option<usize>, // harness with a following depthwise conv
        skip: bool,            // consumed by a previous merged pair
        is_reshape_noop: bool,
    },
    Add(usize),
    Gap {
        src: SrcRef,
        out_c: usize,
        h: usize,
        w: usize,
        out_ws: usize,
        out_c1: usize,
    },
    Gemm {
        model: usize,
        k: usize,
        n: usize,
        bias: Option<Vec<f32>>,
        alpha: f32,
        beta: f32,
    },
    F32Pass,
}

pub enum FastCache {
    Unbuilt,
    Unavailable,
    Ready(FastPlan),
    ReadyI8(Box<crate::int8_plan::Int8Plan>),
}

impl std::fmt::Debug for FastCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FastCache::Unbuilt => write!(f, "Unbuilt"),
            FastCache::Unavailable => write!(f, "Unavailable"),
            FastCache::Ready(p) => write!(f, "Ready({p:?})"),
            FastCache::ReadyI8(p) => write!(f, "ReadyI8(models={})", p.model_count()),
        }
    }
}

pub struct FastPlan {
    models: Vec<ConvModel>,
    infos: Vec<ConvInfo>,
    biases: Vec<Vec<f32>>,
    adds: Vec<AddStep>,
    add_infos: Vec<ConvInfo>,
    add_bufs: Vec<Buffer>,
    sync_needed: Vec<bool>,
    merged: Vec<MergedConvPair>,
    gemms: Vec<GemmModel>,
    steps: Vec<Step>,
    input_dims: Vec<usize>,
    output_dims: Vec<usize>,
    output_kind: OutKind,
}

#[derive(Clone, Copy)]
enum OutKind {
    Native(SrcRef),
    F32,
}

impl std::fmt::Debug for FastPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastPlan")
            .field("models", &self.models.len())
            .field("steps", &self.steps.len())
            .finish()
    }
}

#[derive(Clone, Copy)]
struct ConvInfo {
    c: usize,
    h: usize,
    w: usize,
    out_c1: usize,
    out_ws: usize,
}

fn native_len(info: &ConvInfo) -> usize {
    info.out_c1 * info.out_ws * 8
}


#[cfg(target_arch = "aarch64")]
#[inline(always)]
/// dst[i] = f16( clamp(f32(a[i]) + biasA, clampA) + clamp(f32(b[i]) + biasB, clampB) )
/// for 8-lane groups (len multiple of 8).
unsafe fn add_u16_row(
    a: &[u16],
    b: &[u16],
    dst: &mut [u16],
    bias_a: [f32; 8],
    bias_b: [f32; 8],
    clamp_a: (f32, f32),
    clamp_b: (f32, f32),
) {
    unsafe {
    use std::arch::aarch64::{float32x4_t, uint64x2_t};
    let alo: float32x4_t = std::mem::transmute([bias_a[0], bias_a[1], bias_a[2], bias_a[3]]);
    let ahi: float32x4_t = std::mem::transmute([bias_a[4], bias_a[5], bias_a[6], bias_a[7]]);
    let blo: float32x4_t = std::mem::transmute([bias_b[0], bias_b[1], bias_b[2], bias_b[3]]);
    let bhi: float32x4_t = std::mem::transmute([bias_b[4], bias_b[5], bias_b[6], bias_b[7]]);
    let calo: float32x4_t = std::mem::transmute([clamp_a.0; 4]);
    let cahi: float32x4_t = std::mem::transmute([clamp_a.1; 4]);
    let cblo: float32x4_t = std::mem::transmute([clamp_b.0; 4]);
    let cbhi: float32x4_t = std::mem::transmute([clamp_b.1; 4]);
    let n = a.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let ra = std::ptr::read_unaligned(a.as_ptr().add(i) as *const uint64x2_t);
        let rb = std::ptr::read_unaligned(b.as_ptr().add(i) as *const uint64x2_t);
        let out: uint64x2_t;
        std::arch::asm!(
            "fcvtl {a0:v}.4s, {ra:v}.4h",
            "fcvtl2 {a1:v}.4s, {ra:v}.8h",
            "fcvtl {b0:v}.4s, {rb:v}.4h",
            "fcvtl2 {b1:v}.4s, {rb:v}.8h",
            "fadd {a0:v}.4s, {a0:v}.4s, {alo:v}.4s",
            "fadd {a1:v}.4s, {a1:v}.4s, {ahi:v}.4s",
            "fadd {b0:v}.4s, {b0:v}.4s, {blo:v}.4s",
            "fadd {b1:v}.4s, {b1:v}.4s, {bhi:v}.4s",
            "fmax {a0:v}.4s, {a0:v}.4s, {calo:v}.4s",
            "fmax {a1:v}.4s, {a1:v}.4s, {calo:v}.4s",
            "fmin {a0:v}.4s, {a0:v}.4s, {cahi:v}.4s",
            "fmin {a1:v}.4s, {a1:v}.4s, {cahi:v}.4s",
            "fmax {b0:v}.4s, {b0:v}.4s, {cblo:v}.4s",
            "fmax {b1:v}.4s, {b1:v}.4s, {cblo:v}.4s",
            "fmin {b0:v}.4s, {b0:v}.4s, {cbhi:v}.4s",
            "fmin {b1:v}.4s, {b1:v}.4s, {cbhi:v}.4s",
            "fadd {a0:v}.4s, {a0:v}.4s, {b0:v}.4s",
            "fadd {a1:v}.4s, {a1:v}.4s, {b1:v}.4s",
            "fcvtn {o:v}.4h, {a0:v}.4s",
            "fcvtn2 {o:v}.8h, {a1:v}.4s",
            ra = in(vreg) ra,
            rb = in(vreg) rb,
            alo = in(vreg) alo,
            ahi = in(vreg) ahi,
            blo = in(vreg) blo,
            bhi = in(vreg) bhi,
            calo = in(vreg) calo,
            cahi = in(vreg) cahi,
            cblo = in(vreg) cblo,
            cbhi = in(vreg) cbhi,
            a0 = out(vreg) _,
            a1 = out(vreg) _,
            b0 = out(vreg) _,
            b1 = out(vreg) _,
            o = out(vreg) out,
        );
        std::ptr::write_unaligned(dst.as_mut_ptr().add(i) as *mut uint64x2_t, out);
        i += 8;
    }
    }}

/// Plain fp16 vector add (no bias/clamp): `dst = a + b` in place, 32 lanes per
/// iteration via four independent 8h adds for latency hiding.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_u16_plain_h(a: &[u16], b: &[u16], dst: &mut [u16]) {
    unsafe {
    use std::arch::aarch64::uint64x2_t;
    let n = a.len().min(b.len()).min(dst.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = std::ptr::read_unaligned(ap.add(i) as *const uint64x2_t);
        let a1 = std::ptr::read_unaligned(ap.add(i + 8) as *const uint64x2_t);
        let a2 = std::ptr::read_unaligned(ap.add(i + 16) as *const uint64x2_t);
        let a3 = std::ptr::read_unaligned(ap.add(i + 24) as *const uint64x2_t);
        let b0 = std::ptr::read_unaligned(bp.add(i) as *const uint64x2_t);
        let b1 = std::ptr::read_unaligned(bp.add(i + 8) as *const uint64x2_t);
        let b2 = std::ptr::read_unaligned(bp.add(i + 16) as *const uint64x2_t);
        let b3 = std::ptr::read_unaligned(bp.add(i + 24) as *const uint64x2_t);
        let r0: uint64x2_t;
        let r1: uint64x2_t;
        let r2: uint64x2_t;
        let r3: uint64x2_t;
        std::arch::asm!(
            ".arch_extension fp16",
            "fadd {r0:v}.8h, {a0:v}.8h, {b0:v}.8h",
            "fadd {r1:v}.8h, {a1:v}.8h, {b1:v}.8h",
            "fadd {r2:v}.8h, {a2:v}.8h, {b2:v}.8h",
            "fadd {r3:v}.8h, {a3:v}.8h, {b3:v}.8h",
            a0 = in(vreg) a0,
            a1 = in(vreg) a1,
            a2 = in(vreg) a2,
            a3 = in(vreg) a3,
            b0 = in(vreg) b0,
            b1 = in(vreg) b1,
            b2 = in(vreg) b2,
            b3 = in(vreg) b3,
            r0 = out(vreg) r0,
            r1 = out(vreg) r1,
            r2 = out(vreg) r2,
            r3 = out(vreg) r3,
        );
        std::ptr::write_unaligned(dp.add(i) as *mut uint64x2_t, r0);
        std::ptr::write_unaligned(dp.add(i + 8) as *mut uint64x2_t, r1);
        std::ptr::write_unaligned(dp.add(i + 16) as *mut uint64x2_t, r2);
        std::ptr::write_unaligned(dp.add(i + 24) as *mut uint64x2_t, r3);
        i += 32;
    }
    while i + 8 <= n {
        let ra = std::ptr::read_unaligned(ap.add(i) as *const uint64x2_t);
        let rb = std::ptr::read_unaligned(bp.add(i) as *const uint64x2_t);
        let ro: uint64x2_t;
        std::arch::asm!(
            ".arch_extension fp16",
            "fadd {r:v}.8h, {a:v}.8h, {b:v}.8h",
            a = in(vreg) ra,
            b = in(vreg) rb,
            r = out(vreg) ro,
        );
        std::ptr::write_unaligned(dp.add(i) as *mut uint64x2_t, ro);
        i += 8;
    }
    while i < n {
        *dp.add(i) = from_f32(to_f32(*ap.add(i)) + to_f32(*bp.add(i)));
        i += 1;
    }
    }}

/// dst[i] = f16( clamp(f16(a[i]) + biasA, clampA) + clamp(f16(b[i]) + biasB, clampB) )
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_u16_row_h(
    a: &[u16],
    b: &[u16],
    dst: &mut [u16],
    bias_a: [u16; 8],
    bias_b: [u16; 8],
    ca: (u16, u16),
    cb: (u16, u16),
) {
    unsafe {
    use std::arch::aarch64::uint64x2_t;
    let ba: uint64x2_t = std::mem::transmute(bias_a);
    let bb: uint64x2_t = std::mem::transmute(bias_b);
    let calo: uint64x2_t = std::mem::transmute([ca.0; 8]);
    let cahi: uint64x2_t = std::mem::transmute([ca.1; 8]);
    let cblo: uint64x2_t = std::mem::transmute([cb.0; 8]);
    let cbhi: uint64x2_t = std::mem::transmute([cb.1; 8]);
    let n = a.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let ra = std::ptr::read_unaligned(a.as_ptr().add(i) as *const uint64x2_t);
        let rb = std::ptr::read_unaligned(b.as_ptr().add(i) as *const uint64x2_t);
        let aout: uint64x2_t;
        let bout: uint64x2_t;
        std::arch::asm!(
            ".arch_extension fp16",
            "fadd {a:v}.8h, {a:v}.8h, {ba:v}.8h",
            "fadd {b:v}.8h, {b:v}.8h, {bb:v}.8h",
            "fmax {a:v}.8h, {a:v}.8h, {calo:v}.8h",
            "fmin {a:v}.8h, {a:v}.8h, {cahi:v}.8h",
            "fmax {b:v}.8h, {b:v}.8h, {cblo:v}.8h",
            "fmin {b:v}.8h, {b:v}.8h, {cbhi:v}.8h",
            "fadd {a:v}.8h, {a:v}.8h, {b:v}.8h",
            a = inout(vreg) ra => aout,
            b = inout(vreg) rb => bout,
            ba = in(vreg) ba,
            bb = in(vreg) bb,
            calo = in(vreg) calo,
            cahi = in(vreg) cahi,
            cblo = in(vreg) cblo,
            cbhi = in(vreg) cbhi,
        );
        std::ptr::write_unaligned(dst.as_mut_ptr().add(i) as *mut uint64x2_t, aout);
        let _ = bout;
        i += 8;
    }
    }}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
/// Sum `plane` atoms of 8 fp16 lanes (stride 8) into 8 f32 sums.
unsafe fn gap_sum8_neon(block: &[u16], plane: usize) -> [f32; 8] {
    unsafe {
    use std::arch::aarch64::{float32x4_t, uint64x2_t};
    let mut lo: float32x4_t = std::mem::zeroed();
    let mut hi: float32x4_t = std::mem::zeroed();
    for a in 0..plane {
        let raw = std::ptr::read_unaligned(block.as_ptr().add(a * 8) as *const uint64x2_t);
        std::arch::asm!(
            ".arch_extension fp16",
            "fcvtl {fl:v}.4s, {hv:v}.4h",
            "fcvtl2 {fh:v}.4s, {hv:v}.8h",
            "fadd {lo:v}.4s, {lo:v}.4s, {fl:v}.4s",
            "fadd {hi:v}.4s, {hi:v}.4s, {fh:v}.4s",
            hv = in(vreg) raw,
            fl = out(vreg) _,
            fh = out(vreg) _,
            lo = inout(vreg) lo => lo,
            hi = inout(vreg) hi => hi,
        );
    }
    let l: [f32; 4] = std::mem::transmute(lo);
    let h: [f32; 4] = std::mem::transmute(hi);
    [l[0], l[1], l[2], l[3], h[0], h[1], h[2], h[3]]
    }}

impl FastPlan {
    pub fn build(prog: &Program, dev: &Device) -> Option<FastPlan> {
        if dev.is_rk356x() {
            // FastPlan encodes RK3588-only register programs (C2=8 atoms,
            // 12 CBUF banks, 3-core task split).  RK356x uses the generic
            // layer runner, which dispatches to the RK356x op backends.
            return None;
        }
        if prog.inputs.len() != 1 {
            return None;
        }
        if prog.input_dims.len() != 4 || prog.input_dims[0] != 1 {
            return None;
        }
        let mut models: Vec<ConvModel> = Vec::new();
        let mut infos: Vec<ConvInfo> = Vec::new();
        let mut biases: Vec<Vec<f32>> = Vec::new();
        let mut adds: Vec<AddStep> = Vec::new();
        let mut add_infos: Vec<ConvInfo> = Vec::new();
        let mut add_bufs: Vec<Buffer> = Vec::new();
        let mut sync_needed: Vec<bool> = Vec::new();
        let mut steps: Vec<Step> = Vec::new();
        let mut gemms: Vec<GemmModel> = Vec::new();
        let mut vals: std::collections::HashMap<String, Val> = std::collections::HashMap::new();
        let mut f32_len = 0usize; // length of the last F32 value (linear graphs)
        let input_name = prog.input_name.clone();
        vals.insert(
            input_name.clone(),
            Val::F32 {
                len: prog.input_dims.iter().product(),
                rank: prog.input_dims.len(),
            },
        );

        let mark_cpu_read = |sync_needed: &mut Vec<bool>, src: SrcRef| {
            if let NativeRef::Conv(i) = src.base {
                sync_needed[i] = true;
            }
        };
        let src_info = |src: &SrcRef, infos: &Vec<ConvInfo>, add_infos: &Vec<ConvInfo>| -> ConvInfo {
            let i = match src.base {
                NativeRef::Conv(i) => infos[i].clone(),
                NativeRef::Add(i) => add_infos[i].clone(),
            };
            i
        };

        let mut fused_clips: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut fused_add_src: std::collections::HashMap<usize, String> =
            std::collections::HashMap::new();
        for (li, layer) in prog.layers.iter().enumerate() {
            let out = layer.output.clone();
            if fused_clips.contains(&li) {
                // Clip already executed in hardware by the producing conv's DPU.
                if let Some(v) = vals.get(&layer.inputs[0]).cloned() {
                    vals.insert(out, v);
                    continue;
                }
                return None;
            }
            if let Some(src_name) = fused_add_src.get(&li).cloned() {
                // Residual Add already fused into the preceding conv's DPU EW.
                if let Some(v) = vals.get(&src_name).cloned() {
                    vals.insert(out, v);
                    continue;
                }
                return None;
            }
            match &layer.op {
                LayerOp::Conv { shape, weight, bias } => {
                    let in_name = &layer.inputs[0];
                    let (input_src, dims_ok) = match vals.get(in_name) {
                        Some(Val::Native(s)) => {
                            let info = src_info(s, &infos, &add_infos);
                            (
                                Some(*s),
                                (info.c, info.h, info.w)
                                    == (shape.in_c, shape.in_h, shape.in_w),
                            )
                        }
                        Some(Val::F32 { .. }) => {
                            (None, in_name == &input_name)
                        }
                        None => return None,
                    };
                    if !dims_ok {
                        return None;
                    }
                    // DPU epilogue fusion: if this conv has a bias, apply it in the
                    // BS ALU (f32 bias read by the DPU RDMA) and, when a Clip(0, max)
                    // follows, also fuse that clamp via BN ReLU+RELUX.
                    let mut fused_clip: Option<usize> = None;
                    let mut relux: Option<f32> = prog.conv_relux.get(&out).copied();
                    let prefused_relux = relux.is_some();
                    let mut next_clip_unfusible = false;
                    match prog.layers.get(li + 1) {
                        Some(next) => match &next.op {
                            LayerOp::Clip { min, max } if *min == 0.0 && max.is_finite() => {
                                relux = Some(*max);
                                fused_clip = Some(li + 1);
                            }
                            LayerOp::Clip { .. } => next_clip_unfusible = true,
                            _ => {}
                        },
                        None => {}
                    }
                    // Fuse a following Clip(0, max) into the DPU (clamp-only
                    // if the conv has no bias), or fuse just the bias when
                    // there is no Clip. Clips with other ranges stay on CPU.
                    let do_fuse = if next_clip_unfusible {
                        false
                    } else {
                        bias.is_some() || fused_clip.is_some() || prefused_relux
                    };
                    // Fuse a following residual Add into the DPU EW stage when
                    // no activation/clamp sits between the conv and the Add and
                    // the other Add operand has the same native layout. The EW
                    // writes the sum over the conv's own output buffer, so only
                    // fuse when the conv result has no other consumer (besides
                    // this Add). On by default; RSRCNN_EW_ADD=0 restores the CPU
                    // add path.
                    let mut fused_add: Option<DpuAdd> = None;
                    let mut fused_add_layer: Option<usize> = None;
                    let ew_add_enabled =
                        std::env::var("RSRCNN_EW_ADD").as_deref() != Ok("0");
                    let out_shared = prog
                        .layers
                        .iter()
                        .enumerate()
                        .any(|(k, l)| k != li + 1 && l.inputs.iter().any(|n| n == &out));
                    if ew_add_enabled
                        && !shape.is_depthwise()
                        && !out_shared
                        && relux.is_none()
                        && !next_clip_unfusible
                    {
                        if let Some(next) = prog.layers.get(li + 1) {
                            if let LayerOp::Eltwise { op } = &next.op {
                                if matches!(op, EltwiseOp::Add) && next.inputs.len() == 2 {
                                    let other = if next.inputs[0] == out {
                                        Some(&next.inputs[1])
                                    } else if next.inputs[1] == out {
                                        Some(&next.inputs[0])
                                    } else {
                                        None
                                    };
                                    if let Some(rn) = other {
                                        if rn != &out {
                                            if let Some(Val::Native(sr)) = vals.get(rn) {
                                                if sr.bias.is_none() && sr.clamp.is_none() {
                                                    let info = src_info(sr, &infos, &add_infos);
                                                    let (oh, ow, c1, ws) = conv_output_layout(shape);
                                                    if info.c == shape.out_c
                                                        && info.h == oh
                                                        && info.w == ow
                                                        && info.out_c1 == c1
                                                        && info.out_ws == ws
                                                    {
                                                        let dma = match sr.base {
                                                            NativeRef::Conv(k) => models[k].out_dma(),
                                                            NativeRef::Add(k) => add_bufs[k].dma_addr(),
                                                        };
                                                        fused_add = Some(DpuAdd {
                                                            dma,
                                                            plane_stride_atoms: ws,
                                                        });
                                                        fused_add_layer = Some(li + 1);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Zero-copy: read the input straight from the producer
                    // conv's native fp16 output layout (CNA hardware padding
                    // handles spatial convs when needed).
                    let mut direct: Option<DirectInput> = None;
                    if let Some(sr) = input_src {
                        if sr.bias.is_none() && sr.clamp.is_none() {
                            if let Some(c1) = direct_input_c1(shape) {
                                let src_layout = match sr.base {
                                    NativeRef::Conv(a_idx) => {
                                        let a = &models[a_idx];
                                        Some((
                                            a.out_dma(),
                                            a.out_ws(),
                                            a.out_c1_alloc(),
                                            a.out_h,
                                            a.out_w,
                                        ))
                                    }
                                    NativeRef::Add(a_idx) => {
                                        let info = &add_infos[a_idx];
                                        Some((
                                            add_bufs[a_idx].dma_addr(),
                                            info.out_ws,
                                            info.out_c1 + 2,
                                            info.h,
                                            info.w,
                                        ))
                                    }
                                };
                                if let Some((dma, ws, alloc_c1, h, w)) = src_layout {
                                    if c1 <= alloc_c1 && shape.in_w == w && shape.in_h == h {
                                        direct = Some(DirectInput {
                                            dma,
                                            plane_stride_atoms: ws,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    let model = if do_fuse || fused_add.is_some() {
                        if do_fuse {
                            if let Some(ci) = fused_clip {
                                fused_clips.insert(ci);
                            }
                        }
                        if let Some(ai) = fused_add_layer {
                            fused_add_src.insert(ai, out.clone());
                        }
                        ConvModel::new_fused_direct_add(
                            dev,
                            *shape,
                            weight,
                            bias.as_deref(),
                            relux,
                            direct,
                            fused_add,
                        )
                        .ok()?
                    } else {
                        ConvModel::new(dev, *shape, weight).ok()?
                    };
                    let model_idx = models.len();
                    let out_h = model.out_h;
                    let out_w = model.out_w;
                    let out_c = model.out_c;
                    let info = ConvInfo {
                        c: out_c,
                        h: out_h,
                        w: out_w,
                        out_c1: model.out_c1,
                        out_ws: model.out_ws,
                    };
                    let _ = &info;
                    if !model.hw_out_fp16 {
                        // fp32 conv outputs are not supported in the native path
                        return None;
                    }
                    models.push(model);
                    infos.push(info);
                    sync_needed.push(false);
                    let bias_idx = if do_fuse {
                        None
                    } else {
                        match bias {
                            Some(b) => {
                                biases.push(b.clone());
                                Some(biases.len() - 1)
                            }
                            None => None,
                        }
                    };
                    if direct.is_none() {
                        if let Some(sr) = input_src {
                            mark_cpu_read(&mut sync_needed, sr);
                        }
                    }
                    let source_model = match input_src {
                        Some(sr) => match sr.base {
                            NativeRef::Conv(k) => Some(k),
                            _ => None,
                        },
                        None => None,
                    };
                    steps.push(Step::Conv {
                        model: model_idx,
                        input: if direct.is_some() { None } else { input_src },
                        direct: direct.is_some(),
                        source_model,
                        merged: None,
                        skip: false,
                        is_reshape_noop: false,
                    });
                    vals.insert(
                        out,
                        Val::Native(SrcRef {
                            base: NativeRef::Conv(model_idx),
                            bias: bias_idx,
                            clamp: None,
                        }),
                    );
                    let _ = (&input_src, dims_ok);
                    let _ = zeros_guard();
                }
                LayerOp::Clip { min, max } => {
                    match vals.get(&layer.inputs[0]).cloned() {
                        Some(Val::Native(s)) => {
                            let s2 = if min.is_finite() && max.is_finite() {
                                s.clamp_with(*min, *max)
                            } else if min.is_finite() {
                                s.clamp_with(*min, f32::INFINITY)
                            } else {
                                s.clamp_with(f32::NEG_INFINITY, *max)
                            };
                            vals.insert(out, Val::Native(s2));
                        }
                        Some(Val::F32 { .. }) => {
                            // fold into a pending clamp is not tracked for F32; bail
                            return None;
                        }
                        None => return None,
                    }
                }
                LayerOp::Eltwise { op } => {
                    if !matches!(op, EltwiseOp::Add) {
                        return None;
                    }
                    let a = match vals.get(&layer.inputs[0]) {
                        Some(Val::Native(s)) => *s,
                        _ => return None,
                    };
                    let b = match vals.get(&layer.inputs[1]) {
                        Some(Val::Native(s)) => *s,
                        _ => return None,
                    };
                    let ia = src_info(&a, &infos, &add_infos);
                    let ib = src_info(&b, &infos, &add_infos);
                    if (ia.c, ia.h, ia.w) != (ib.c, ib.h, ib.w)
                        || (ia.out_c1, ia.out_ws) != (ib.out_c1, ib.out_ws)
                    {
                        return None;
                    }
                    mark_cpu_read(&mut sync_needed, a);
                    mark_cpu_read(&mut sync_needed, b);
                    let out_idx = adds.len();
                    let len = native_len(&ia);
                    adds.push(AddStep { a, b, out: out_idx, len });
                    // Device buffer + 2 zero spare planes so a following
                    // pointwise conv can read the Add result directly.
                    let data_flags = RKNPU_MEM_NON_CONTIGUOUS
                        | RKNPU_MEM_CACHEABLE
                        | RKNPU_MEM_IOMMU;
                    let mut abuf = dev.alloc((ia.out_c1 + 2) * ia.out_ws * 8 * 2, data_flags).ok()?;
                    for by in abuf.as_mut_slice().iter_mut() {
                        *by = 0;
                    }
                    abuf.sync_to_device().ok()?;
                    add_bufs.push(abuf);
                    add_infos.push(ia.clone());
                    steps.push(Step::Add(out_idx));
                    vals.insert(
                        out,
                        Val::Native(SrcRef {
                            base: NativeRef::Add(out_idx),
                            bias: None,
                            clamp: None,
                        }),
                    );
                }
                LayerOp::GlobalAveragePool => {
                    let (src, info) = match vals.get(&layer.inputs[0]) {
                        Some(Val::Native(s)) => (*s, src_info(s, &infos, &add_infos)),
                        _ => return None,
                    };
                    mark_cpu_read(&mut sync_needed, src);
                    steps.push(Step::Gap {
                        src,
                        out_c: info.c,
                        h: info.h,
                        w: info.w,
                        out_ws: info.out_ws,
                        out_c1: info.out_c1,
                    });
                    f32_len = info.c;
                    vals.insert(
                        out,
                        Val::F32 {
                            len: info.c,
                            rank: 4,
                        },
                    );
                }
                LayerOp::Reshape { dims } => {
                    if !matches!(vals.get(&layer.inputs[0]), Some(Val::F32 { .. })) {
                        return None;
                    }
                    let len: usize = dims.iter().product();
                    steps.push(Step::F32Pass);
                    f32_len = len;
                    vals.insert(
                        out,
                        Val::F32 {
                            len,
                            rank: dims.len(),
                        },
                    );
                }
                LayerOp::Gemm {
                    k,
                    n,
                    weight_t,
                    bias,
                    alpha,
                    beta,
                } => {
                    if !matches!(vals.get(&layer.inputs[0]), Some(Val::F32 { .. })) {
                        return None;
                    }
                    if f32_len != *k && f32_len != 0 {
                        // allow reshape mismatch? check via shapes map
                    }
                    let gm = GemmModel::new(dev, *n, *k, weight_t).ok()?;
                    gemms.push(gm);
                    steps.push(Step::Gemm {
                        model: gemms.len() - 1,
                        k: *k,
                        n: *n,
                        bias: bias.clone(),
                        alpha: *alpha,
                        beta: *beta,
                    });
                    f32_len = *n;
                    vals.insert(
                        out,
                        Val::F32 {
                            len: *n,
                            rank: 2,
                        },
                    );
                }
                LayerOp::Cpu { kind } => match kind {
                    crate::program::CpuOp::Identity => {
                        let v = vals.get(&layer.inputs[0]).cloned()?;
                        steps.push(Step::F32Pass);
                        vals.insert(out, v);
                    }
                    _ => return None,
                },
                _ => return None,
            }
        }

        let out_val = vals.get(&prog.output_name)?;
        let (output_kind, output_dims) = match out_val {
            Val::Native(s) => {
                mark_cpu_read(&mut sync_needed, *s);
                (OutKind::Native(*s), vec![1, 0, 0, 0])
            }
            Val::F32 { .. } => (OutKind::F32, prog.output_dims.clone()),
        };
        // Merge adjacent (1x1 expand conv -> depthwise conv) pairs into one
        // 3-core submit when channel blocks align 1:1 and divide by 3.
        let mut merged: Vec<MergedConvPair> = Vec::new();
        let mut si = 0usize;
        while si + 1 < steps.len() {
            let (e_model, e_direct, e_skip, e_merged, d_model, d_direct, d_skip, d_src) =
                match (&steps[si], &steps[si + 1]) {
                    (
                        Step::Conv {
                            model: em,
                            direct: ed,
                            skip: es,
                            merged: emg,
                            ..
                        },
                        Step::Conv {
                            model: dm,
                            direct: dd,
                            skip: ds,
                            source_model: dsrc,
                            ..
                        },
                    ) => (*em, *ed, *es, *emg, *dm, *dd, *ds, *dsrc),
                    _ => (usize::MAX, false, false, None, usize::MAX, false, false, None),
                };
            if e_direct
                && !e_skip
                && e_merged.is_none()
                && d_direct
                && !d_skip
                && d_src == Some(e_model)
            {
                if let Some(pair) = build_merged_pair(dev, &models, e_model, d_model).ok().flatten() {
                    let idx = merged.len();
                    merged.push(pair);
                    if let Step::Conv { merged: em, .. } = &mut steps[si] {
                        *em = Some(idx);
                    }
                    if let Step::Conv { skip: ds, .. } = &mut steps[si + 1] {
                        *ds = true;
                    }
                    si += 2;
                    continue;
                }
            }
            si += 1;
        }
        Some(FastPlan {
            models,
            infos,
            biases,
            adds,
            add_infos,
            add_bufs,
            sync_needed,
            merged,
            gemms,
            steps,
            input_dims: prog.input_dims.clone(),
            output_dims,
            output_kind,
        })
    }

    fn info_of(&self, src: SrcRef) -> ConvInfo {
        match src.base {
            NativeRef::Conv(i) => self.infos[i],
            NativeRef::Add(i) => self.add_infos[i],
        }
    }

    fn src_slice<'a>(
        src: SrcRef,
        models: &'a [ConvModel],
        add_bufs: &'a [Buffer],
    ) -> &'a [u16] {
        match src.base {
            NativeRef::Conv(i) => models[i].out_u16(),
            NativeRef::Add(i) => {
                let raw = add_bufs[i].as_slice();
                unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2) }
            }
        }
    }

    pub fn run(&mut self, dev: &Device, input: &[f32]) -> io::Result<Tensor> {
        let timing = std::env::var("RSRCNN_TIMING").as_deref() == Ok("1");
        if timing {
            crate::ops::conv::reset_conv_stats();
        }
        let t_all0 = std::time::Instant::now();
        let mut t_fill = std::time::Duration::ZERO;
        let mut t_submit = std::time::Duration::ZERO;
        let mut t_add = std::time::Duration::ZERO;
        let mut t_other = std::time::Duration::ZERO;
        let mut t_gap = std::time::Duration::ZERO;
        let mut t_gemm = std::time::Duration::ZERO;
        let mut n_conv = 0usize;
        let mut t_fill_native = std::time::Duration::ZERO;
        let mut t_fill_nchw = std::time::Duration::ZERO;
        // Per-run state: last F32 vector.
        let mut f32_buf: Vec<f32> = Vec::new();
        let mut f32_take: Option<Vec<f32>> = Some(input.to_vec());
        let mut f32_rank = self.input_dims.len();
        let _ = &mut f32_rank;
        let mut last_dims: Vec<usize> = self.input_dims.clone();

        for si in 0..self.steps.len() {
            match &self.steps[si] {
                Step::Conv {
                    model,
                    input,
                    direct,
                    merged,
                    skip,
                    ..
                } => {
                    if *skip {
                        continue;
                    }
                    let mi = *model;
                    if let Some(midx) = *merged {
                        let mp = &self.merged[midx];
                        let (d_model, _e_model) = (mp.d_model, mp.e_model);
                        let ts0 = std::time::Instant::now();
                        mp.submit(dev)?;
                        if self.sync_needed[d_model] {
                            self.models[d_model].sync_out_cache()?;
                        }
                        let t2 = std::time::Instant::now();
                        if timing {
                            t_submit += t2 - ts0;
                            n_conv += 2;
                            if std::env::var("RSRCNN_TIMING_VERBOSE").is_ok() {
                                eprintln!(
                                    "  step {si}: merged pair (conv {}+{}) tasks={} submit={:?}",
                                    mp.e_model,
                                    mp.d_model,
                                    mp.n_tasks(),
                                    t2 - ts0
                                );
                            }
                        }
                        continue;
                    }
                    let tt0 = std::time::Instant::now();
                    if *direct {
                        // input lives in the producer conv's output buffer
                    } else {
                    match input {
                        None => {
                            let data = f32_take.take().ok_or_else(|| {
                                io::Error::new(io::ErrorKind::InvalidInput, "missing f32 input")
                            })?;
                            let h = self.models[mi].in_h;
                            let w = self.models[mi].in_w;
                            let tf = std::time::Instant::now();
                            self.models[mi].fill_from_nchw_f32(&data, h, w, None)?;
                            if timing { t_fill_nchw += tf.elapsed(); }
                        }
                        Some(src) => {
                            let tf = std::time::Instant::now();
                            let info = self.info_of(*src);
                            let (ptr, len) = {
                                let s = Self::src_slice(*src, &self.models, &self.add_bufs);
                                (s.as_ptr(), s.len())
                            };
                            let src_data = unsafe { std::slice::from_raw_parts(ptr, len) };
                            let bias = src.bias.map(|bi| &self.biases[bi][..]);
                            let clamp = src.clamp.map(|c| (c.lo, c.hi));
                            self.models[mi].fill_from_native(
                                src_data, info.h, info.w, info.out_ws, bias, clamp, None,
                            )?;
                            if timing { t_fill_native += tf.elapsed(); }
                        }
                    }
                    }
                    let tt1 = std::time::Instant::now();
                    self.models[mi].submit_with_sync(dev, self.sync_needed[mi])?;
                    let t2 = std::time::Instant::now();
                    if timing {
                        t_fill += tt1 - tt0;
                        t_submit += t2 - tt1;
                        n_conv += 1;
                    }
                    if timing && std::env::var("RSRCNN_TIMING_VERBOSE").is_ok() {
                        let m = &self.models[mi];
                        let sh = &m.shape;
                        eprintln!(
                            "  step {si}: {}x{}x{}->{} (k{} g{} s{}{}) tasks={} direct={} fill={:?} submit={:?}",
                            sh.in_c,
                            sh.in_h,
                            sh.in_w,
                            m.out_c,
                            if sh.kh == sh.kw { format!("{}", sh.kh) } else { format!("{}x{}", sh.kh, sh.kw) },
                            sh.groups,
                            sh.stride_h,
                            if sh.pad_top == 0 { "p0" } else { "p" },
                            m.n_tasks(),
                            *direct,
                            tt1 - tt0,
                            t2 - tt1
                        );
                    }
                }
                Step::Add(out) => {
                    let ta0 = std::time::Instant::now();
                    let astep = self.adds[*out];
                    let info = self.add_infos[*out];
                    let (pa, na) = {
                        let s = Self::src_slice(astep.a, &self.models, &self.add_bufs);
                        (s.as_ptr(), s.len())
                    };
                    let (pb, nb) = {
                        let s = Self::src_slice(astep.b, &self.models, &self.add_bufs);
                        (s.as_ptr(), s.len())
                    };
                    let la = unsafe { std::slice::from_raw_parts(pa, na) };
                    let lb = unsafe { std::slice::from_raw_parts(pb, nb) };
                    let ba = astep.a.bias.map(|i| &self.biases[i][..]);
                    let bb = astep.b.bias.map(|i| &self.biases[i][..]);
                    let ca = astep.a.clamp.map(|c| (c.lo, c.hi)).unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
                    let cb = astep.b.clamp.map(|c| (c.lo, c.hi)).unwrap_or((f32::NEG_INFINITY, f32::INFINITY));
                    let per_block = info.out_ws * 8;
                    {
                    let raw_dst = self.add_bufs[*out].as_mut_slice();
                    let dst: &mut [u16] = unsafe {
                        std::slice::from_raw_parts_mut(raw_dst.as_mut_ptr() as *mut u16, raw_dst.len() / 2)
                    };
                    #[cfg(target_arch = "aarch64")]
                    {
                        let ca_h = (from_f32(ca.0), from_f32(ca.1));
                        let cb_h = (from_f32(cb.0), from_f32(cb.1));
                        for c1 in 0..info.out_c1 {
                            let base_c = c1 * 8;
                            let mut b8a = [0u16; 8];
                            let mut b8b = [0u16; 8];
                            if let Some(b) = ba {
                                for l in 0..8 {
                                    if base_c + l < b.len() {
                                        b8a[l] = from_f32(b[base_c + l]);
                                    }
                                }
                            }
                            if let Some(b) = bb {
                                for l in 0..8 {
                                    if base_c + l < b.len() {
                                        b8b[l] = from_f32(b[base_c + l]);
                                    }
                                }
                            }
                            let s = c1 * per_block;
                            let e = ((c1 + 1) * per_block).min(dst.len()).min(la.len()).min(lb.len());
                            if e > s {
                                let plain = ba.is_none()
                                    && bb.is_none()
                                    && ca.0 == f32::NEG_INFINITY
                                    && ca.1 == f32::INFINITY
                                    && cb.0 == f32::NEG_INFINITY
                                    && cb.1 == f32::INFINITY;
                                unsafe {
                                    if plain {
                                        add_u16_plain_h(&la[s..e], &lb[s..e], &mut dst[s..e]);
                                    } else {
                                        add_u16_row_h(&la[s..e], &lb[s..e], &mut dst[s..e], b8a, b8b, ca_h, cb_h);
                                    }
                                }
                            }
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let n = astep.len.min(dst.len()).min(la.len()).min(lb.len());
                        for i in 0..n {
                            let lane = i & 7;
                            let mut va = to_f32(la[i]);
                            if let Some(b) = ba {
                                if lane < b.len() {
                                    va += b[lane];
                                }
                            }
                            if ca.0 > f32::NEG_INFINITY || ca.1 < f32::INFINITY {
                                va = va.clamp(ca.0, ca.1);
                            }
                            let mut vb = to_f32(lb[i]);
                            if let Some(b) = bb {
                                if lane < b.len() {
                                    vb += b[lane];
                                }
                            }
                            if cb.0 > f32::NEG_INFINITY || cb.1 < f32::INFINITY {
                                vb = vb.clamp(cb.0, cb.1);
                            }
                            dst[i] = from_f32(va + vb);
                        }
                    }
                    }
                    // Make the CPU-written Add result visible to NPU DMA
                    // consumers (direct-input convs read this buffer).
                    self.add_bufs[*out].sync_to_device()?;
                    if timing {
                        t_add += ta0.elapsed();
                    }
                }
                Step::Gap {
                    src,
                    out_c,
                    h,
                    w,
                    out_ws,
                    out_c1,
                } => {
                    let tg0 = std::time::Instant::now();
                    let (ptr, len) =
                        {
                            let s = Self::src_slice(*src, &self.models, &self.add_bufs);
                            (s.as_ptr(), s.len())
                        };
                    let data = unsafe { std::slice::from_raw_parts(ptr, len) };
                    let bias = src.bias.map(|i| &self.biases[i][..]);
                    let clamp = src.clamp.map(|c| (c.lo, c.hi));
                    let plane = h * w;
                    let mut out = vec![0f32; *out_c];
                    if bias.is_none() && clamp.is_none() {
                        // Fast path: sum native fp16 atoms directly.
                        for c1 in 0..*out_c1 {
                            let block = &data[c1 * out_ws * 8..c1 * out_ws * 8 + plane * 8];
                            #[cfg(target_arch = "aarch64")]
                            let sums = unsafe { gap_sum8_neon(block, plane) };
                            #[cfg(not(target_arch = "aarch64"))]
                            let sums = {
                                let mut sm = [0f32; 8];
                                for a in 0..plane {
                                    for l in 0..8 {
                                        sm[l] += to_f32(block[a * 8 + l]);
                                    }
                                }
                                sm
                            };
                            for lane in 0..8 {
                                let c = c1 * 8 + lane;
                                if c >= *out_c {
                                    break;
                                }
                                out[c] = sums[lane] / plane as f32;
                            }
                        }
                    } else {
                        for c1 in 0..*out_c1 {
                            let block = &data[c1 * out_ws * 8..(c1 + 1) * out_ws * 8];
                            for lane in 0..8 {
                                let c = c1 * 8 + lane;
                                if c >= *out_c {
                                    break;
                                }
                                let mut sum = 0f64;
                                for a in 0..plane {
                                    let mut v = to_f32(block[a * 8 + lane]);
                                    if let Some(b) = bias {
                                        if c < b.len() {
                                            v += b[c];
                                        }
                                    }
                                    if let Some((lo, hi)) = clamp {
                                        v = v.clamp(lo, hi);
                                    }
                                    sum += v as f64;
                                }
                                out[c] = (sum / plane as f64) as f32;
                            }
                        }
                    }
                    f32_buf = out;
                    last_dims = vec![1, *out_c, 1, 1];
                    f32_take = None;
                    if timing {
                        let el = tg0.elapsed();
                        t_other += el;
                        t_gap += el;
                    }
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
                    let src_f32 = if !f32_buf.is_empty() {
                        std::mem::take(&mut f32_buf)
                    } else {
                        f32_take.take().unwrap_or_default()
                    };
                    if src_f32.len() != *k {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("Gemm input len {} != k {}", src_f32.len(), k),
                        ));
                    }
                    let a16: Vec<u16> = src_f32.iter().map(|&x| from_f32(x)).collect();
                    let mut out = self.gemms[*model].run(dev, &a16)?;
                    for (o, v) in out.iter_mut().enumerate() {
                        let mut y = *v * *alpha;
                        if let Some(b) = bias {
                            y += *beta * b[o];
                        }
                        *v = y;
                    }
                    f32_buf = out;
                    last_dims = vec![1, *n];
                    f32_take = None;
                    if timing {
                        let el = tg0.elapsed();
                        t_other += el;
                        t_gemm += el;
                    }
                }
                Step::F32Pass => {}
            }
        }

        if timing {
            let (fl, fs, ss, fnchw) = crate::ops::conv::conv_stats();
            eprintln!(
                "fast: convs={} fill={:?} (native={:?} nchw={:?}) submit={:?} add={:?} other={:?} wall={:?} [fill_loop={:.0}us fill_sync={:.0}us submit_sync={:.0}us nchw={:.0}us]",
                n_conv, t_fill, t_fill_native, t_fill_nchw, t_submit, t_add, t_other, t_all0.elapsed(),
                fl as f64 / 1000.0,
                fs as f64 / 1000.0,
                ss as f64 / 1000.0,
                fnchw as f64 / 1000.0
            );
            if std::env::var("RSRCNN_TIMING_VERBOSE").is_ok() {
                eprintln!("  other breakdown: gap={:?} gemm={:?} rest={:?}", t_gap, t_gemm, t_other - t_gap - t_gemm);
            }
        }
        let dims = match self.output_kind {
            OutKind::F32 => {
                if self.output_dims.len() >= 2 && self.output_dims[1] == 0 {
                    last_dims
                } else {
                    self.output_dims.clone()
                }
            }
            OutKind::Native(_) => vec![1, 0, 0, 0],
        };
        match self.output_kind {
            OutKind::F32 => {
                let data = if !f32_buf.is_empty() {
                    std::mem::take(&mut f32_buf)
                } else {
                    f32_take.take().unwrap_or_default()
                };
                Ok(Tensor { dims, data })
            }
            OutKind::Native(src) => {
                // Materialize the final native value to f32.
                let info = self.info_of(src);
                let (c, h, w, ws, c1) = (info.c, info.h, info.w, info.out_ws, info.out_c1);
                let (ptr, len) = {
                    let s = Self::src_slice(src, &self.models, &self.add_bufs);
                    (s.as_ptr(), s.len())
                };
                let data = unsafe { std::slice::from_raw_parts(ptr, len) };
                let bias = src.bias.map(|i| &self.biases[i][..]);
                let clamp = src.clamp.map(|cl| (cl.lo, cl.hi));
                let mut out = vec![0f32; c * h * w];
                for cc in 0..c {
                    let c1i = cc / 8;
                    let lane = cc % 8;
                    for y in 0..h {
                        for x in 0..w {
                            let atom = y * w + x;
                            let idx = (c1i * ws + atom) * 8 + lane;
                            let _ = c1;
                            let mut v = to_f32(data[idx]);
                            if let Some(b) = bias {
                                if cc < b.len() {
                                    v += b[cc];
                                }
                            }
                            if let Some((lo, hi)) = clamp {
                                v = v.clamp(lo, hi);
                            }
                            out[(cc * h + y) * w + x] = v;
                        }
                    }
                }
                Ok(Tensor {
                    dims: vec![1, c, h, w],
                    data: out,
                })
            }
        }
    }
}

fn zeros_guard() -> usize {
    0
}

#[cfg(test)]
mod neon_tests {
    use super::*;
    #[test]
    fn plain_add_matches_scalar() {
        let mut a = vec![0u16; 4096];
        let mut b = vec![0u16; 4096];
        let mut s: u64 = 12345;
        for i in 0..a.len() {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            let x = ((s % 2001) as f32 - 1000.0) / 1000.0;
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            let y = ((s % 2001) as f32 - 1000.0) / 1000.0;
            a[i] = from_f32(x);
            b[i] = from_f32(y);
        }
        let mut dst = vec![0u16; 4096];
        unsafe { add_u16_plain_h(&a, &b, &mut dst) };
        let mut bad = 0;
        for i in 0..a.len() {
            let want = from_f32(to_f32(a[i]) + to_f32(b[i]));
            if dst[i] != want {
                if bad < 8 { println!("i={i} got={} want={} a={} b={}", dst[i], want, a[i], b[i]); }
                bad += 1;
            }
        }
        assert_eq!(bad, 0);
    }
}
