//! FP16 pooling on the RK3588 PPU.
//!
//! Data layout is atom-major: `(H, W, 8)` binary16 with the active channels in
//! the first `channels` lanes (16-byte atoms).

use std::io;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::half::{from_f32, to_f32};
use crate::ioctl::*;

const FP16_BYTES: usize = 2;
const ATOM_CHANNELS: usize = 8;
const ATOM_BYTES: usize = 16;
const PC_CHAIN_TAIL_QWORDS: usize = 4;
/// PPU channel/width/height fields are 13 bits (value minus one).
const MAX_PPU_DIM: usize = 8192;
const MAX_PPU_CHANNELS: usize = 8192;
const MAX_PPU_PAD: usize = 7;

const T_PPU: u64 = 0x4001;
const T_PPU_RDMA: u64 = 0x8001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;

const PC_OPERATION_ENABLE: u64 = 0x0008;
const PC_BASE_ADDRESS: u64 = 0x0010;
const PC_REGISTER_AMOUNTS: u64 = 0x0014;

const PPU_S_POINTER: u64 = 0x6004;
const PPU_DATA_CUBE_IN_WIDTH: u64 = 0x600c;
const PPU_DATA_CUBE_IN_HEIGHT: u64 = 0x6010;
const PPU_DATA_CUBE_IN_CHANNEL: u64 = 0x6014;
const PPU_DATA_CUBE_OUT_WIDTH: u64 = 0x6018;
const PPU_DATA_CUBE_OUT_HEIGHT: u64 = 0x601c;
const PPU_DATA_CUBE_OUT_CHANNEL: u64 = 0x6020;
const PPU_OPERATION_MODE_CFG: u64 = 0x6024;
const PPU_POOLING_KERNEL_CFG: u64 = 0x6034;
const PPU_RECIP_KERNEL_WIDTH: u64 = 0x6038;
const PPU_RECIP_KERNEL_HEIGHT: u64 = 0x603c;
const PPU_POOLING_PADDING_CFG: u64 = 0x6040;
const PPU_PADDING_VALUE_1_CFG: u64 = 0x6044;
const PPU_PADDING_VALUE_2_CFG: u64 = 0x6048;
const PPU_DST_BASE_ADDR: u64 = 0x6070;
const PPU_DST_SURF_STRIDE: u64 = 0x607c;
const PPU_DATA_FORMAT: u64 = 0x6084;
const PPU_MISC_CTRL: u64 = 0x60dc;

const PPU_RDMA_S_POINTER: u64 = 0x7004;
const PPU_RDMA_OPERATION_ENABLE: u64 = 0x7008;
const PPU_RDMA_CUBE_IN_WIDTH: u64 = 0x700c;
const PPU_RDMA_CUBE_IN_HEIGHT: u64 = 0x7010;
const PPU_RDMA_CUBE_IN_CHANNEL: u64 = 0x7014;
const PPU_RDMA_SRC_BASE_ADDR: u64 = 0x701c;
const PPU_RDMA_SRC_LINE_STRIDE: u64 = 0x7024;
const PPU_RDMA_SRC_SURF_STRIDE: u64 = 0x7028;
const PPU_RDMA_DATA_FORMAT: u64 = 0x7030;

const PRECISION_FP16: u32 = 2;
const RDMA_WIDTH_INT16: u32 = 2;
const POOL_ENABLE_MASK: u32 = 0x60;
const POOL_INT_MASK: u32 = 0xc00;
const POOL_TASK_OP_IDX: u32 = 1;

#[inline]
fn e(target: u64, addr: u64, value: u32) -> u64 {
    (target << 48) | (((value as u64) & 0xffff_ffff) << 16) | (addr & 0xffff)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolMethod {
    Average,
    Max,
    Min,
}

/// Pooling geometry and window parameters.
#[derive(Debug, Clone, Copy)]
pub struct PoolShape {
    pub in_h: usize,
    pub in_w: usize,
    pub channels: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub kernel_h: usize,
    pub kernel_w: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    /// (top, right, bottom, left)
    pub padding: (usize, usize, usize, usize),
}

impl PoolShape {
    /// Valid (unpadded) pooling geometry.
    pub fn valid(
        in_h: usize,
        in_w: usize,
        channels: usize,
        kernel_h: usize,
        kernel_w: usize,
        stride_h: usize,
        stride_w: usize,
    ) -> Self {
        let out_h = (in_h - kernel_h) / stride_h + 1;
        let out_w = (in_w - kernel_w) / stride_w + 1;
        Self {
            in_h,
            in_w,
            channels,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding: (0, 0, 0, 0),
        }
    }
}

/// Encode a positive finite value in the PPU FP17 format (1.9-ish HLS float):
/// biased exponent 31 encodes 1.0, ten fractional bits encode 1.x.
fn fp17(value: f64) -> u32 {
    let (significand, exponent) = frexp(value);
    let mut unbiased = exponent - 1;
    let mut fraction = ((significand * 2.0 - 1.0) * 1024.0).round() as i32;
    if fraction == 1024 {
        fraction = 0;
        unbiased += 1;
    }
    let encoded = unbiased + 31;
    assert!(encoded > 0 && encoded < 0x3f, "fp17 out of range: {value}");
    ((encoded as u32) << 10) | (fraction as u32)
}

/// Decode an FP17 value (inverse of [`fp17`]).
fn fp17_decode(bits: u32) -> f64 {
    let exp = ((bits >> 10) & 0x3f) as i32;
    let frac = (bits & 0x3ff) as f64;
    (1.0 + frac / 1024.0) * 2f64.powi(exp - 31)
}

/// `frexp`: returns (fraction in [0.5, 1), exponent e) with `x = f * 2^e`.
fn frexp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let y = x * 2f64.powi(64);
        let b = y.to_bits();
        let e = ((b >> 52) & 0x7ff) as i32 - 1023 - 64 + 1;
        let frac = b & 0x000f_ffff_ffff_ffff;
        (0.5 + (frac as f64) / 9007199254740992.0, e)
    } else {
        let frac = bits & 0x000f_ffff_ffff_ffff;
        (
            0.5 + (frac as f64) / 9007199254740992.0,
            exp - 1023 + 1,
        )
    }
}

impl PoolMethod {
    #[inline]
    fn bits(self) -> u32 {
        match self {
            PoolMethod::Average => 0,
            PoolMethod::Max => 1,
            PoolMethod::Min => 2,
        }
    }

    /// FP16 padding value written to `PPU_PADDING_VALUE_*_CFG` (in the low
    /// halfword). Max/min ignore padding cells, average counts them as zero.
    #[inline]
    fn pad_value(self) -> u32 {
        match self {
            PoolMethod::Average => 0,
            PoolMethod::Max => 0x0000_fc00, // -inf
            PoolMethod::Min => 0x0000_7c00, // +inf
        }
    }
}

struct PoolRegSpec {
    in_w: usize,
    in_h: usize,
    channels: usize,
    out_w: usize,
    out_h: usize,
    full_out_area: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_top: usize,
    pad_right: usize,
    pad_bottom: usize,
    pad_left: usize,
    notch: usize,
    src_line_stride: usize,
    src_surf_stride: usize,
    method: PoolMethod,
    recip_w: u32,
    recip_h: u32,
    in_dma: u64,
    out_dma: u64,
    include_rdma_enable: bool,
}

/// Register program for one PPU pooling task (without the PC enable/tail).
fn make_pool_regs_body(spec: &PoolRegSpec) -> Vec<u64> {
    let ppu_pointer = (1 << 3) | (1 << 2) | (1 << 1);
    let operation_mode = ((spec.notch as u32) << 16) | (1 << 4) | spec.method.bits();
    let kernel_cfg = (((spec.stride_h - 1) << 20)
        | ((spec.stride_w - 1) << 16)
        | ((spec.kernel_h - 1) << 8)
        | (spec.kernel_w - 1)) as u32;
    let padding_cfg = ((spec.pad_bottom << 12)
        | (spec.pad_right << 8)
        | (spec.pad_top << 4)
        | spec.pad_left) as u32;
    let dst_surf_stride = (spec.full_out_area as u32) << 4;
    let mut commands = vec![
        e(T_PPU, PPU_S_POINTER, ppu_pointer),
        e(T_PPU_RDMA, PPU_RDMA_S_POINTER, ppu_pointer),
        e(T_PPU, PPU_DATA_CUBE_IN_WIDTH, (spec.in_w - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_IN_HEIGHT, (spec.in_h - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_IN_CHANNEL, (spec.channels - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_OUT_WIDTH, (spec.out_w - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_OUT_HEIGHT, (spec.out_h - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_OUT_CHANNEL, (spec.channels - 1) as u32),
        e(T_PPU, PPU_OPERATION_MODE_CFG, operation_mode),
        e(T_PPU, PPU_POOLING_KERNEL_CFG, kernel_cfg),
    ];
    if spec.method == PoolMethod::Average {
        commands.push(e(T_PPU, PPU_RECIP_KERNEL_WIDTH, spec.recip_w));
        commands.push(e(T_PPU, PPU_RECIP_KERNEL_HEIGHT, spec.recip_h));
    }
    commands.extend([
        e(T_PPU, PPU_POOLING_PADDING_CFG, padding_cfg),
        e(T_PPU, PPU_PADDING_VALUE_1_CFG, spec.method.pad_value()),
        e(T_PPU, PPU_PADDING_VALUE_2_CFG, 0),
        e(T_PPU, PPU_DST_BASE_ADDR, spec.out_dma as u32),
        e(T_PPU, PPU_DST_SURF_STRIDE, dst_surf_stride),
        e(T_PPU, PPU_DATA_FORMAT, dst_surf_stride | PRECISION_FP16),
        e(T_PPU, PPU_MISC_CTRL, 3),
        e(T_PPU_RDMA, PPU_RDMA_CUBE_IN_WIDTH, (spec.in_w - 1) as u32),
        e(T_PPU_RDMA, PPU_RDMA_CUBE_IN_HEIGHT, (spec.in_h - 1) as u32),
        e(T_PPU_RDMA, PPU_RDMA_CUBE_IN_CHANNEL, (spec.channels - 1) as u32),
        e(T_PPU_RDMA, PPU_RDMA_SRC_BASE_ADDR, spec.in_dma as u32),
        e(T_PPU_RDMA, PPU_RDMA_SRC_LINE_STRIDE, spec.src_line_stride as u32),
        e(T_PPU_RDMA, PPU_RDMA_SRC_SURF_STRIDE, spec.src_surf_stride as u32),
        e(T_PPU_RDMA, PPU_RDMA_DATA_FORMAT, RDMA_WIDTH_INT16),
    ]);
    if spec.include_rdma_enable {
        commands.push(e(T_PPU_RDMA, PPU_RDMA_OPERATION_ENABLE, 1));
    }
    commands
}

/// Register program for one fp16 pooling task.
pub fn make_pool_regs(
    shape: &PoolShape,
    method: PoolMethod,
    in_dma: u64,
    out_dma: u64,
) -> Vec<u64> {
    let (pad_top, pad_right, pad_bottom, pad_left) = shape.padding;
    let out_area = shape.out_h * shape.out_w;
    let spec = PoolRegSpec {
        in_w: shape.in_w,
        in_h: shape.in_h,
        channels: shape.channels,
        out_w: shape.out_w,
        out_h: shape.out_h,
        full_out_area: out_area,
        kernel_h: shape.kernel_h,
        kernel_w: shape.kernel_w,
        stride_h: shape.stride_h,
        stride_w: shape.stride_w,
        pad_top,
        pad_right,
        pad_bottom,
        pad_left,
        notch: 0,
        src_line_stride: shape.in_w << 4,
        src_surf_stride: shape.in_h * shape.in_w << 4,
        method,
        recip_w: fp17(1.0 / shape.kernel_w as f64),
        recip_h: fp17(1.0 / shape.kernel_h as f64),
        in_dma,
        out_dma,
        include_rdma_enable: true,
    };
    let mut commands = make_pool_regs_body(&spec);
    commands.push(e(T_PC, PC_OPERATION_ENABLE, POOL_ENABLE_MASK));
    commands
}

/// FP16 pooling on the PPU.
///
/// `input` is `(in_h, in_w, 8)` atoms (u16 bit patterns); returns
/// `(out_h, out_w, 8)` atoms.
pub fn pool_f16(
    dev: &Device,
    shape: PoolShape,
    method: PoolMethod,
    input: &[u16],
) -> io::Result<Vec<u16>> {
    if dev.is_rk356x() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "pool_f16: RK3588 PPU plan is unsupported on RK356x (not yet ported)",
        ));
    }
    assert_eq!(input.len(), shape.in_h * shape.in_w * ATOM_CHANNELS);
    assert!(shape.channels <= ATOM_CHANNELS);
    let out_atoms = shape.out_h * shape.out_w;
    let out_elems = out_atoms * ATOM_CHANNELS;

    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;

    let mut in_buf = dev.alloc(input.len() * FP16_BYTES, data_flags)?;
    let mut out_buf = dev.alloc(out_elems * FP16_BYTES, data_flags)?;
    {
        let bytes = unsafe {
            std::slice::from_raw_parts(input.as_ptr() as *const u8, input.len() * 2)
        };
        in_buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    }
    in_buf.sync_to_device()?;
    for b in out_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    out_buf.sync_to_device()?;

    let regs = make_pool_regs(&shape, method, in_buf.dma_addr(), out_buf.dma_addr());
    let regcmd_words = regs.len().div_ceil(2) * 2;
    let mut regcmd_buf = dev.alloc(regcmd_words * 8, data_flags)?;
    let mut tasks_buf = dev.alloc(std::mem::size_of::<RknpuTask>(), task_flags)?;
    {
        let mut words = vec![0u64; regcmd_words];
        words[..regs.len()].copy_from_slice(&regs);
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8)
        };
        regcmd_buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    }
    let task = RknpuTask {
        op_idx: POOL_TASK_OP_IDX,
        enable_mask: POOL_ENABLE_MASK,
        int_mask: POOL_INT_MASK,
        int_clear: 0x1ffff,
        regcfg_amount: regs.len() as u32,
        regcmd_addr: regcmd_buf.dma_addr(),
        ..Default::default()
    };
    {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&task as *const RknpuTask) as *const u8,
                std::mem::size_of::<RknpuTask>(),
            )
        };
        tasks_buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    }
    regcmd_buf.sync_to_device()?;
    tasks_buf.sync_to_device()?;

    super::ensure_family(dev, super::FAMILY_PPU)?;
    let mut submit = RknpuSubmit {
        flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK,
        timeout: 6000,
        task_start: 0,
        task_number: 1,
        task_counter: 0,
        priority: 0,
        task_obj_addr: tasks_buf.obj_addr(),
        iommu_domain_id: 0,
        reserved: 0,
        task_base_addr: 0,
        hw_elapse_time: 0,
        core_mask: 1,
        fence_fd: -1,
        subcore_task: [
            RknpuSubcoreTask {
                task_start: 0,
                task_number: 1,
            },
            RknpuSubcoreTask {
                task_start: 1,
                task_number: 0,
            },
            RknpuSubcoreTask {
                task_start: 1,
                task_number: 0,
            },
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
        ],
    };
    dev.submit(&mut submit)?;
    out_buf.sync_from_device()?;

    let raw = out_buf.as_slice();
    let words = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, out_elems) };
    Ok(words.to_vec())
}

// ---------------------------------------------------------------------------
// Generic NCHW f32 pooling on the PPU
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StripGeom {
    /// First output column covered by the strip.
    out_start: usize,
    /// Number of output columns covered by the strip.
    out_width: usize,
    /// First input column read by the strip's RDMA.
    in_start: usize,
    /// Number of input columns read by the strip's RDMA.
    in_width: usize,
    pad_left: usize,
    pad_right: usize,
    /// `PPU_OPERATION_MODE_CFG.NOTCH_ADDR` = full_out_w - strip_out_w.
    notch: usize,
}

#[derive(Debug, Clone)]
struct PoolGeom {
    strips: Vec<StripGeom>,
    cpad: usize,
    eff_bottom: usize,
    recip_w: u32,
    recip_h: u32,
    /// Per-output multiplier for AveragePool. Empty means all factors are 1.0
    /// (no padding and exact power-of-two reciprocal, e.g. 8x8 non-overlap).
    corr: Vec<f32>,
}

/// Validate geometry and compute strips/padding/corrections without a device.
fn build_pool_geom(shape: &PoolShape, method: PoolMethod) -> Result<PoolGeom, &'static str> {
    if shape.in_h == 0
        || shape.in_w == 0
        || shape.channels == 0
        || shape.out_h == 0
        || shape.out_w == 0
        || shape.kernel_h == 0
        || shape.kernel_w == 0
        || shape.stride_h == 0
        || shape.stride_w == 0
    {
        return Err("zero pooling dimension");
    }
    if shape.channels > MAX_PPU_CHANNELS {
        return Err("channels exceed PPU field");
    }
    if shape.in_h > MAX_PPU_DIM
        || shape.in_w > MAX_PPU_DIM
        || shape.out_h > MAX_PPU_DIM
        || shape.out_w > MAX_PPU_DIM
    {
        return Err("spatial dimension exceeds PPU field");
    }
    if shape.kernel_h > 16 || shape.kernel_w > 16 || shape.stride_h > 16 || shape.stride_w > 16 {
        return Err("kernel/stride exceeds PPU field");
    }
    let (pad_top, pad_right, pad_bottom, pad_left) = shape.padding;
    if pad_top > MAX_PPU_PAD
        || pad_right > MAX_PPU_PAD
        || pad_bottom > MAX_PPU_PAD
        || pad_left > MAX_PPU_PAD
    {
        return Err("padding exceeds PPU field (max 7)");
    }
    // Large kernels are only enabled for the proved global (HxW -> 1x1,
    // no padding) case; kernel/stride > 8 with multiple outputs is unstable.
    if shape.kernel_h > 8 || shape.kernel_w > 8 {
        let global = shape.out_h == 1
            && shape.out_w == 1
            && pad_top == 0
            && pad_right == 0
            && pad_bottom == 0
            && pad_left == 0
            && shape.kernel_h == shape.in_h
            && shape.kernel_w == shape.in_w;
        if !global {
            return Err("kernel > 8 only supported for global pooling");
        }
    }
    // Strides larger than the kernel width with kernel > 1 wedge the PPU;
    // kernel 1x1 subsampling (e.g. stride (1,4)) works.
    if (shape.kernel_w > 1 && shape.stride_w > shape.kernel_w)
        || (shape.kernel_h > 1 && shape.stride_h > shape.kernel_h)
    {
        return Err("stride exceeds kernel for non-unit kernel");
    }
    let cpad = shape.channels.div_ceil(ATOM_CHANNELS) * ATOM_CHANNELS;
    let last_bottom = (shape.out_h - 1) * shape.stride_h + shape.kernel_h;
    let eff_bottom = last_bottom.saturating_sub(pad_top + shape.in_h);
    if eff_bottom > MAX_PPU_PAD {
        return Err("effective bottom padding exceeds PPU field");
    }

    // Observed RK3588 PPU width limits: stride-1 kernels up to 4 wide allow
    // 32 output columns; 5+ wide kernels allow 16; larger strides can handle
    // more but strips at these conservative limits are always valid.
    let max_strip_out = if shape.kernel_w >= 5 { 16 } else { 32 };
    let mut strip_count = shape.out_w.div_ceil(max_strip_out).max(1);
    let mut strips = Vec::new();
    loop {
        if strip_count > shape.out_w {
            return Err("cannot split pooling width into PPU strips");
        }
        strips.clear();
        let base = shape.out_w / strip_count;
        let rem = shape.out_w % strip_count;
        let mut ox0 = 0usize;
        let mut ok = true;
        for i in 0..strip_count {
            let sw = base + usize::from(i >= strip_count - rem);
            if sw == 0 || sw > max_strip_out {
                ok = false;
                break;
            }
            let win_start = ox0 as isize * shape.stride_w as isize - pad_left as isize;
            let win_end = (ox0 + sw - 1) as isize * shape.stride_w as isize
                - pad_left as isize
                + shape.kernel_w as isize
                - 1;
            let in_start_s = win_start.max(0);
            let in_end_s = win_end.min(shape.in_w as isize - 1);
            if in_end_s < in_start_s {
                ok = false;
                break;
            }
            let iw = (in_end_s - in_start_s + 1) as usize;
            let lpad = if win_start < 0 { (-win_start) as usize } else { 0 };
            let rpad = if win_end > shape.in_w as isize - 1 {
                (win_end - (shape.in_w as isize - 1)) as usize
            } else {
                0
            };
            if iw == 0
                || iw > MAX_PPU_DIM
                || lpad > MAX_PPU_PAD
                || rpad > MAX_PPU_PAD
            {
                ok = false;
                break;
            }
            strips.push(StripGeom {
                out_start: ox0,
                out_width: sw,
                in_start: in_start_s as usize,
                in_width: iw,
                pad_left: lpad,
                pad_right: rpad,
                notch: shape.out_w - sw,
            });
            ox0 += sw;
        }
        if ok {
            break;
        }
        strip_count += 1;
    }

    let recip_w = fp17(1.0 / shape.kernel_w as f64);
    let recip_h = fp17(1.0 / shape.kernel_h as f64);
    let mut corr = Vec::new();
    if method == PoolMethod::Average {
        let rw = fp17_decode(recip_w);
        let rh = fp17_decode(recip_h);
        let base_scale = 1.0 / (rw * rh);
        let mut col_cnt = vec![0usize; shape.out_w];
        for (ox, cnt) in col_cnt.iter_mut().enumerate() {
            let ix0 = ox as isize * shape.stride_w as isize - pad_left as isize;
            let klo = (-ix0).max(0) as usize;
            let khi = (shape.in_w as isize - ix0).clamp(0, shape.kernel_w as isize) as usize;
            *cnt = khi.saturating_sub(klo);
        }
        let mut row_cnt = vec![0usize; shape.out_h];
        for (oy, cnt) in row_cnt.iter_mut().enumerate() {
            let iy0 = oy as isize * shape.stride_h as isize - pad_top as isize;
            let klo = (-iy0).max(0) as usize;
            let khi = (shape.in_h as isize - iy0).clamp(0, shape.kernel_h as isize) as usize;
            *cnt = khi.saturating_sub(klo);
        }
        let mut factors = vec![0f32; shape.out_h * shape.out_w];
        let mut any = false;
        for oy in 0..shape.out_h {
            for ox in 0..shape.out_w {
                let cnt = row_cnt[oy] * col_cnt[ox];
                let f = if cnt == 0 {
                    0.0
                } else {
                    (base_scale / cnt as f64) as f32
                };
                factors[oy * shape.out_w + ox] = f;
                if f != 1.0 {
                    any = true;
                }
            }
        }
        if any {
            corr = factors;
        }
    }
    Ok(PoolGeom {
        strips,
        cpad,
        eff_bottom,
        recip_w,
        recip_h,
        corr,
    })
}

fn make_strip_spec(
    shape: &PoolShape,
    geom: &PoolGeom,
    strip: &StripGeom,
    method: PoolMethod,
    in_base: u64,
    out_base: u64,
) -> PoolRegSpec {
    PoolRegSpec {
        in_w: strip.in_width,
        in_h: shape.in_h,
        channels: geom.cpad,
        out_w: strip.out_width,
        out_h: shape.out_h,
        full_out_area: shape.out_h * shape.out_w,
        kernel_h: shape.kernel_h,
        kernel_w: shape.kernel_w,
        stride_h: shape.stride_h,
        stride_w: shape.stride_w,
        pad_top: shape.padding.0,
        pad_right: strip.pad_right,
        pad_bottom: geom.eff_bottom,
        pad_left: strip.pad_left,
        notch: strip.notch,
        src_line_stride: shape.in_w * ATOM_BYTES,
        src_surf_stride: shape.in_h * shape.in_w * ATOM_BYTES,
        method,
        recip_w: geom.recip_w,
        recip_h: geom.recip_h,
        in_dma: in_base + (strip.in_start * ATOM_BYTES) as u64,
        out_dma: out_base + (strip.out_start * ATOM_BYTES) as u64,
        // PC_OPERATION_ENABLE (0x60) already triggers PPU_RDMA; writing the
        // RDMA enable inside every PC-chained PPU task wedges the chain.
        include_rdma_enable: false,
    }
}

#[inline]
fn align_up_words(words: usize, align: usize) -> usize {
    words.div_ceil(align) * align
}

fn write_u64_slice(buf: &mut Buffer, data: &[u64]) {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8)
    };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

/// Eligible shapes/methods for [`pool_f32_nchw`]/[`PoolPlan`].
///
/// The RK3588 PPU handles FP16 atoms of 8 channels; the f32 NCHW API packs
/// arbitrary channel counts into `ceil(C/8)` surfaces. Geometry restrictions
/// (kernel/stride/padding/dimension ranges) mirror the validated PPU surface.
pub fn pool_f32_nchw_eligible(shape: &PoolShape, method: PoolMethod) -> Result<(), &'static str> {
    build_pool_geom(shape, method).map(|_| ())
}

/// Convenience boolean form of [`pool_f32_nchw_eligible`].
pub fn pool_f32_nchw_supported(shape: &PoolShape, method: PoolMethod) -> bool {
    build_pool_geom(shape, method).is_ok()
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose4x4_pool(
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_f16x8_as_f32x2_pool(
    src: *const u16,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    unsafe {
        let h = vreinterpretq_f16_u16(vld1q_u16(src));
        (vcvt_f32_f16(vget_low_f16(h)), vcvt_high_f32_f16(h))
    }
}

/// Pack NCHW f32 `(C, H*W)` into PPU C1HWC2 `(ceil(C/8), H*W, 8)` fp16 atoms.
///
/// The tail lanes of the last surface are left untouched (zeroed once by the
/// plan at construction).
fn pack_nchw_f32(src: &[f32], c: usize, plane: usize, cpad: usize, dst: &mut [u16]) {
    let surfaces = cpad / ATOM_CHANNELS;
    debug_assert_eq!(src.len(), c * plane);
    debug_assert!(dst.len() >= surfaces * plane * ATOM_CHANNELS);
    for s in 0..surfaces {
        let cbase = s * ATOM_CHANNELS;
        let lanes = (c - cbase).min(ATOM_CHANNELS);
        let dbase = s * plane * ATOM_CHANNELS;
        if lanes == ATOM_CHANNELS {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let mut p = 0usize;
                let dptr = dst.as_mut_ptr().add(dbase);
                let sp0 = src.as_ptr().add(cbase * plane);
                while p + 4 <= plane {
                    let sp = sp0.add(p);
                    let c0 = vld1q_f32(sp);
                    let c1v = vld1q_f32(sp.add(plane));
                    let c2v = vld1q_f32(sp.add(2 * plane));
                    let c3v = vld1q_f32(sp.add(3 * plane));
                    let c4v = vld1q_f32(sp.add(4 * plane));
                    let c5v = vld1q_f32(sp.add(5 * plane));
                    let c6v = vld1q_f32(sp.add(6 * plane));
                    let c7v = vld1q_f32(sp.add(7 * plane));
                    let (l0, l1, l2, l3) = transpose4x4_pool(c0, c1v, c2v, c3v);
                    let (h0, h1, h2, h3) = transpose4x4_pool(c4v, c5v, c6v, c7v);
                    let d = dptr.add(p * ATOM_CHANNELS);
                    vst1q_u16(
                        d,
                        vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(l0), h0)),
                    );
                    vst1q_u16(
                        d.add(ATOM_CHANNELS),
                        vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(l1), h1)),
                    );
                    vst1q_u16(
                        d.add(2 * ATOM_CHANNELS),
                        vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(l2), h2)),
                    );
                    vst1q_u16(
                        d.add(3 * ATOM_CHANNELS),
                        vreinterpretq_u16_f16(vcvt_high_f16_f32(vcvt_f16_f32(l3), h3)),
                    );
                    p += 4;
                }
                while p < plane {
                    let d = dbase + p * ATOM_CHANNELS;
                    for l in 0..ATOM_CHANNELS {
                        dst[d + l] = from_f32(*sp0.add(l * plane + p));
                    }
                    p += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for p in 0..plane {
                let d = dbase + p * ATOM_CHANNELS;
                for l in 0..ATOM_CHANNELS {
                    dst[d + l] = from_f32(src[(cbase + l) * plane + p]);
                }
            }
        } else {
            for p in 0..plane {
                let d = dbase + p * ATOM_CHANNELS;
                for l in 0..lanes {
                    dst[d + l] = from_f32(src[(cbase + l) * plane + p]);
                }
            }
        }
    }
}

/// Unpack PPU C1HWC2 fp16 atoms into NCHW f32 `(C, out_plane)` applying the
/// optional per-output correction factors (AveragePool exclude-padding).
fn unpack_c1hwc2_f32(
    raw: &[u8],
    c: usize,
    out_h: usize,
    out_w: usize,
    cpad: usize,
    corr: &[f32],
    out: &mut [f32],
) {
    let plane = out_h * out_w;
    let surfaces = cpad / ATOM_CHANNELS;
    let rawp = raw.as_ptr() as *const u16;
    debug_assert_eq!(out.len(), c * plane);
    debug_assert!(raw.len() >= surfaces * plane * ATOM_CHANNELS * FP16_BYTES);
    let apply_corr = !corr.is_empty();
    for s in 0..surfaces {
        let cbase = s * ATOM_CHANNELS;
        let lanes = (c - cbase).min(ATOM_CHANNELS);
        let sbase = s * plane * ATOM_CHANNELS;
        if lanes == ATOM_CHANNELS {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let mut p = 0usize;
                let outp = out.as_mut_ptr();
                while p + 4 <= plane {
                    let sp = rawp.add(sbase + p * ATOM_CHANNELS);
                    let (l0, h0) = load_f16x8_as_f32x2_pool(sp);
                    let (l1, h1) = load_f16x8_as_f32x2_pool(sp.add(ATOM_CHANNELS));
                    let (l2, h2) = load_f16x8_as_f32x2_pool(sp.add(2 * ATOM_CHANNELS));
                    let (l3, h3) = load_f16x8_as_f32x2_pool(sp.add(3 * ATOM_CHANNELS));
                    let (v0, v1, v2, v3) = transpose4x4_pool(l0, l1, l2, l3);
                    let (v4, v5, v6, v7) = transpose4x4_pool(h0, h1, h2, h3);
                    let cv = if apply_corr {
                        Some(vld1q_f32(corr.as_ptr().add(p)))
                    } else {
                        None
                    };
                    let vals = [v0, v1, v2, v3, v4, v5, v6, v7];
                    for (l, v) in vals.iter().enumerate() {
                        let r = match cv {
                            Some(cv) => vmulq_f32(*v, cv),
                            None => *v,
                        };
                        vst1q_f32(outp.add((cbase + l) * plane + p), r);
                    }
                    p += 4;
                }
                while p < plane {
                    for l in 0..ATOM_CHANNELS {
                        let mut v =
                            to_f32(*rawp.add(sbase + p * ATOM_CHANNELS + l));
                        if apply_corr {
                            v *= corr[p];
                        }
                        *outp.add((cbase + l) * plane + p) = v;
                    }
                    p += 1;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for p in 0..plane {
                for l in 0..ATOM_CHANNELS {
                    let mut v = to_f32(unsafe { *rawp.add(sbase + p * ATOM_CHANNELS + l) });
                    if apply_corr {
                        v *= corr[p];
                    }
                    out[(cbase + l) * plane + p] = v;
                }
            }
        } else {
            for p in 0..plane {
                for l in 0..lanes {
                    let mut v = to_f32(unsafe { *rawp.add(sbase + p * ATOM_CHANNELS + l) });
                    if apply_corr {
                        v *= corr[p];
                    }
                    out[(cbase + l) * plane + p] = v;
                }
            }
        }
    }
}

/// Persistent PPU pooling plan for an NCHW f32 tensor `(C, H, W)`.
///
/// Owns the packed input/output device buffers, register program and task
/// descriptors, so repeated calls only repack the input, sync, submit, sync
/// and unpack the output.
///
/// `PoolPlan` intentionally does not call `ops::ensure_family` / `ACT_RESET`:
/// RK3588 CNA <-> PPU transitions work without a reset, while a reset costs
/// ~106 ms per conv/pool interleave. Callers mixing DPU-EW and PPU in one
/// process should perform an explicit reset when switching families.
pub struct PoolPlan {
    shape: PoolShape,
    method: PoolMethod,
    geom: PoolGeom,
    in_buf: Buffer,
    out_buf: Buffer,
    _regcmd: Buffer,
    tasks: Buffer,
    n_tasks: usize,
}

impl PoolPlan {
    /// Build a persistent plan. Returns `Unsupported` on RK356x or for shapes
    /// outside the validated PPU surface.
    pub fn new(dev: &Device, shape: PoolShape, method: PoolMethod) -> io::Result<Self> {
        if dev.is_rk356x() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "PoolPlan: RK3588 PPU pooling is unsupported on RK356x",
            ));
        }
        let geom = build_pool_geom(&shape, method)
            .map_err(|msg| io::Error::new(io::ErrorKind::Unsupported, format!("PoolPlan: {msg}")))?;
        let n_tasks = geom.strips.len();
        debug_assert!(n_tasks > 0);
        let in_elems = geom.cpad * shape.in_h * shape.in_w;
        let out_elems = geom.cpad * shape.out_h * shape.out_w;
        let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
        let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;
        let mut in_buf = dev.alloc(in_elems * FP16_BYTES, data_flags)?;
        let out_buf = dev.alloc(out_elems * FP16_BYTES, data_flags)?;
        in_buf.as_mut_slice().fill(0);
        let sample_spec = make_strip_spec(&shape, &geom, &geom.strips[0], method, 0, 0);
        let body_len = make_pool_regs_body(&sample_spec).len();
        let (regcmd_words, per_task_words) = if n_tasks == 1 {
            (align_up_words(body_len + 1, 2), 0)
        } else {
            // Command chunks in a PC chain are 128-byte aligned on RK3588.
            let per = align_up_words(body_len + PC_CHAIN_TAIL_QWORDS, 16);
            (per * n_tasks, per)
        };
        let mut regcmd = dev.alloc(regcmd_words * 8, data_flags)?;
        let mut tasks_buf = dev.alloc(
            n_tasks * std::mem::size_of::<RknpuTask>(),
            task_flags,
        )?;
        let mut words = vec![0u64; regcmd_words];
        let tsize = std::mem::size_of::<RknpuTask>();
        for i in 0..n_tasks {
            let strip = geom.strips[i];
            let spec = make_strip_spec(
                &shape,
                &geom,
                &strip,
                method,
                in_buf.dma_addr(),
                out_dma_of(&out_buf),
            );
            let mut body = make_pool_regs_body(&spec);
            debug_assert_eq!(body.len(), body_len);
            if n_tasks == 1 {
                let pc = e(T_PC, PC_OPERATION_ENABLE, POOL_ENABLE_MASK);
                body.push(pc);
                words[..body.len()].copy_from_slice(&body);
                let task = RknpuTask {
                    op_idx: POOL_TASK_OP_IDX,
                    enable_mask: POOL_ENABLE_MASK,
                    int_mask: POOL_INT_MASK,
                    int_clear: 0x1ffff,
                    regcfg_amount: body.len() as u32,
                    regcmd_addr: regcmd.dma_addr(),
                    ..Default::default()
                };
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        (&task as *const RknpuTask) as *const u8,
                        tsize,
                    )
                };
                tasks_buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
            } else {
                let base = i * per_task_words;
                words[base..base + body.len()].copy_from_slice(&body);
                let enable = e(T_PC, PC_OPERATION_ENABLE, POOL_ENABLE_MASK);
                let tail: [u64; PC_CHAIN_TAIL_QWORDS] = if i + 1 < n_tasks {
                    let next_addr = regcmd.dma_addr() + ((base + per_task_words) * 8) as u64;
                    [
                        e(T_PC_REG, PC_BASE_ADDRESS, (next_addr & 0xffff_fff0) as u32),
                        e(
                            T_PC_REG,
                            PC_REGISTER_AMOUNTS,
                            (body_len.div_ceil(2) + 1) as u32,
                        ),
                        e(T_VERSION, 0, 0),
                        enable,
                    ]
                } else {
                    [
                        e(0x0001, 0, 0), // NOP; no next chunk
                        e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
                        e(T_VERSION, 0, 0),
                        enable,
                    ]
                };
                words[base + body.len()..base + body.len() + PC_CHAIN_TAIL_QWORDS]
                    .copy_from_slice(&tail);
                let task = RknpuTask {
                    op_idx: POOL_TASK_OP_IDX,
                    enable_mask: POOL_ENABLE_MASK,
                    int_mask: POOL_INT_MASK,
                    int_clear: 0x1ffff,
                    regcfg_amount: body.len() as u32,
                    regcmd_addr: regcmd.dma_addr() + (base * 8) as u64,
                    ..Default::default()
                };
                let bytes = unsafe {
                    std::slice::from_raw_parts(
                        (&task as *const RknpuTask) as *const u8,
                        tsize,
                    )
                };
                tasks_buf.as_mut_slice()[i * tsize..i * tsize + bytes.len()]
                    .copy_from_slice(bytes);
            }
        }
        write_u64_slice(&mut regcmd, &words);
        regcmd.sync_to_device()?;
        tasks_buf.sync_to_device()?;
        Ok(Self {
            shape,
            method,
            geom,
            in_buf,
            out_buf,
            _regcmd: regcmd,
            tasks: tasks_buf,
            n_tasks,
        })
    }

    pub fn shape(&self) -> &PoolShape {
        &self.shape
    }

    pub fn method(&self) -> PoolMethod {
        self.method
    }

    pub fn out_len(&self) -> usize {
        self.shape.channels * self.shape.out_h * self.shape.out_w
    }

    /// Number of PPU tasks (horizontal strips) in this plan.
    pub fn n_tasks(&self) -> usize {
        self.n_tasks
    }

    fn submit(&self, dev: &Device) -> io::Result<()> {
        let n = self.n_tasks;
        let mut subcore = [RknpuSubcoreTask::default(); 5];
        if n == 1 {
            subcore[0] = RknpuSubcoreTask {
                task_start: 0,
                task_number: 1,
            };
            subcore[1] = RknpuSubcoreTask {
                task_start: 1,
                task_number: 0,
            };
            subcore[2] = RknpuSubcoreTask {
                task_start: 1,
                task_number: 0,
            };
        } else {
            subcore[0] = RknpuSubcoreTask {
                task_start: 0,
                task_number: n as u32,
            };
        }
        let mut submit = RknpuSubmit {
            flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK,
            timeout: 6000,
            task_start: 0,
            task_number: n as u32,
            task_counter: 0,
            priority: 0,
            task_obj_addr: self.tasks.obj_addr(),
            iommu_domain_id: 0,
            reserved: 0,
            task_base_addr: 0,
            hw_elapse_time: 0,
            core_mask: 1,
            fence_fd: -1,
            subcore_task: subcore,
        };
        dev.submit(&mut submit)
    }

    /// Run pooling into a caller-provided NCHW f32 output slice.
    pub fn run_into(&mut self, dev: &Device, input: &[f32], out: &mut [f32]) -> io::Result<()> {
        let c = self.shape.channels;
        let h = self.shape.in_h;
        let w = self.shape.in_w;
        let plane = h * w;
        if input.len() != c * plane {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "PoolPlan: input len {} != C*H*W {}",
                    input.len(),
                    c * plane
                ),
            ));
        }
        if out.len() != self.out_len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("PoolPlan: output len {} != {}", out.len(), self.out_len()),
            ));
        }
        {
            let bytes = self.in_buf.as_mut_slice();
            let words = unsafe {
                std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut u16, bytes.len() / 2)
            };
            pack_nchw_f32(input, c, plane, self.geom.cpad, words);
        }
        self.in_buf.sync_to_device()?;
        self.submit(dev)?;
        self.out_buf.sync_from_device()?;
        unpack_c1hwc2_f32(
            self.out_buf.as_slice(),
            c,
            self.shape.out_h,
            self.shape.out_w,
            self.geom.cpad,
            &self.geom.corr,
            out,
        );
        Ok(())
    }

    /// Run pooling and return a fresh NCHW f32 output tensor.
    pub fn run(&mut self, dev: &Device, input: &[f32]) -> io::Result<Vec<f32>> {
        let mut out = vec![0f32; self.out_len()];
        self.run_into(dev, input, &mut out)?;
        Ok(out)
    }
}

#[inline]
fn out_dma_of(buf: &Buffer) -> u64 {
    buf.dma_addr()
}

/// One-shot generic NCHW f32 pooling on the RK3588 PPU.
///
/// For repeated calls / layers, keep a [`PoolPlan`] instead (this convenience
/// allocates device buffers per call).
pub fn pool_f32_nchw(
    dev: &Device,
    shape: PoolShape,
    method: PoolMethod,
    input: &[f32],
) -> io::Result<Vec<f32>> {
    let mut plan = PoolPlan::new(dev, shape, method)?;
    plan.run(dev, input)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(
        h: usize,
        w: usize,
        c: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pads: (usize, usize, usize, usize),
    ) -> PoolShape {
        let out_h = (h + pads.0 + pads.2 - kh) / sh + 1;
        let out_w = (w + pads.1 + pads.3 - kw) / sw + 1;
        PoolShape {
            in_h: h,
            in_w: w,
            channels: c,
            out_h,
            out_w,
            kernel_h: kh,
            kernel_w: kw,
            stride_h: sh,
            stride_w: sw,
            padding: pads,
        }
    }

    #[test]
    fn fp17_recip_encoding_is_accurate() {
        for k in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16] {
            let bits = fp17(1.0 / k as f64);
            let got = fp17_decode(bits);
            let want = 1.0 / k as f64;
            let rel = ((got - want) / want).abs();
            assert!(rel < 1.0 / 2048.0, "k={k} bits={bits:#x} got={got} rel={rel}");
        }
        // 1.0 must be exponent field 31, fraction zero.
        assert_eq!(fp17(1.0), 31 << 10);
        assert!((fp17_decode(fp17(1.0 / 8.0)) - 0.125).abs() < 1e-12);
    }

    #[test]
    fn geometry_strips_asymmetric_and_padded() {
        // 3x3 s2 pad1 at 128 -> 64: 64 output columns split into two 32-col strips.
        let s = shape(128, 128, 128, 3, 3, 2, 2, (1, 1, 1, 1));
        let g = build_pool_geom(&s, PoolMethod::Average).unwrap();
        assert_eq!(g.cpad, 128);
        assert_eq!(g.eff_bottom, 0);
        assert_eq!(g.strips.len(), 2);
        assert_eq!(g.strips[0].out_width, 32);
        assert_eq!(g.strips[0].pad_left, 1);
        assert_eq!(g.strips[0].pad_right, 0);
        assert_eq!(g.strips[0].notch, 32);
        assert_eq!(g.strips[1].out_start, 32);
        assert_eq!(g.strips[1].out_width, 32);
        assert_eq!(g.strips[1].pad_left, 0);
        assert_eq!(g.strips[1].notch, 32);
        assert_eq!(g.strips[1].in_start, 63);

        // 3x3 stride (1,2), 1x1 stride (1,2)/(1,4).
        let s = shape(16, 16, 8, 3, 3, 1, 2, (0, 0, 0, 0));
        let g = build_pool_geom(&s, PoolMethod::Max).unwrap();
        assert_eq!((s.out_h, s.out_w), (14, 7));
        assert_eq!(g.strips.len(), 1);
        assert_eq!(g.strips[0].in_width, 15); // last used x = 14
        let s = shape(8, 8, 8, 1, 1, 1, 4, (0, 0, 0, 0));
        let g = build_pool_geom(&s, PoolMethod::Max).unwrap();
        assert_eq!((s.out_h, s.out_w), (8, 2));
        assert_eq!(g.strips.len(), 1);

        // 8x8 / 4x4 non-overlap, no strips.
        let s = shape(16, 16, 24, 8, 8, 8, 8, (0, 0, 0, 0));
        let g = build_pool_geom(&s, PoolMethod::Average).unwrap();
        assert_eq!(g.strips.len(), 1);
        assert!(g.corr.is_empty(), "8x8 no-pad should need no correction");
        let s = shape(16, 16, 24, 4, 4, 4, 4, (0, 0, 0, 0));
        let g = build_pool_geom(&s, PoolMethod::Average).unwrap();
        assert_eq!(g.strips.len(), 1);
        assert!(g.corr.is_empty());

        // 5x5 strips at 16 output columns.
        let s = shape(8, 20, 8, 5, 5, 1, 1, (2, 2, 2, 2));
        let g = build_pool_geom(&s, PoolMethod::Max).unwrap();
        assert_eq!(s.out_w, 20);
        assert_eq!(g.strips.len(), 2);
        assert_eq!(g.strips[0].out_width, 10);
        assert_eq!(g.strips[0].in_width, 12); // balanced 10+10 output columns
        assert_eq!(g.strips[0].pad_left, 2);
        assert_eq!(g.strips[0].pad_right, 0);
        assert_eq!(g.strips[1].in_width, 12);
        assert_eq!(g.strips[1].pad_left, 0);
        assert_eq!(g.strips[1].pad_right, 2);
        assert_eq!(g.eff_bottom, 2);

        // Average padded correction differs on borders, 1 on interior.
        let s = shape(32, 32, 8, 3, 3, 2, 2, (1, 1, 1, 1));
        let g = build_pool_geom(&s, PoolMethod::Average).unwrap();
        assert!(!g.corr.is_empty());
        let w = s.out_w;
        let interior = g.corr[w + 1];
        let corner = g.corr[0];
        assert!((interior - 1.0).abs() < 0.01, "interior={interior}");
        assert!(corner > 2.0 && corner < 2.3, "corner={corner}");

        // Reject unstable geometry.
        assert!(build_pool_geom(&shape(8, 64, 8, 3, 3, 1, 2, (0, 0, 0, 0)), PoolMethod::Max).is_ok());
        assert!(build_pool_geom(&shape(16, 16, 8, 3, 3, 1, 4, (0, 0, 0, 0)), PoolMethod::Max).is_err());
    }

    #[test]
    fn register_encoding_and_strip_chain() {
        let s = shape(8, 64, 10, 3, 3, 1, 1, (1, 1, 1, 1));
        assert_eq!(s.out_w, 64);
        let method = PoolMethod::Average;
        let regs = make_pool_regs(&s, method, 0x1000, 0x2000);
        let decoded = |target: u64, addr: u64| -> u32 {
            for &q in &regs {
                if (q >> 48) == target && (q & 0xffff) == addr {
                    return ((q >> 16) & 0xffff_ffff) as u32;
                }
            }
            panic!("missing register {target:#x}:{addr:#x}");
        };
        assert_eq!(decoded(T_PPU, PPU_DATA_CUBE_IN_WIDTH), 63);
        assert_eq!(decoded(T_PPU, PPU_DATA_CUBE_OUT_WIDTH), 63);
        assert_eq!(decoded(T_PPU, PPU_DATA_CUBE_IN_CHANNEL), 9);
        assert_eq!(
            decoded(T_PPU, PPU_POOLING_KERNEL_CFG),
            (0 << 20) | (0 << 16) | (2 << 8) | 2
        );
        assert_eq!(
            decoded(T_PPU, PPU_POOLING_PADDING_CFG),
            (1 << 12) | (1 << 8) | (1 << 4) | 1
        );
        assert_eq!(decoded(T_PPU, PPU_OPERATION_MODE_CFG), 1 << 4);
        assert_eq!(decoded(T_PPU, PPU_RECIP_KERNEL_WIDTH), fp17(1.0 / 3.0));
        assert_eq!(decoded(T_PPU_RDMA, PPU_RDMA_SRC_LINE_STRIDE), 64 << 4);
        assert_eq!(decoded(T_PPU_RDMA, PPU_RDMA_SRC_SURF_STRIDE), 8 * 64 << 4);
        assert_eq!(decoded(T_PPU, PPU_DST_SURF_STRIDE), 8 * 64 << 4);
        assert_eq!(decoded(T_PC, PC_OPERATION_ENABLE), 0x60);

        // Strip geometry: 2 strips, each register body uses notch=32 and
        // offsets input/output addresses by atoms.
        let geom = build_pool_geom(&s, method).unwrap();
        assert_eq!(geom.strips.len(), 2);
        let spec0 = make_strip_spec(&s, &geom, &geom.strips[0], method, 0x1000, 0x2000);
        let b0 = make_pool_regs_body(&spec0);
        assert_eq!(b0.len(), 26); // average body words
        let op0 = b0
            .iter()
            .find(|&&q| (q >> 48) == T_PPU && (q & 0xffff) == PPU_OPERATION_MODE_CFG)
            .map(|&q| ((q >> 16) & 0xffff_ffff) as u32)
            .unwrap();
        assert_eq!(op0, (32 << 16) | (1 << 4));
        let spec1 = make_strip_spec(&s, &geom, &geom.strips[1], method, 0x1000, 0x2000);
        let b1 = make_pool_regs_body(&spec1);
        let src1 = b1
            .iter()
            .find(|&&q| (q >> 48) == T_PPU_RDMA && (q & 0xffff) == PPU_RDMA_SRC_BASE_ADDR)
            .map(|&q| ((q >> 16) & 0xffff_ffff) as u32)
            .unwrap();
        assert_eq!(src1, 0x1000 + 31 * 16);
        let dst1 = b1
            .iter()
            .find(|&&q| (q >> 48) == T_PPU && (q & 0xffff) == PPU_DST_BASE_ADDR)
            .map(|&q| ((q >> 16) & 0xffff_ffff) as u32)
            .unwrap();
        assert_eq!(dst1, 0x2000 + 32 * 16);

        // Max uses -inf padding value.
        let max_regs = make_pool_regs(&s, PoolMethod::Max, 0x1000, 0x2000);
        let pv = max_regs
            .iter()
            .find(|&&q| (q >> 48) == T_PPU && (q & 0xffff) == PPU_PADDING_VALUE_1_CFG)
            .map(|&q| ((q >> 16) & 0xffff_ffff) as u32)
            .unwrap();
        assert_eq!(pv, 0x0000_fc00);
    }

    #[test]
    fn pack_unpack_multi_surface_and_tail() {
        let (c, h, w) = (13usize, 5usize, 7usize);
        let plane = h * w;
        let cpad = c.div_ceil(8) * 8;
        let input: Vec<f32> = (0..c * plane)
            .map(|i| ((i % 37) as f32 - 18.0) * 0.25)
            .collect();
        let mut packed = vec![0u16; cpad * plane];
        pack_nchw_f32(&input, c, plane, cpad, &mut packed);
        // Tail lanes stay zero.
        for p in 0..plane {
            for l in 5..8 {
                assert_eq!(packed[plane * 8 + p * 8 + l], 0);
            }
        }
        let raw = unsafe {
            std::slice::from_raw_parts(packed.as_ptr() as *const u8, packed.len() * 2)
        };
        let mut out = vec![0f32; c * plane];
        unpack_c1hwc2_f32(raw, c, h, w, cpad, &[], &mut out);
        for (i, (&a, &b)) in input.iter().zip(out.iter()).enumerate() {
            let expect = to_f32(from_f32(a));
            assert_eq!(b, expect, "i={i}");
        }
        // Correction multiplication applies per pixel.
        let corr: Vec<f32> = (0..plane).map(|p| 1.0 + p as f32 * 0.01).collect();
        let mut out2 = vec![0f32; c * plane];
        unpack_c1hwc2_f32(raw, c, h, w, cpad, &corr, &mut out2);
        for ch in 0..c {
            for p in 0..plane {
                let expect = out[ch * plane + p] * corr[p];
                assert!((out2[ch * plane + p] - expect).abs() < 1e-6);
            }
        }
    }

    fn cpu_ref_pool(shape: &PoolShape, method: PoolMethod, input: &[f32]) -> Vec<f32> {
        let (c, h, w) = (shape.channels, shape.in_h, shape.in_w);
        let (oh, ow) = (shape.out_h, shape.out_w);
        let (pt, _pr, _pb, pl) = shape.padding;
        let mut out = vec![0f32; c * oh * ow];
        for ch in 0..c {
            for oy in 0..oh {
                for ox in 0..ow {
                    let mut sum = 0f64;
                    let mut cnt = 0usize;
                    let mut best = f32::NEG_INFINITY;
                    let mut worst = f32::INFINITY;
                    for ky in 0..shape.kernel_h {
                        let iy = (oy * shape.stride_h + ky) as isize - pt as isize;
                        if iy < 0 || iy >= h as isize {
                            continue;
                        }
                        for kx in 0..shape.kernel_w {
                            let ix = (ox * shape.stride_w + kx) as isize - pl as isize;
                            if ix < 0 || ix >= w as isize {
                                continue;
                            }
                            let v = input[(ch * h + iy as usize) * w + ix as usize];
                            sum += v as f64;
                            cnt += 1;
                            best = best.max(v);
                            worst = worst.min(v);
                        }
                    }
                    out[(ch * oh + oy) * ow + ox] = match method {
                        PoolMethod::Average => {
                            if cnt == 0 {
                                0.0
                            } else {
                                (sum / cnt as f64) as f32
                            }
                        }
                        PoolMethod::Max => best,
                        PoolMethod::Min => worst,
                    };
                }
            }
        }
        out
    }

    fn run_npu_case(
        dev: &Device,
        name: &str,
        shape: PoolShape,
        method: PoolMethod,
        input: &[f32],
        avg_tol: f32,
    ) {
        let want = cpu_ref_pool(&shape, method, input);
        let mut plan = PoolPlan::new(dev, shape, method).expect(name);
        // Run twice, changing the input, to exercise persistent buffer reuse.
        let got = plan.run(dev, input).expect(name);
        let scaled: Vec<f32> = input.iter().map(|&v| v * 0.5).collect();
        let got2 = plan.run(dev, &scaled).expect(name);
        let want2: Vec<f32> = want.iter().map(|&v| v * 0.5).collect();
        let mut max_diff = 0f32;
        for (g, w) in got.iter().zip(want.iter()) {
            max_diff = max_diff.max((g - w).abs());
        }
        let tol = if method == PoolMethod::Average { avg_tol } else { 0.0 };
        assert!(
            max_diff <= tol,
            "{name}: max_diff={max_diff} > {tol}"
        );
        let mut max_diff2 = 0f32;
        for (g, w) in got2.iter().zip(want2.iter()) {
            max_diff2 = max_diff2.max((g - w).abs());
        }
        assert!(
            max_diff2 <= tol,
            "{name} (reuse): max_diff={max_diff2} > {tol}"
        );
        eprintln!("{name}: max_diff={max_diff} reuse={max_diff2}");
    }

    #[test]
    fn npu_pool_f32_matches_cpu() {
        let Ok(dev) = Device::open_default() else {
            return;
        };
        let seq = |n: usize, plane: usize| -> Vec<f32> {
            (0..n * plane)
                .map(|i| ((i * 11 % 41) as f32 - 20.0) * 0.25)
                .collect()
        };

        // Basic max/avg/min and asymmetric strides.
        let s = shape(8, 8, 8, 2, 2, 1, 1, (0, 0, 0, 0));
        run_npu_case(&dev, "max k2s1", s, PoolMethod::Max, &seq(s.channels, s.in_h * s.in_w), 0.0);
        run_npu_case(&dev, "avg k2s1", s, PoolMethod::Average, &seq(s.channels, s.in_h * s.in_w), 0.01);
        run_npu_case(&dev, "min k2s1", s, PoolMethod::Min, &seq(s.channels, s.in_h * s.in_w), 0.0);

        let s = shape(16, 16, 8, 3, 3, 1, 2, (0, 0, 0, 0));
        run_npu_case(&dev, "max 3x3 s(1,2)", s, PoolMethod::Max, &seq(s.channels, s.in_h * s.in_w), 0.0);
        run_npu_case(&dev, "avg 3x3 s(1,2)", s, PoolMethod::Average, &seq(s.channels, s.in_h * s.in_w), 0.01);

        for sw in [2usize, 4] {
            let s = shape(8, 8, 8, 1, 1, 1, sw, (0, 0, 0, 0));
            run_npu_case(&dev, "max 1x1 s(1,sw)", s, PoolMethod::Max, &seq(s.channels, 64), 0.0);
            run_npu_case(&dev, "avg 1x1 s(1,sw)", s, PoolMethod::Average, &seq(s.channels, 64), 0.01);
        }

        // Padded 3x3 stride2 (PP-LiteSeg style, exclude padding) and
        // all-negative max padding.
        let s = shape(32, 32, 8, 3, 3, 2, 2, (1, 1, 1, 1));
        let neg: Vec<f32> = seq(s.channels, 32 * 32)
            .into_iter()
            .map(|v| -v.abs() - 0.5)
            .collect();
        run_npu_case(&dev, "max k3s2 p1 negative", s, PoolMethod::Max, &neg, 0.0);
        run_npu_case(&dev, "avg k3s2 p1", s, PoolMethod::Average, &seq(s.channels, 32 * 32), 0.02);

        // Non-multiple channels/tail lanes + padded average.
        let s = shape(24, 24, 13, 3, 3, 2, 2, (1, 1, 1, 1));
        run_npu_case(&dev, "avg c13 k3s2 p1", s, PoolMethod::Average, &seq(s.channels, 24 * 24), 0.02);

        // Non-overlap 8x8 / 4x4.
        for (k, c) in [(8usize, 24usize), (4, 16)] {
            let s = shape(16, 16, c, k, k, k, k, (0, 0, 0, 0));
            run_npu_case(&dev, "max nonoverlap", s, PoolMethod::Max, &seq(s.channels, 16 * 16), 0.0);
            run_npu_case(&dev, "avg nonoverlap", s, PoolMethod::Average, &seq(s.channels, 16 * 16), 0.01);
        }

        // Wide output requiring PPU strips (notch writeback), max + padded avg.
        let s = shape(8, 64, 16, 3, 3, 1, 1, (1, 1, 1, 1));
        run_npu_case(&dev, "max k3s1 p1 strips", s, PoolMethod::Max, &seq(s.channels, 8 * 64), 0.0);
        run_npu_case(&dev, "avg k3s1 p1 strips", s, PoolMethod::Average, &seq(s.channels, 8 * 64), 0.02);
        let s = shape(8, 20, 8, 5, 5, 1, 1, (2, 2, 2, 2));
        run_npu_case(&dev, "max k5s1 p2 strips", s, PoolMethod::Max, &seq(s.channels, 8 * 20), 0.0);
        run_npu_case(&dev, "avg k5s1 p2 strips", s, PoolMethod::Average, &seq(s.channels, 8 * 20), 0.02);

        // Global 16x16 kernel.
        let s = shape(16, 16, 8, 16, 16, 16, 16, (0, 0, 0, 0));
        run_npu_case(&dev, "avg global 16x16", s, PoolMethod::Average, &seq(8, 256), 0.02);
    }

}
