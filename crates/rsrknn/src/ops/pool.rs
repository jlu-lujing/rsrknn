//! FP16 pooling on the RK3588 PPU.
//!
//! Data layout is atom-major: `(H, W, 8)` binary16 with the active channels in
//! the first `channels` lanes (16-byte atoms).

use std::io;

use crate::device::Device;
use crate::ioctl::*;

const FP16_BYTES: usize = 2;
const ATOM_CHANNELS: usize = 8;

const T_PPU: u64 = 0x4001;
const T_PPU_RDMA: u64 = 0x8001;
const T_PC: u64 = 0x0081;

const PC_OPERATION_ENABLE: u64 = 0x0008;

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

/// Encode a positive finite value in the PPU FP17 format (1.9-ish HLS float).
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

/// `frexp`: returns (fraction in [0.5, 1), exponent e) with `x = f * 2^e`.
fn frexp(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let (frac_bits, e) = if exp == 0 {
        let y = x * 2f64.powi(64);
        let b = y.to_bits();
        (b & 0x000f_ffff_ffff_ffff, ((b >> 52) & 0x7ff) as i32 - 1023 - 64)
    } else {
        (bits & 0x000f_ffff_ffff_ffff, exp - 1023)
    };
    let significand = 0.5 + (frac_bits as f64) / 18446744073709551616.0; // 2^64
    (significand, e + 1)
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
    let index_add = out_area;

    let ppu_pointer = (1 << 3) | (1 << 2) | (1 << 1);
    let method_bits = match method {
        PoolMethod::Average => 0u32,
        PoolMethod::Max => 1,
        PoolMethod::Min => 2,
    };
    let operation_mode = (1 << 4) | method_bits;
    let kernel_cfg = (((shape.stride_h - 1) << 20)
        | ((shape.stride_w - 1) << 16)
        | ((shape.kernel_h - 1) << 8)
        | (shape.kernel_w - 1)) as u32;
    let padding_cfg = ((pad_bottom << 12) | (pad_right << 8) | (pad_top << 4) | pad_left) as u32;

    let mut commands = vec![
        e(T_PPU, PPU_S_POINTER, ppu_pointer),
        e(T_PPU_RDMA, PPU_RDMA_S_POINTER, ppu_pointer),
        e(T_PPU, PPU_DATA_CUBE_IN_WIDTH, (shape.in_w - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_IN_HEIGHT, (shape.in_h - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_IN_CHANNEL, (shape.channels - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_OUT_WIDTH, (shape.out_w - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_OUT_HEIGHT, (shape.out_h - 1) as u32),
        e(T_PPU, PPU_DATA_CUBE_OUT_CHANNEL, (shape.channels - 1) as u32),
        e(T_PPU, PPU_OPERATION_MODE_CFG, operation_mode),
        e(T_PPU, PPU_POOLING_KERNEL_CFG, kernel_cfg),
    ];
    if method == PoolMethod::Average {
        commands.push(e(
            T_PPU,
            PPU_RECIP_KERNEL_WIDTH,
            fp17(1.0 / shape.kernel_w as f64),
        ));
        commands.push(e(
            T_PPU,
            PPU_RECIP_KERNEL_HEIGHT,
            fp17(1.0 / shape.kernel_h as f64),
        ));
    }
    commands.extend([
        e(T_PPU, PPU_POOLING_PADDING_CFG, padding_cfg),
        e(T_PPU, PPU_PADDING_VALUE_1_CFG, 0),
        e(T_PPU, PPU_PADDING_VALUE_2_CFG, 0),
        e(T_PPU, PPU_DST_BASE_ADDR, out_dma as u32),
        e(T_PPU, PPU_DST_SURF_STRIDE, (out_area as u32) << 4),
        e(T_PPU, PPU_DATA_FORMAT, ((index_add as u32) << 4) | PRECISION_FP16),
        e(T_PPU, PPU_MISC_CTRL, 3),
        e(T_PPU_RDMA, PPU_RDMA_CUBE_IN_WIDTH, (shape.in_w - 1) as u32),
        e(T_PPU_RDMA, PPU_RDMA_CUBE_IN_HEIGHT, (shape.in_h - 1) as u32),
        e(T_PPU_RDMA, PPU_RDMA_CUBE_IN_CHANNEL, (shape.channels - 1) as u32),
        e(T_PPU_RDMA, PPU_RDMA_SRC_BASE_ADDR, in_dma as u32),
        e(T_PPU_RDMA, PPU_RDMA_SRC_LINE_STRIDE, (shape.in_w as u32) << 4),
        e(
            T_PPU_RDMA,
            PPU_RDMA_SRC_SURF_STRIDE,
            ((shape.in_h * shape.in_w) as u32) << 4,
        ),
        e(T_PPU_RDMA, PPU_RDMA_DATA_FORMAT, RDMA_WIDTH_INT16),
        e(T_PPU_RDMA, PPU_RDMA_OPERATION_ENABLE, 1),
        e(T_PC, PC_OPERATION_ENABLE, POOL_ENABLE_MASK),
    ]);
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
