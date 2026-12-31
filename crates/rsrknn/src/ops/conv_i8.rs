//! Int8 Conv2D on the RK3588 NPU (CNA → CORE → DPU), dense (groups = 1),
//! batch 1, with on-chip OUT_CVT requantization to int8.
//!
//! Register program follows the validated RK3588 direct int8 program from
//! rocket-userspace / Mesa (`gen_conv2d_int8` with `int8_out=1`) and the
//! register notes in rockchip-npu-notes:
//! - feature cube C2=16 (`[ic1][H][W][16]`), weight cube oc-group 32 / ic-group 32
//! - int8 in/proc, int8 out with `size_e=1`, `SURF_ADD = out_ws*2`
//! - folded per-OC int32 bias added by BS ALU via BRDMA, CPEND `-w_zp`,
//!   OUT_CVT `round_half_even(acc*MUL >> SHIFT) + out_zp` saturated to int8
//! - `QD_EN=1` (required by the requant writer), int8 feature DMA slack bank
//!   (`data_bank = ceil(feature_bytes/32K) + 1`)
//!
//! This is the kernel layer; graph-level quantization / FastPlan integration
//! comes on top of it.

use std::io;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::ioctl::*;
use crate::ops::conv::Conv2dShape;

const CBUF_BANK_SIZE: usize = 32768;
const RK_CBUF_BANKS: usize = 12;
const PC_CHAIN_TAIL_QWORDS: usize = 4;

const T_CNA: u64 = 0x0201;
const T_CORE: u64 = 0x0801;
const T_DPU: u64 = 0x1001;
const T_RDMA: u64 = 0x2001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;

const PC_OPERATION_ENABLE: u64 = 0x0008;
const PC_BASE_ADDRESS: u64 = 0x0010;
const PC_REGISTER_AMOUNTS: u64 = 0x0014;

// DPU
const DPU_S_POINTER: u64 = 0x4004;
const DPU_FEATURE_MODE_CFG: u64 = 0x400c;
const DPU_DATA_FORMAT: u64 = 0x4010;
const DPU_DST_BASE_ADDR: u64 = 0x4020;
const DPU_DST_SURF_STRIDE: u64 = 0x4024;
const DPU_DATA_CUBE_WIDTH: u64 = 0x4030;
const DPU_DATA_CUBE_HEIGHT: u64 = 0x4034;
const DPU_DATA_CUBE_NOTCH: u64 = 0x4038;
const DPU_DATA_CUBE_CHANNEL: u64 = 0x403c;
const DPU_BS_CFG: u64 = 0x4040;
const DPU_BS_ALU_CFG: u64 = 0x4044;
const DPU_BS_MUL_CFG: u64 = 0x4048;
const DPU_BS_RELUX_CMP: u64 = 0x404c;
const DPU_BS_OW_CFG: u64 = 0x4050;
const DPU_BS_OW_OP: u64 = 0x4054;
const DPU_WDMA_SIZE_0: u64 = 0x4058;
const DPU_WDMA_SIZE_1: u64 = 0x405c;
const DPU_BN_CFG: u64 = 0x4060;
const DPU_BN_ALU_CFG: u64 = 0x4064;
const DPU_BN_MUL_CFG: u64 = 0x4068;
const DPU_BN_RELUX_CMP: u64 = 0x406c;
const DPU_EW_CFG: u64 = 0x4070;
const DPU_EW_CVT_OFFSET: u64 = 0x4074;
const DPU_EW_CVT_SCALE_VALUE: u64 = 0x4078;
const DPU_EW_RELUX_CMP: u64 = 0x407c;
const DPU_OUT_CVT_OFFSET: u64 = 0x4080;
const DPU_OUT_CVT_SCALE: u64 = 0x4084;
const DPU_OUT_CVT_SHIFT: u64 = 0x4088;
const DPU_SURFACE_ADD: u64 = 0x40c0;
const DPU_40C4: u64 = 0x40c4;

// DPU RDMA
const RDMA_S_POINTER: u64 = 0x5004;
const RDMA_DATA_CUBE_WIDTH: u64 = 0x500c;
const RDMA_DATA_CUBE_HEIGHT: u64 = 0x5010;
const RDMA_DATA_CUBE_CHANNEL: u64 = 0x5014;
const RDMA_SRC_BASE_ADDR: u64 = 0x5018;
const RDMA_BRDMA_CFG: u64 = 0x501c;
const RDMA_BS_BASE_ADDR: u64 = 0x5020;
const RDMA_NRDMA_CFG: u64 = 0x5028;
const RDMA_BN_BASE_ADDR: u64 = 0x502c;
const RDMA_ERDMA_CFG: u64 = 0x5034;
const RDMA_EW_BASE_ADDR: u64 = 0x5038;
const RDMA_EW_SURF_STRIDE: u64 = 0x5040;
const RDMA_FEATURE_MODE_CFG: u64 = 0x5044;
const RDMA_SRC_DMA_CFG: u64 = 0x5048;
const RDMA_SURF_NOTCH: u64 = 0x504c;
const RDMA_PAD_CFG: u64 = 0x5064;
const RDMA_WEIGHT: u64 = 0x5068;
const RDMA_EW_SURF_NOTCH: u64 = 0x506c;

// CNA
const CNA_CONV_CON1: u64 = 0x100c;
const CNA_CONV_CON2: u64 = 0x1010;
const CNA_CONV_CON3: u64 = 0x1014;
const CNA_DATA_SIZE0: u64 = 0x1020;
const CNA_DATA_SIZE1: u64 = 0x1024;
const CNA_DATA_SIZE2: u64 = 0x1028;
const CNA_DATA_SIZE3: u64 = 0x102c;
const CNA_WEIGHT_SIZE0: u64 = 0x1030;
const CNA_WEIGHT_SIZE1: u64 = 0x1034;
const CNA_WEIGHT_SIZE2: u64 = 0x1038;
const CNA_CBUF_CON0: u64 = 0x1040;
const CNA_CBUF_CON1: u64 = 0x1044;
const CNA_CVT_CON0: u64 = 0x104c;
const CNA_CVT_CON1: u64 = 0x1050;
const CNA_CVT_CON2: u64 = 0x1054;
const CNA_CVT_CON3: u64 = 0x1058;
const CNA_CVT_CON4: u64 = 0x105c;
const CNA_PAD_CON0: u64 = 0x1068;
const CNA_PAD_CON1: u64 = 0x1184;
const CNA_FEATURE_DATA_ADDR: u64 = 0x1070;
const CNA_DMA_CON0: u64 = 0x1078;
const CNA_DMA_CON1: u64 = 0x107c;
const CNA_DMA_CON2: u64 = 0x1080;
const CNA_FC_DATA_SIZE0: u64 = 0x1084;
const CNA_FC_DATA_SIZE1: u64 = 0x1088;
const CNA_DCOMP_ADDR0: u64 = 0x1110;
const CNA_CVT_CON5: u64 = 0x1180;

// CORE
const CORE_MISC_CFG: u64 = 0x3010;
const CORE_DATAOUT_SIZE_0: u64 = 0x3014;
const CORE_DATAOUT_SIZE_1: u64 = 0x3018;
const CORE_RESERVED_3030: u64 = 0x3030;

#[inline]
fn e(target: u64, addr: u64, value: u32) -> u64 {
    (target << 48) | (((value as u64) & 0xffff_ffff) << 16) | (addr & 0xffff)
}

#[inline]
fn div_ceil(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

#[inline]
fn align_up(x: usize, align: usize) -> usize {
    div_ceil(x, align) * align
}

/// Per-tensor int8 quantization parameters for one conv.
#[derive(Debug, Clone, Copy)]
pub struct I8Quant {
    pub in_zp: i32,
    pub w_zp: i32,
    pub out_zp: i32,
    pub in_scale: f32,
    pub w_scale: f32,
    pub out_scale: f32,
}

/// QNNPACK derivation of the OUT_CVT `(MUL, SHIFT)` pair (keeps the 0x8000 carry:
/// MUL is a positive 15-bit multiplier, 0x4000..0x7fff).
pub fn out_cvt_pair(scale: f32) -> (u16, u32) {
    let bits = scale.to_bits();
    let mut m = ((1u32 << 14) | ((bits >> 9) & 0x3fff)) + 1;
    let mut s = (127 + 31 - 32) - (bits >> 23) + 16 - 1;
    if m == (1 << 15) {
        if s != 0 {
            m = 1 << 14;
            s -= 1;
        } else {
            m = 0x7fff;
        }
    }
    (m as u16, s)
}

/// Host model of the DPU integer converter: `sat8(rne(acc*MUL >> SHIFT) + out_zp)`.
pub fn requant_i8(acc: i64, mul: u16, shift: u32, out_zp: i32) -> i8 {
    let p = acc * mul as i64;
    let mut v = if shift > 0 {
        let half = 1i64 << (shift - 1);
        let mut q = (p + half) >> shift;
        if (p & ((1i64 << shift) - 1)) == half && (q & 1) != 0 {
            q -= 1;
        }
        q
    } else {
        p
    };
    v += out_zp as i64;
    v.clamp(-128, 127) as i8
}

/// Conv2d shape constraints for this single-task dense int8 kernel.
fn check_shape(s: &Conv2dShape) -> io::Result<()> {
    if s.groups != 1 || s.is_depthwise() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "conv_i8: only dense conv (groups == 1) is implemented",
        ));
    }
    if s.kh == 0 || s.kw == 0 || s.out_c == 0 || s.in_c == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "conv_i8: empty shape"));
    }
    if s.pad_top > 15 || s.pad_left > 15 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "conv_i8: pad_top/pad_left exceed 4-bit CNA field",
        ));
    }
    Ok(())
}

/// Pack int8 NCHW features into the C2=16 cube with spatial padding and channel
/// padding to a multiple of 32. Spatial border = in_zp on real channels; padded
/// channels are 0 (so CPEND `-w_zp * sum` stays exact for asymmetric weights).
/// Returns (cube, padded_h_j, padded_w, ic_padded).
fn pack_input_i8(
    s: &Conv2dShape,
    input: &[i8],
    in_zp: i32,
    icp: usize,
    hw_pad: bool,
) -> io::Result<(Vec<i8>, usize, usize, usize)> {
    assert_eq!(input.len(), s.in_c * s.in_h * s.in_w);
    let ih = if hw_pad { s.in_h } else { s.padded_in_h() };
    let iw = if hw_pad { s.in_w } else { s.padded_in_w() };
    let ih_j = ih.max(4);
    let c1 = icp / 16;
    let mut cube = vec![0i8; c1 * ih_j * iw * 16];
    let zp = in_zp as i8;
    let (pt, pl) = if hw_pad { (0usize, 0usize) } else { (s.pad_top, s.pad_left) };
    for c in 0..s.in_c {
        let g = c / 16;
        let lane = c % 16;
        for y in 0..ih_j {
            let sy = y as isize - pt as isize;
            for x in 0..iw {
                let sx = x as isize - pl as isize;
                let in_bounds = y < ih
                    && sy >= 0
                    && sy < s.in_h as isize
                    && sx >= 0
                    && sx < s.in_w as isize;
                let v = if in_bounds {
                    input[(c * s.in_h + sy as usize) * s.in_w + sx as usize]
                } else if y < ih {
                    zp
                } else {
                    0
                };
                let idx = ((g * ih_j + y) * iw + x) * 16 + lane;
                cube[idx] = v;
            }
        }
    }
    Ok((cube, ih_j, iw, icp))
}

/// Pack int8 OIHW weights into the conv weight cube: oc-group 32, ic-group 32,
/// kernel window between the channel groups, padded with zero kernels/channels.
fn pack_weights_i8(s: &Conv2dShape, weight: &[i8], icp: usize, ocp: usize) -> Vec<i8> {
    let kh = s.kh;
    let kw = s.kw;
    let n_ic = icp / 32;
    let mut out = vec![0i8; ocp * icp * kh * kw];
    for oc in 0..s.out_c {
        for ic in 0..s.in_c {
            for y in 0..kh {
                for x in 0..kw {
                    let src = ((oc * s.in_c + ic) * kh + y) * kw + x;
                    let idx = ((((oc / 32) * n_ic + ic / 32) * kh + y) * kw + x) * 1024
                        + (oc % 32) * 32
                        + (ic % 32);
                    out[idx] = weight[src];
                }
            }
        }
    }
    out
}

/// Folded per-channel bias `A[oc] = bias[oc] - in_zp * sum_k (w - w_zp)`.
/// `weight` is the original `[out_c][in_c][kh][kw]` slice.
fn folded_bias_i8(s: &Conv2dShape, weight: &[i8], bias: &[i32], q: &I8Quant) -> Vec<i32> {
    let mut a = vec![0i32; s.out_c];
    let k = s.in_c * s.kh * s.kw;
    for oc in 0..s.out_c {
        let mut sw: i64 = 0;
        let base = oc * k;
        for &w in &weight[base..base + k] {
            sw += w as i64 - q.w_zp as i64;
        }
        let v = bias.get(oc).copied().unwrap_or(0) as i64 - q.in_zp as i64 * sw;
        a[oc] = v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }
    a
}

/// Build the register program for one dense int8 direct conv task.
#[allow(clippy::too_many_arguments)]
fn make_regs_i8(
    s: &Conv2dShape,
    in_dma: u64,
    wt_dma: u64,
    out_dma: u64,
    bias_dma: u64,
    ih_j: usize,
    iwp: usize,
    icp: usize,
    ocp: usize,
    q: &I8Quant,
    pad_top: usize,
    pad_left: usize,
) -> Vec<u64> {
    let out_h = s.out_h();
    let out_w = s.out_w();
    let kh = s.kh;
    let kw = s.kw;
    let out_ws = out_h * out_w; // compact 16-channel-plane stride in atoms
    let feature_bytes = iwp * ih_j * icp;
    let fd_banks = div_ceil(feature_bytes, CBUF_BANK_SIZE);
    let data_bank = (fd_banks + 1).min(RK_CBUF_BANKS - 1) as u32;
    let weight_bank = (RK_CBUF_BANKS as u32) - data_bank;
    let weight_per_kernel = kw * kh * icp;
    let weight_total = weight_per_kernel * ocp;
    let _ = weight_bank;
    let line_stride = (iwp * 4) as u32;
    let surf_stride = (iwp * (ih_j.saturating_sub(4))) as u32;
    let data_entries = div_ceil(iwp * icp, 64) as u32;
    let grains = (ih_j + 1).min(1023) as u32;
    let (mul, shift) = out_cvt_pair((q.in_scale * q.w_scale) / q.out_scale);
    let pad_byte = (q.in_zp as i8 as u8) as u32;
    let pad_word = pad_byte * 0x0101_0101;
    let ow_op = ((-q.w_zp) as i32 & 0xffff) as u32;

    let mut regs = vec![
        e(T_DPU, DPU_S_POINTER, 0x0e),
        e(T_RDMA, RDMA_S_POINTER, 0),
        e(T_CNA, CNA_CONV_CON1, 0), // int8 in/proc, dense conv_mode 0
        e(T_CNA, CNA_CONV_CON2, grains << 4),
        e(
            T_CNA,
            CNA_CONV_CON3,
            ((s.stride_h as u32) << 3) | s.stride_w as u32,
        ),
        e(
            T_CNA,
            CNA_DATA_SIZE0,
            ((iwp as u32) << 16) | ih_j as u32,
        ),
        e(
            T_CNA,
            CNA_DATA_SIZE1,
            (((s.in_c - 1) as u32) << 16) | icp as u32,
        ),
        e(T_CNA, CNA_DATA_SIZE2, out_w as u32),
        e(T_CNA, CNA_DATA_SIZE3, (out_w * out_h) as u32),
        e(T_CNA, CNA_WEIGHT_SIZE0, weight_total as u32),
        e(T_CNA, CNA_WEIGHT_SIZE1, weight_per_kernel as u32),
        e(
            T_CNA,
            CNA_WEIGHT_SIZE2,
            ((kw as u32) << 24) | ((kh as u32) << 16) | ocp as u32,
        ),
        e(
            T_CNA,
            CNA_CBUF_CON0,
            (weight_bank << 4) | data_bank,
        ),
        e(T_CNA, CNA_CBUF_CON1, data_entries),
        // int8 signed input: DATA_SIGN(1) | CVT_TYPE(1) | CVT_BYPASS(1)
        e(T_CNA, CNA_CVT_CON0, 0x0b),
        e(T_CNA, CNA_CVT_CON1, 1 << 16),
        e(T_CNA, CNA_CVT_CON2, 1 << 16),
        e(T_CNA, CNA_CVT_CON3, 1 << 16),
        e(T_CNA, CNA_CVT_CON4, 1 << 16),
        e(
            T_CNA,
            CNA_PAD_CON0,
            ((pad_left as u32 & 0xf) << 4) | (pad_top as u32 & 0xf),
        ),
        e(T_CNA, CNA_PAD_CON1, pad_word),
        e(T_CNA, CNA_FEATURE_DATA_ADDR, in_dma as u32),
        e(T_CNA, CNA_DMA_CON0, (15 << 16) | 15),
        e(T_CNA, CNA_DMA_CON1, line_stride),
        e(T_CNA, CNA_DMA_CON2, surf_stride),
        e(T_CNA, CNA_FC_DATA_SIZE0, ((iwp as u32) << 16) | ih_j as u32),
        e(T_CNA, CNA_FC_DATA_SIZE1, icp as u32),
        e(T_CNA, CNA_DCOMP_ADDR0, wt_dma as u32),
        e(T_CNA, CNA_CVT_CON5, 0),
        // int8 precision 0, QD_EN=1 (requant writer requires it), dense
        e(T_CORE, CORE_MISC_CFG, 1),
        e(
            T_CORE,
            CORE_DATAOUT_SIZE_0,
            (((out_h - 1) as u32) << 16) | (out_w - 1) as u32,
        ),
        e(T_CORE, CORE_DATAOUT_SIZE_1, (ocp - 1) as u32),
        e(T_CORE, CORE_RESERVED_3030, 0),
        e(T_DPU, DPU_FEATURE_MODE_CFG, (15 << 5) | (2 << 1)),
        e(T_DPU, DPU_DATA_FORMAT, 0), // int8 in/proc/out
        e(T_DPU, DPU_DST_BASE_ADDR, out_dma as u32),
        e(T_DPU, DPU_DST_SURF_STRIDE, ((out_ws as u32) << 4)),
        e(T_DPU, DPU_DATA_CUBE_WIDTH, (out_w - 1) as u32),
        e(T_DPU, DPU_DATA_CUBE_HEIGHT, (out_h - 1) as u32),
        e(T_DPU, DPU_DATA_CUBE_NOTCH, 0),
        e(
            T_DPU,
            DPU_DATA_CUBE_CHANNEL,
            (((ocp - 1) as u32) << 16) | (ocp - 1) as u32,
        ),
        e(T_DPU, DPU_BS_CFG, 0x20150),
        e(T_DPU, DPU_BS_ALU_CFG, 0),
        e(T_DPU, DPU_BS_MUL_CFG, 0),
        e(T_DPU, DPU_BS_RELUX_CMP, 0),
        // size_e=1 (int8 direct output), OD_BYPASS=0, OW_SRC=0
        e(T_DPU, DPU_BS_OW_CFG, (1 << 8) | (1 << 5) | (1 << 2)),
        e(T_DPU, DPU_BS_OW_OP, ow_op),
        e(T_DPU, DPU_WDMA_SIZE_0, (ocp - 1) as u32),
        e(
            T_DPU,
            DPU_WDMA_SIZE_1,
            (((out_h - 1) as u32) << 16) | (out_w - 1) as u32,
        ),
        e(T_DPU, DPU_BN_CFG, 0x53),
        e(T_DPU, DPU_BN_ALU_CFG, 0),
        e(T_DPU, DPU_BN_MUL_CFG, 0),
        e(T_DPU, DPU_BN_RELUX_CMP, 0),
        e(T_DPU, DPU_EW_CFG, 0x383),
        e(T_DPU, DPU_EW_CVT_OFFSET, 0),
        e(T_DPU, DPU_EW_CVT_SCALE_VALUE, 1),
        e(T_DPU, DPU_EW_RELUX_CMP, 0),
        e(T_DPU, DPU_OUT_CVT_OFFSET, q.out_zp as u32),
        e(T_DPU, DPU_OUT_CVT_SCALE, mul as u32),
        e(T_DPU, DPU_OUT_CVT_SHIFT, shift),
        e(T_DPU, DPU_SURFACE_ADD, (out_ws as u32 * 2) << 4),
        e(T_DPU, DPU_40C4, 0),
        e(T_RDMA, RDMA_DATA_CUBE_WIDTH, (out_w - 1) as u32),
        e(T_RDMA, RDMA_DATA_CUBE_HEIGHT, (out_h - 1) as u32),
        e(T_RDMA, RDMA_DATA_CUBE_CHANNEL, (ocp - 1) as u32),
        e(T_RDMA, RDMA_SRC_BASE_ADDR, 0),
        e(T_RDMA, RDMA_BRDMA_CFG, 2), // BRDMA_DATA_USE = 1: per-channel int32 bias
        e(T_RDMA, RDMA_BS_BASE_ADDR, bias_dma as u32),
        e(T_RDMA, RDMA_NRDMA_CFG, 0),
        e(T_RDMA, RDMA_BN_BASE_ADDR, 0),
        e(T_RDMA, RDMA_ERDMA_CFG, 1),
        e(T_RDMA, RDMA_EW_BASE_ADDR, 0),
        e(T_RDMA, RDMA_EW_SURF_STRIDE, 0),
        // int8 in/proc precision 0, burst 15, MRDMA disabled, dense conv mode
        e(T_RDMA, RDMA_FEATURE_MODE_CFG, 15 << 11 | 1 << 4),
        e(T_RDMA, RDMA_SRC_DMA_CFG, 0),
        e(T_RDMA, RDMA_SURF_NOTCH, 0),
        e(T_RDMA, RDMA_PAD_CFG, 0),
        e(T_RDMA, RDMA_WEIGHT, 0x01010101),
        e(T_RDMA, RDMA_EW_SURF_NOTCH, 0),
    ];
    let _ = &mut regs;
    regs
}

fn write_i8_slice(buf: &mut Buffer, data: &[i8]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len()) };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn write_i32_slice(buf: &mut Buffer, data: &[i32]) {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
    };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn write_u64_slice(buf: &mut Buffer, data: &[u64]) {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8)
    };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn write_regcmd_task(
    words: &mut [u64],
    regs: &[u64],
    regcmd_dma: u64,
    enable: u64,
) {
    words[..regs.len()].copy_from_slice(regs);
    let tail: [u64; 4] = [
        e(T_PC_REG, PC_BASE_ADDRESS, 0),
        e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
        e(T_VERSION, 0, 0),
        enable,
    ];
    words[regs.len()..regs.len() + 4].copy_from_slice(&tail);
    let _ = regcmd_dma;
}

/// Run one dense int8 Conv2D on the NPU with on-chip int8 requantization.
///
/// `input`: i8 `[in_c][in_h][in_w]` (NCHW)
/// `weight`: i8 `[out_c][in_c][kh][kw]`
/// `bias`: i32 `[out_c]` TFLite int32 accumulator bias (before zero-point folding)
/// Returns i8 `[out_c][out_h][out_w]` (NCHW).
pub fn conv2d_i8(
    dev: &Device,
    s: &Conv2dShape,
    input: &[i8],
    weight: &[i8],
    bias: &[i32],
    q: &I8Quant,
) -> io::Result<Vec<i8>> {
    conv2d_i8_with(dev, s, input, weight, bias, q, false)
}

/// Like [`conv2d_i8`], with optional CNA hardware padding (`hw_pad`): the input
/// cube then holds the unpadded NCHW input and CNA pads with `in_zp`. Requires
/// symmetric weights (`w_zp == 0`) because the hardware pads padded input
/// channels with `in_zp` too.
pub fn conv2d_i8_with(
    dev: &Device,
    s: &Conv2dShape,
    input: &[i8],
    weight: &[i8],
    bias: &[i32],
    q: &I8Quant,
    hw_pad: bool,
) -> io::Result<Vec<i8>> {
    check_shape(s)?;
    if hw_pad && q.w_zp != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "conv_i8 hw_pad requires symmetric weights (w_zp == 0)",
        ));
    }
    assert_eq!(input.len(), s.in_c * s.in_h * s.in_w);
    assert_eq!(weight.len(), s.out_c * s.in_c * s.kh * s.kw);
    let out_h = s.out_h();
    let out_w = s.out_w();
    let icp = align_up(s.in_c, 32);
    let ocp = align_up(s.out_c, 32);
    let (cube, ih_j, iwp, _) = pack_input_i8(s, input, q.in_zp, icp, hw_pad)?;
    let fd_banks = div_ceil(iwp * ih_j * icp, CBUF_BANK_SIZE);
    if fd_banks + 1 > RK_CBUF_BANKS - 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "conv_i8: feature cube {}x{}x{} needs {} banks (+1 slack) > {}",
                iwp, ih_j, icp, fd_banks, RK_CBUF_BANKS - 1
            ),
        ));
    }
    let weight_bank = RK_CBUF_BANKS - (fd_banks + 1);
    let w_bytes = ocp * icp * s.kh * s.kw;
    if w_bytes > weight_bank * CBUF_BANK_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "conv_i8: weights {} bytes exceed {} remaining CBUF banks ({} total banks)",
                w_bytes,
                weight_bank,
                fd_banks + 1
            ),
        ));
    }
    let packed_w = pack_weights_i8(s, weight, icp, ocp);
    let a = folded_bias_i8(s, weight, bias, q);
    let mut a_pad = vec![0i32; ocp];
    a_pad[..s.out_c].copy_from_slice(&a);

    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;

    // input cube (+ bank guard)
    let mut in_buf = dev.alloc(cube.len() + CBUF_BANK_SIZE, data_flags)?;
    for b in in_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    write_i8_slice(&mut in_buf, &cube);
    in_buf.sync_to_device()?;

    // weights (+ 64 KiB DMA over-read guard, zeroed)
    let mut wt_buf = dev.alloc(packed_w.len() + 65536, data_flags)?;
    for b in wt_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    write_i8_slice(&mut wt_buf, &packed_w);
    wt_buf.sync_to_device()?;

    // folded bias cube (per-OC int32, padded to 32) + guard
    let mut bias_buf = dev.alloc(ocp * 4 + 4096, data_flags)?;
    for b in bias_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    write_i32_slice(&mut bias_buf, &a_pad);
    bias_buf.sync_to_device()?;

    // output int8 cube: ocp/16 planes, each out_h*out_w atoms of 16 bytes (+ guard)
    let out_bytes = ocp * out_h * out_w;
    let mut out_buf = dev.alloc(out_bytes + 16384, data_flags)?;
    for b in out_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    out_buf.sync_to_device()?;

    let regs = make_regs_i8(
        s,
        in_buf.dma_addr(),
        wt_buf.dma_addr(),
        out_buf.dma_addr(),
        bias_buf.dma_addr(),
        ih_j,
        iwp,
        icp,
        ocp,
        q,
        if hw_pad { s.pad_top } else { 0 },
        if hw_pad { s.pad_left } else { 0 },
    );
    let regcmd_words = align_up(regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
    let mut regcmd_buf = dev.alloc(regcmd_words.max(16) * 8, data_flags)?;
    let mut tasks_buf = dev.alloc(std::mem::size_of::<RknpuTask>(), task_flags)?;
    let mut words = vec![0u64; regcmd_words];
    let enable = e(T_PC, PC_OPERATION_ENABLE, 0x1d);
    // dummy dma write not needed for tail (zero next)
    words[..regs.len()].copy_from_slice(&regs);
    let tail: [u64; 4] = [
        e(T_PC_REG, PC_BASE_ADDRESS, 0),
        e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
        e(T_VERSION, 0, 0),
        enable,
    ];
    words[regs.len()..regs.len() + 4].copy_from_slice(&tail);
    let _ = write_regcmd_task;
    let task = RknpuTask {
        op_idx: 1,
        enable_mask: 0xd,
        int_mask: (1 << 8) | (1 << 9),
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
    write_u64_slice(&mut regcmd_buf, &words);
    regcmd_buf.sync_to_device()?;
    tasks_buf.sync_to_device()?;

    super::ensure_family(dev, super::FAMILY_CNA)?;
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
    let mut out = vec![0i8; s.out_c * out_h * out_w];
    for c in 0..s.out_c {
        let g = c / 16;
        let lane = c % 16;
        for y in 0..out_h {
            for x in 0..out_w {
                let idx = ((g * out_h + y) * out_w + x) * 16 + lane;
                out[(c * out_h + y) * out_w + x] = raw[idx] as i8;
            }
        }
    }
    Ok(out)
}

/// Depthwise int8 conv: groups == in_c == out_c, weight cube group G=64
/// (channels padded to a multiple of 64; the hardware requires whole 64-channel
/// groups with zero weights/input/bias in the padding).
pub fn conv2d_dw_i8(
    dev: &Device,
    s: &Conv2dShape,
    input: &[i8],
    weight: &[i8],
    bias: &[i32],
    q: &I8Quant,
) -> io::Result<Vec<i8>> {
    if !s.is_depthwise() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "conv2d_dw_i8: shape is not depthwise (groups == in_c == out_c)",
        ));
    }
    if s.kh == 0 || s.kw == 0 || s.out_c == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "conv2d_dw_i8: empty shape"));
    }
    assert_eq!(input.len(), s.in_c * s.in_h * s.in_w);
    assert_eq!(weight.len(), s.out_c * s.kh * s.kw);
    let out_h = s.out_h();
    let out_w = s.out_w();
    let cpad = align_up(s.out_c, 64);
    let (cube, ih_j, iwp, _) = pack_input_i8(s, input, q.in_zp, cpad, false)?;
    let fd_banks = div_ceil(iwp * ih_j * cpad, CBUF_BANK_SIZE);
    if fd_banks + 1 > RK_CBUF_BANKS - 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "conv2d_dw_i8: feature cube {}x{}x{} needs {} banks (+1 slack) > {}",
                iwp, ih_j, cpad, fd_banks, RK_CBUF_BANKS - 1
            ),
        ));
    }
    let weight_bank = RK_CBUF_BANKS - (fd_banks + 1);
    let w_bytes = cpad * s.kh * s.kw;
    if w_bytes > weight_bank * CBUF_BANK_SIZE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("conv2d_dw_i8: weights {} bytes exceed remaining CBUF banks", w_bytes),
        ));
    }
    // Weight cube: (cpad/64, kh, kw, 64)
    let kh = s.kh;
    let kw = s.kw;
    let taps = kh * kw;
    let mut packed_w = vec![0i8; cpad * taps];
    for c in 0..s.out_c {
        for t in 0..taps {
            let idx = (c / 64) * taps * 64 + t * 64 + (c % 64);
            packed_w[idx] = weight[c * taps + t];
        }
    }
    // Folded bias per channel: bias - in_zp * sum_k (w - w_zp)
    let mut a_pad = vec![0i32; cpad];
    for c in 0..s.out_c {
        let mut sw: i64 = 0;
        for t in 0..taps {
            sw += weight[c * taps + t] as i64 - q.w_zp as i64;
        }
        let v = bias.get(c).copied().unwrap_or(0) as i64 - q.in_zp as i64 * sw;
        a_pad[c] = v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
    }

    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;
    let mut in_buf = dev.alloc(cube.len() + CBUF_BANK_SIZE, data_flags)?;
    for b in in_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    write_i8_slice(&mut in_buf, &cube);
    in_buf.sync_to_device()?;
    let mut wt_buf = dev.alloc(packed_w.len() + 65536, data_flags)?;
    for b in wt_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    write_i8_slice(&mut wt_buf, &packed_w);
    wt_buf.sync_to_device()?;
    let mut bias_buf = dev.alloc(cpad * 4 + 4096, data_flags)?;
    for b in bias_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    write_i32_slice(&mut bias_buf, &a_pad);
    bias_buf.sync_to_device()?;
    let out_bytes = cpad * out_h * out_w;
    let mut out_buf = dev.alloc(out_bytes + 16384, data_flags)?;
    for b in out_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    out_buf.sync_to_device()?;

    let out_ws = out_h * out_w;
    let weight_per_kernel = cpad * taps;
    let data_bank = (fd_banks + 1).min(RK_CBUF_BANKS - 1) as u32;
    let weight_bank = RK_CBUF_BANKS as u32 - data_bank;
    let line_stride = (iwp * 4) as u32;
    let surf_stride = (iwp * (ih_j.saturating_sub(4))) as u32;
    let data_entries = div_ceil(iwp * cpad, 64) as u32;
    let grains = (ih_j + 1).min(1023) as u32;
    let (mul, shift) = out_cvt_pair((q.in_scale * q.w_scale) / q.out_scale);
    let pad_word = (q.in_zp as i8 as u8) as u32 * 0x0101_0101;
    let ow_op = ((-q.w_zp) as i32 & 0xffff) as u32;

    let regs = vec![
        e(T_DPU, DPU_S_POINTER, 0x0e),
        e(T_RDMA, RDMA_S_POINTER, 0),
        e(T_CNA, CNA_CONV_CON1, 3), // depthwise conv_mode=3
        e(T_CNA, CNA_CONV_CON2, grains << 4),
        e(
            T_CNA,
            CNA_CONV_CON3,
            ((s.stride_h as u32) << 3) | s.stride_w as u32,
        ),
        e(T_CNA, CNA_DATA_SIZE0, ((iwp as u32) << 16) | ih_j as u32),
        e(
            T_CNA,
            CNA_DATA_SIZE1,
            (((s.in_c - 1) as u32) << 16) | cpad as u32,
        ),
        e(T_CNA, CNA_DATA_SIZE2, out_w as u32),
        e(T_CNA, CNA_DATA_SIZE3, (out_w * out_h) as u32),
        e(T_CNA, CNA_WEIGHT_SIZE0, weight_per_kernel as u32),
        e(T_CNA, CNA_WEIGHT_SIZE1, weight_per_kernel as u32),
        e(
            T_CNA,
            CNA_WEIGHT_SIZE2,
            ((kw as u32) << 24) | ((kh as u32) << 16) | 1,
        ),
        e(T_CNA, CNA_CBUF_CON0, (weight_bank << 4) | data_bank),
        e(T_CNA, CNA_CBUF_CON1, data_entries),
        e(T_CNA, CNA_CVT_CON0, 0x0b),
        e(T_CNA, CNA_CVT_CON1, 1 << 16),
        e(T_CNA, CNA_CVT_CON2, 1 << 16),
        e(T_CNA, CNA_CVT_CON3, 1 << 16),
        e(T_CNA, CNA_CVT_CON4, 1 << 16),
        e(T_CNA, CNA_PAD_CON0, 0),
        e(T_CNA, CNA_PAD_CON1, pad_word),
        e(T_CNA, CNA_FEATURE_DATA_ADDR, in_buf.dma_addr() as u32),
        e(T_CNA, CNA_DMA_CON0, (15 << 16) | 15),
        e(T_CNA, CNA_DMA_CON1, line_stride),
        e(T_CNA, CNA_DMA_CON2, surf_stride),
        e(T_CNA, CNA_FC_DATA_SIZE0, ((iwp as u32) << 16) | ih_j as u32),
        e(T_CNA, CNA_FC_DATA_SIZE1, cpad as u32),
        e(T_CNA, CNA_DCOMP_ADDR0, wt_buf.dma_addr() as u32),
        e(T_CNA, CNA_CVT_CON5, 0),
        e(T_CORE, CORE_MISC_CFG, 3), // int8 precision 0, DW_EN=1, QD_EN=1
        e(
            T_CORE,
            CORE_DATAOUT_SIZE_0,
            (((out_h - 1) as u32) << 16) | (out_w - 1) as u32,
        ),
        e(T_CORE, CORE_DATAOUT_SIZE_1, (cpad - 1) as u32),
        e(T_CORE, CORE_RESERVED_3030, 0),
        e(T_DPU, DPU_FEATURE_MODE_CFG, (15 << 5) | (3 << 3) | (2 << 1)),
        e(T_DPU, DPU_DATA_FORMAT, 0),
        e(T_DPU, DPU_DST_BASE_ADDR, out_buf.dma_addr() as u32),
        e(T_DPU, DPU_DST_SURF_STRIDE, (out_ws as u32) << 4),
        e(T_DPU, DPU_DATA_CUBE_WIDTH, (out_w - 1) as u32),
        e(T_DPU, DPU_DATA_CUBE_HEIGHT, (out_h - 1) as u32),
        e(T_DPU, DPU_DATA_CUBE_NOTCH, 0),
        e(
            T_DPU,
            DPU_DATA_CUBE_CHANNEL,
            (((cpad - 1) as u32) << 16) | (cpad - 1) as u32,
        ),
        e(T_DPU, DPU_BS_CFG, 0x20150),
        e(T_DPU, DPU_BS_ALU_CFG, 0),
        e(T_DPU, DPU_BS_MUL_CFG, 0),
        e(T_DPU, DPU_BS_RELUX_CMP, 0),
        e(T_DPU, DPU_BS_OW_CFG, (3 << 8) | (3 << 5) | (3 << 2)),
        e(T_DPU, DPU_BS_OW_OP, ow_op),
        e(T_DPU, DPU_WDMA_SIZE_0, (cpad - 1) as u32),
        e(
            T_DPU,
            DPU_WDMA_SIZE_1,
            (((out_h - 1) as u32) << 16) | (out_w - 1) as u32,
        ),
        e(T_DPU, DPU_BN_CFG, 0x53),
        e(T_DPU, DPU_BN_ALU_CFG, 0),
        e(T_DPU, DPU_BN_MUL_CFG, 0),
        e(T_DPU, DPU_BN_RELUX_CMP, 0),
        e(T_DPU, DPU_EW_CFG, 0x383),
        e(T_DPU, DPU_EW_CVT_OFFSET, 0),
        e(T_DPU, DPU_EW_CVT_SCALE_VALUE, 1),
        e(T_DPU, DPU_EW_RELUX_CMP, 0),
        e(T_DPU, DPU_OUT_CVT_OFFSET, q.out_zp as u32),
        e(T_DPU, DPU_OUT_CVT_SCALE, mul as u32),
        e(T_DPU, DPU_OUT_CVT_SHIFT, shift),
        e(T_DPU, DPU_SURFACE_ADD, (out_ws as u32 * 4) << 4),
        e(T_DPU, DPU_40C4, 0),
        e(T_RDMA, RDMA_DATA_CUBE_WIDTH, (out_w - 1) as u32),
        e(T_RDMA, RDMA_DATA_CUBE_HEIGHT, (out_h - 1) as u32),
        e(T_RDMA, RDMA_DATA_CUBE_CHANNEL, (cpad - 1) as u32),
        e(T_RDMA, RDMA_SRC_BASE_ADDR, 0),
        e(T_RDMA, RDMA_BRDMA_CFG, 2),
        e(T_RDMA, RDMA_BS_BASE_ADDR, bias_buf.dma_addr() as u32),
        e(T_RDMA, RDMA_NRDMA_CFG, 0),
        e(T_RDMA, RDMA_BN_BASE_ADDR, 0),
        e(T_RDMA, RDMA_ERDMA_CFG, 1),
        e(T_RDMA, RDMA_EW_BASE_ADDR, 0),
        e(T_RDMA, RDMA_EW_SURF_STRIDE, 0),
        e(T_RDMA, RDMA_FEATURE_MODE_CFG, (15 << 11) | (1 << 4) | (3 << 1)),
        e(T_RDMA, RDMA_SRC_DMA_CFG, 0),
        e(T_RDMA, RDMA_SURF_NOTCH, 0),
        e(T_RDMA, RDMA_PAD_CFG, 0),
        e(T_RDMA, RDMA_WEIGHT, 0x01010101),
        e(T_RDMA, RDMA_EW_SURF_NOTCH, 0),
    ];
    let regcmd_words = align_up(regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
    let mut regcmd_buf = dev.alloc(regcmd_words.max(16) * 8, data_flags)?;
    let mut tasks_buf = dev.alloc(std::mem::size_of::<RknpuTask>(), task_flags)?;
    let mut words = vec![0u64; regcmd_words];
    words[..regs.len()].copy_from_slice(&regs);
    let enable = e(T_PC, PC_OPERATION_ENABLE, 0x1d);
    let tail: [u64; 4] = [
        e(T_PC_REG, PC_BASE_ADDRESS, 0),
        e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
        e(T_VERSION, 0, 0),
        enable,
    ];
    words[regs.len()..regs.len() + 4].copy_from_slice(&tail);
    let task = RknpuTask {
        op_idx: 1,
        enable_mask: 0xd,
        int_mask: (1 << 8) | (1 << 9),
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
    write_u64_slice(&mut regcmd_buf, &words);
    regcmd_buf.sync_to_device()?;
    tasks_buf.sync_to_device()?;

    super::ensure_family(dev, super::FAMILY_CNA)?;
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
            RknpuSubcoreTask { task_start: 0, task_number: 1 },
            RknpuSubcoreTask { task_start: 1, task_number: 0 },
            RknpuSubcoreTask { task_start: 1, task_number: 0 },
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
        ],
    };
    dev.submit(&mut submit)?;
    out_buf.sync_from_device()?;
    let raw = out_buf.as_slice();
    let mut out = vec![0i8; s.out_c * out_h * out_w];
    for c in 0..s.out_c {
        let g = c / 16;
        let lane = c % 16;
        for y in 0..out_h {
            for x in 0..out_w {
                let idx = ((g * out_h + y) * out_w + x) * 16 + lane;
                out[(c * out_h + y) * out_w + x] = raw[idx] as i8;
            }
        }
    }
    Ok(out)
}
