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

/// Optional int8 residual add fused into a dense conv's DPU EW stage.
#[derive(Debug, Clone, Copy)]
pub struct I8EwAdd {
    /// Operand cube base (C2=16 layout, plane stride = `plane_stride_atoms`).
    pub dma: u64,
    pub plane_stride_atoms: usize,
    pub skip_zp: i32,
    pub skip_scale: f32,
    /// Apply ReLU (clamp >= 0) to the conv branch before the EW add.
    pub relu_before: bool,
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

/// Solve the EW stage's int8 input converter pair: `scale / 2^shift`
/// approximates `gain`, with a positive signed-16 scale and 6-bit shift.
fn ew_cvt_pair(gain: f64) -> Option<(i16, u32)> {
    if !gain.is_finite() || gain <= 0.0 || gain > 32767.0 {
        return None;
    }
    let mut shift = 0u32;
    while gain * 2f64.powi(shift as i32) <= 16384.0 && shift < 63 {
        shift += 1;
    }
    let scale = (gain * 2f64.powi(shift as i32)).round();
    if !(scale >= 1.0 && scale <= 32767.0) {
        return None;
    }
    Some((scale as i16, shift))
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

/// Compact dense 1x1 weight layout for the native int8 cube: only real
/// output rows and the padded-to-16 input width are stored. Groups are up to
/// 32 output channels and 32 input channels; the last group in each axis is
/// compact (r rows, w columns), matching the hardware's WEIGHT_KERNELS and
/// DATAIN_CHANNEL handling used by the vendor compiler.
fn pack_weights_i8_compact(
    s: &Conv2dShape,
    weight: &[i8],
    icp: usize,
) -> Vec<i8> {
    let taps = s.kh * s.kw;
    let mut out = Vec::with_capacity(s.out_c * icp * taps);
    let mut oc0 = 0usize;
    while oc0 < s.out_c {
        let r = (s.out_c - oc0).min(32);
        let mut ic0 = 0usize;
        while ic0 < icp {
            let w = (icp - ic0).min(32);
            for y in 0..s.kh {
                for x in 0..s.kw {
                    for lo in 0..r {
                        let oc = oc0 + lo;
                        for li in 0..w {
                            let ic = ic0 + li;
                            if ic < s.in_c {
                                out.push(
                                    weight[((oc * s.in_c + ic) * s.kh + y) * s.kw + x],
                                );
                            } else {
                                out.push(0);
                            }
                        }
                    }
                }
            }
            ic0 += w;
        }
        oc0 += r;
    }
    assert_eq!(out.len(), s.out_c * icp * taps);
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
        e(T_RDMA, RDMA_S_POINTER, 0x0e),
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
    if dev.is_rk356x() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "conv_i8: RK3588 CNA/DPU int8 plan is unsupported on RK356x",
        ));
    }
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
    if dev.is_rk356x() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "conv2d_dw_i8: RK3588 plan is unsupported on RK356x",
        ));
    }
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

// ---------------------------------------------------------------------------
// Persistent int8 conv model (row/channel tiling, 3-core PC chain, direct
// native int8 input from a producer conv, CNA hardware padding).
// ---------------------------------------------------------------------------

/// Direct pointer to a producer's native int8 output cube `[c1][H*W][16]`.
#[derive(Debug, Clone, Copy)]
pub struct DirectInputI8 {
    pub dma: u64,
    pub plane_stride_atoms: usize,
    /// Number of 16-channel planes available in the producer buffer.
    pub planes_avail: usize,
}

#[allow(clippy::too_many_arguments)]
#[derive(Clone, Copy)]
struct EwJob {
    dma: u64,
    plane_atoms: u32,
    scale: i16,
    shift: u32,
    offset: i32,
    relu_before: bool,
}

fn make_job_regs_i8(
    in_real: usize,
    icp: usize,
    ocp: usize,
    out_real: usize,
    weight_kernels: usize,
    is_dw: bool,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    ih_j: usize,
    in_w: usize,
    pad_top: usize,
    pad_left: usize,
    out_h: usize,
    out_w: usize,
    out_ws_full: usize,
    line_stride: u32,
    surf_stride: u32,
    in_dma: u64,
    wt_dma: u64,
    out_dma: u64,
    bias_dma: u64,
    q: &I8Quant,
    cvt: (u16, u32),
    bs_shift: Option<u32>,
    ew: Option<EwJob>,
    argb: bool,
) -> Vec<u64> {
    let feature_bytes = in_w * ih_j * icp;
    let fd_banks = div_ceil(feature_bytes, CBUF_BANK_SIZE);
    let data_bank = (fd_banks + 1).min(RK_CBUF_BANKS - 1) as u32;
    let weight_bank = (RK_CBUF_BANKS as u32) - data_bank;
    let weight_per_kernel = kw * kh * icp;
    let weight_total = weight_per_kernel * weight_kernels;
    let _ = weight_bank;
    let kernels = weight_kernels;
    let data_entries = div_ceil(in_w * icp, 64) as u32;
    let grains = (ih_j + 1).min(1023) as u32;
    let (mul, shift) = cvt;
    let pad_word = (q.in_zp as i8 as u8) as u32 * 0x0101_0101;
    let ow_op = ((-q.w_zp) as i32 & 0xffff) as u32;
    let size_e: u32 = if is_dw { 3 } else { 1 };
    let surf_factor: u32 = if is_dw { 4 } else { 2 };
    let conv_mode: u32 = if is_dw { 3 } else { 0 };
    let conv_con1 = if argb {
        0x6000_0000u32
            | (((8u32 | (in_real as u32 - 1)) & 0xf) << 12)
            | 0
    } else {
        conv_mode
    };
    let (cbuf_con0, cbuf_con1, cvt_con0) = if argb {
        let wb = div_ceil(weight_total.max(1), CBUF_BANK_SIZE).max(1) as u32;
        let db = (RK_CBUF_BANKS as u32).saturating_sub(wb).min(15);
        (
            (wb.min(15) << 4) | db,
            (in_w as u32).saturating_mul(ih_j as u32),
            0x09u32,
        )
    } else {
        (
            (weight_bank << 4) | data_bank,
            data_entries,
            0x0bu32,
        )
    };
    let tile_atoms = out_h as u32 * out_w as u32;
    let (ew_dma, ew_base, ew_stride, ew_notch, ew_er, ew_fmc) = if let Some(w) = ew {
        let notch = (2u32 * w.plane_atoms).saturating_sub(tile_atoms);
        (
            w.dma as u32,
            w.dma as u32 + w.plane_atoms * 16,
            w.plane_atoms << 4,
            notch << 4,
            0x4000_0004u32,
            0x0000_7d00u32,
        )
    } else {
        (0, 0, 0, 0, 1u32, 0)
    };
    let ew_cfg = if ew.is_some() { 0x9042_02c0u32 } else { 0x383u32 };
    let ew_off = ew.map(|w| w.offset as u32).unwrap_or(0);
    let ew_scale_word = if let Some(w) = ew {
        ((w.shift & 0x3f) << 16) | (w.scale as u16 as u32)
    } else {
        1u32
    };

    vec![
        e(T_DPU, DPU_S_POINTER, 0x0e),
        e(T_RDMA, RDMA_S_POINTER, 0x0e),
        e(T_CNA, CNA_CONV_CON1, conv_con1),
        e(T_CNA, CNA_CONV_CON2, grains << 4),
        e(
            T_CNA,
            CNA_CONV_CON3,
            ((stride_h as u32) << 3) | stride_w as u32,
        ),
        e(T_CNA, CNA_DATA_SIZE0, ((in_w as u32) << 16) | ih_j as u32),
        e(
            T_CNA,
            CNA_DATA_SIZE1,
            (((in_real - 1) as u32) << 16) | icp as u32,
        ),
        e(T_CNA, CNA_DATA_SIZE2, out_w as u32),
        e(T_CNA, CNA_DATA_SIZE3, (out_w * out_h) as u32),
        e(T_CNA, CNA_WEIGHT_SIZE0, weight_total as u32),
        e(T_CNA, CNA_WEIGHT_SIZE1, weight_per_kernel as u32),
        e(
            T_CNA,
            CNA_WEIGHT_SIZE2,
            ((kw as u32) << 24) | ((kh as u32) << 16) | kernels as u32,
        ),
        e(T_CNA, CNA_CBUF_CON0, cbuf_con0),
        e(T_CNA, CNA_CBUF_CON1, cbuf_con1),
        e(T_CNA, CNA_CVT_CON0, cvt_con0),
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
        e(T_CNA, CNA_FC_DATA_SIZE0, ((in_w as u32) << 16) | ih_j as u32),
        e(T_CNA, CNA_FC_DATA_SIZE1, icp as u32),
        e(T_CNA, CNA_DCOMP_ADDR0, wt_dma as u32),
        e(T_CNA, CNA_CVT_CON5, 0),
        e(T_CORE, CORE_MISC_CFG, if is_dw { 3 } else { 1 }),
        e(
            T_CORE,
            CORE_DATAOUT_SIZE_0,
            (((out_h - 1) as u32) << 16) | (out_w - 1) as u32,
        ),
        e(T_CORE, CORE_DATAOUT_SIZE_1, (ocp - 1) as u32),
        e(T_CORE, CORE_RESERVED_3030, 0),
        e(
            T_DPU,
            DPU_FEATURE_MODE_CFG,
            (15 << 5) | (conv_mode << 3) | (2 << 1),
        ),
        e(
            T_DPU,
            DPU_DATA_FORMAT,
            bs_shift.map(|s| (s & 0x3f) << 4).unwrap_or(0),
        ),
        e(T_DPU, DPU_DST_BASE_ADDR, out_dma as u32),
        e(T_DPU, DPU_DST_SURF_STRIDE, (out_ws_full as u32) << 4),
        e(T_DPU, DPU_DATA_CUBE_WIDTH, (out_w - 1) as u32),
        e(T_DPU, DPU_DATA_CUBE_HEIGHT, (out_h - 1) as u32),
        e(T_DPU, DPU_DATA_CUBE_NOTCH, 0),
        e(
            T_DPU,
            DPU_DATA_CUBE_CHANNEL,
            (((out_real - 1) as u32) << 16) | ((ocp - 1) as u32),
        ),
        e(
            T_DPU,
            DPU_BS_CFG,
            if bs_shift.is_some() { 0x20140 } else { 0x20150 },
        ),
        e(T_DPU, DPU_BS_ALU_CFG, 0),
        e(
            T_DPU,
            DPU_BS_MUL_CFG,
            bs_shift.map(|s| ((s & 0x3f) << 8) | 1).unwrap_or(0),
        ),
        e(T_DPU, DPU_BS_RELUX_CMP, 0),
        e(
            T_DPU,
            DPU_BS_OW_CFG,
            (size_e << 8) | (size_e << 5) | (size_e << 2),
        ),
        e(T_DPU, DPU_BS_OW_OP, ow_op),
        e(T_DPU, DPU_WDMA_SIZE_0, (ocp - 1) as u32),
        e(
            T_DPU,
            DPU_WDMA_SIZE_1,
            (((out_h - 1) as u32) << 16) | (out_w - 1) as u32,
        ),
        e(
            T_DPU,
            DPU_BN_CFG,
            if ew.is_some_and(|w| w.relu_before) { 0x12 } else { 0x53 },
        ),
        e(T_DPU, DPU_BN_ALU_CFG, 0),
        e(T_DPU, DPU_BN_MUL_CFG, 0),
        e(T_DPU, DPU_BN_RELUX_CMP, 0),
        e(T_DPU, DPU_EW_CFG, ew_cfg),
        e(T_DPU, DPU_EW_CVT_OFFSET, ew_off),
        e(T_DPU, DPU_EW_CVT_SCALE_VALUE, ew_scale_word),
        e(T_DPU, DPU_EW_RELUX_CMP, 0),
        e(T_DPU, DPU_OUT_CVT_OFFSET, q.out_zp as u32),
        e(T_DPU, DPU_OUT_CVT_SCALE, mul as u32),
        e(T_DPU, DPU_OUT_CVT_SHIFT, shift),
        e(T_DPU, DPU_SURFACE_ADD, (out_ws_full as u32 * surf_factor) << 4),
        e(T_DPU, DPU_40C4, 0),
        e(T_RDMA, RDMA_DATA_CUBE_WIDTH, (out_w - 1) as u32),
        e(T_RDMA, RDMA_DATA_CUBE_HEIGHT, (out_h - 1) as u32),
        e(T_RDMA, RDMA_DATA_CUBE_CHANNEL, (ocp - 1) as u32),
        e(T_RDMA, RDMA_SRC_BASE_ADDR, ew_dma),
        e(
            T_RDMA,
            RDMA_BRDMA_CFG,
            if bs_shift.is_some() { 14 } else { 2 },
        ),
        e(T_RDMA, RDMA_BS_BASE_ADDR, bias_dma as u32),
        e(T_RDMA, RDMA_NRDMA_CFG, 0),
        e(T_RDMA, RDMA_BN_BASE_ADDR, 0),
        e(T_RDMA, RDMA_ERDMA_CFG, ew_er),
        e(T_RDMA, RDMA_EW_BASE_ADDR, ew_base),
        e(T_RDMA, RDMA_EW_SURF_STRIDE, ew_stride),
        e(
            T_RDMA,
            RDMA_FEATURE_MODE_CFG,
            if ew.is_some() {
                ew_fmc
            } else {
                (15 << 11) | (1 << 4) | (conv_mode << 1)
            },
        ),
        e(T_RDMA, RDMA_SRC_DMA_CFG, 0),
        e(T_RDMA, RDMA_SURF_NOTCH, ew_notch),
        e(T_RDMA, RDMA_PAD_CFG, 0),
        e(T_RDMA, RDMA_WEIGHT, 0x01010101),
        e(T_RDMA, RDMA_EW_SURF_NOTCH, ew_notch),
    ]
}

#[derive(Clone, Copy)]
struct RowTile {
    oy0: usize,
    m: usize,
    rs: usize,
    h_sub: usize,
    pad_top: usize,
    pad_bottom: usize,
}

fn plan_row_tiles(
    in_h: usize,
    out_h: usize,
    kh: usize,
    stride: usize,
    pad_top: usize,
    max_ih: usize,
) -> Vec<RowTile> {
    let max_ih = max_ih.min(1022).max(1);
    let m_max = if max_ih >= kh {
        ((max_ih - kh) / stride + 1).max(1)
    } else {
        1
    };
    let mut n_tiles = div_ceil(out_h, m_max).max(1);
    loop {
        let base = out_h / n_tiles;
        let rem = out_h % n_tiles;
        let mut tiles = Vec::with_capacity(n_tiles);
        let mut oy0 = 0usize;
        let mut ok = true;
        for ti in 0..n_tiles {
            let m = base + if ti < rem { 1 } else { 0 };
            if m == 0 {
                continue;
            }
            let iy_min = oy0 as isize * stride as isize - pad_top as isize;
            let iy_max =
                ((oy0 + m - 1) * stride + kh - 1) as isize - pad_top as isize;
            let rs = iy_min.max(0) as usize;
            let re = ((iy_max + 1).min(in_h as isize)).max(rs as isize) as usize;
            let h_sub = re - rs;
            let pt = (-iy_min).max(0) as usize;
            let need = (m - 1) * stride + kh;
            let pb = need.saturating_sub(h_sub + pt);
            if h_sub < 4 || h_sub > max_ih {
                ok = false;
            }
            tiles.push(RowTile { oy0, m, rs, h_sub, pad_top: pt, pad_bottom: pb });
            oy0 += m;
        }
        if ok || n_tiles == 1 {
            return tiles;
        }
        n_tiles -= 1;
    }
}

fn split_units(total: usize, parts: usize) -> Vec<usize> {
    let base = total / parts;
    let rem = total % parts;
    (0..parts).map(|i| base + usize::from(i < rem)).collect()
}

fn plan_row_tiles_n(
    in_h: usize,
    out_h: usize,
    kh: usize,
    stride: usize,
    pad_top: usize,
    max_ih: usize,
    n_tiles: usize,
) -> Option<Vec<RowTile>> {
    if n_tiles == 0 || n_tiles > out_h || max_ih < 4 {
        return None;
    }
    let base = out_h / n_tiles;
    let rem = out_h % n_tiles;
    let mut tiles = Vec::with_capacity(n_tiles);
    let mut oy0 = 0usize;
    for ti in 0..n_tiles {
        let m = base + usize::from(ti < rem);
        if m == 0 {
            return None;
        }
        let iy_min = oy0 as isize * stride as isize - pad_top as isize;
        let iy_max = ((oy0 + m - 1) * stride + kh - 1) as isize - pad_top as isize;
        let rs = iy_min.max(0) as usize;
        let re = ((iy_max + 1).min(in_h as isize)).max(rs as isize) as usize;
        let h_sub = re - rs;
        let pt = (-iy_min).max(0) as usize;
        let need = (m - 1) * stride + kh;
        if h_sub < pt {
            return None;
        }
        let pb = need.saturating_sub(h_sub + pt);
        if h_sub < 4 || h_sub > max_ih || h_sub + pt > need {
            return None;
        }
        if (h_sub + pt + pb - kh) / stride + 1 != m {
            return None;
        }
        tiles.push(RowTile { oy0, m, rs, h_sub, pad_top: pt, pad_bottom: pb });
        oy0 += m;
    }
    Some(tiles)
}

fn plan_row_tiles_bands(
    in_h: usize,
    out_h: usize,
    kh: usize,
    stride: usize,
    pad_top: usize,
    max_ih: usize,
    bands: &[(usize, usize)],
) -> Option<Vec<RowTile>> {
    if bands.is_empty() || max_ih < 4 {
        return None;
    }
    let mut tiles = Vec::with_capacity(bands.len());
    for &(oy0, m) in bands {
        if m == 0 || oy0 >= out_h || oy0 + m > out_h {
            return None;
        }
        let iy_min = oy0 as isize * stride as isize - pad_top as isize;
        let iy_max = ((oy0 + m - 1) * stride + kh - 1) as isize - pad_top as isize;
        let rs = iy_min.max(0) as usize;
        let re = ((iy_max + 1).min(in_h as isize)).max(rs as isize) as usize;
        let h_sub = re - rs;
        let pt = (-iy_min).max(0) as usize;
        let need = (m - 1) * stride + kh;
        if h_sub < pt {
            return None;
        }
        let pb = need.saturating_sub(h_sub + pt);
        if h_sub < 4 || h_sub > max_ih || h_sub + pt > need {
            return None;
        }
        if (h_sub + pt + pb - kh) / stride + 1 != m {
            return None;
        }
        tiles.push(RowTile { oy0, m, rs, h_sub, pad_top: pt, pad_bottom: pb });
    }
    Some(tiles)
}

/// Pick block/chunk count and row tiling so every layer has at least 3 tasks
/// (and prefers a multiple of 3 for balanced 3-core execution).
fn choose_plan(
    units: usize,
    unit_size: usize,
    block_weight_per_unit: usize,
    bank_cap_banks: usize,
    in_h: usize,
    out_h: usize,
    in_w: usize,
    icp: usize,
    kh: usize,
    stride: usize,
    pad_top: usize,
    target_tasks: usize,
    max_wbanks: usize,
) -> Option<(Vec<usize>, Vec<RowTile>, usize)> {
    let target_tasks = target_tasks.max(1);
    let rows_min = in_w * icp * 4;
    let mut fallback: Option<(Vec<usize>, Vec<RowTile>, usize)> = None;
    let max_nb = units.min(12);
    for nb in 1..=max_nb {
        if nb > units {
            break;
        }
        let usplit = split_units(units, nb);
        let max_u = *usplit.iter().max().unwrap();
        let block_weight = max_u * unit_size * block_weight_per_unit;
        let wbanks = div_ceil(block_weight, CBUF_BANK_SIZE);
        if wbanks > max_wbanks {
            continue;
        }
        let feat_budget = if bank_cap_banks == 0 {
            let leftover = (RK_CBUF_BANKS as usize).saturating_sub(1 + wbanks);
            (7 * CBUF_BANK_SIZE).min(leftover.max(1) * CBUF_BANK_SIZE)
        } else {
            // depthwise: fixed 8-bank feature budget, weight must fit left-over banks
            let fb = bank_cap_banks * CBUF_BANK_SIZE;
            let fd = div_ceil(fb.max(1), CBUF_BANK_SIZE);
            if fd + 1 + wbanks > RK_CBUF_BANKS {
                continue;
            }
            fb
        };
        if feat_budget < rows_min {
            continue;
        }
        let max_ih = (feat_budget / (in_w * icp)).min(1022);
        if max_ih < 4 {
            continue;
        }
        // smallest tile count that fits the feature budget / row floor
        let mut min_tiles = 1usize;
        while min_tiles <= out_h
            && plan_row_tiles_n(in_h, out_h, kh, stride, pad_top, max_ih, min_tiles)
                .is_none()
        {
            min_tiles += 1;
        }
        if min_tiles > out_h {
            continue;
        }
        let need_par = div_ceil(target_tasks, nb).max(1);
        let nt_lo = min_tiles.max(need_par).min(out_h);
        let nt_hi = out_h.min(nt_lo + 12);
        for nt in nt_lo..=nt_hi {
            if let Some(tiles) =
                plan_row_tiles_n(in_h, out_h, kh, stride, pad_top, max_ih, nt)
            {
                let total = nb * nt;
                if total < target_tasks {
                    continue;
                }
                if total % target_tasks == 0 {
                    return Some((usplit.clone(), tiles, wbanks));
                }
                if fallback.is_none() {
                    fallback = Some((usplit.clone(), tiles, wbanks));
                }
            }
        }
    }
    fallback
}

/// Force a single channel block/chunk and an exact row-tile count. Used to
/// give several consecutive pointwise layers an identical per-core row-band
/// partition so they can be chained into one submission safely (each core's
/// pointwise task only depends on the same core's rows from the prior layer).
fn choose_plan_forced(
    units: usize,
    unit_size: usize,
    block_weight_per_unit: usize,
    bank_cap_banks: usize,
    in_h: usize,
    out_h: usize,
    in_w: usize,
    icp: usize,
    kh: usize,
    stride: usize,
    pad_top: usize,
    n_tiles: usize,
) -> Option<(Vec<usize>, Vec<RowTile>, usize)> {
    if units == 0 || n_tiles == 0 {
        return None;
    }
    let rows_min = in_w.checked_mul(icp)?.checked_mul(4)?;
    let block_weight = units
        .checked_mul(unit_size)?
        .checked_mul(block_weight_per_unit)?;
    let wbanks = div_ceil(block_weight, CBUF_BANK_SIZE);
    if wbanks > 10 {
        return None;
    }
    let feat_budget = if bank_cap_banks == 0 {
        (7 * CBUF_BANK_SIZE).min(
            (RK_CBUF_BANKS as usize - 1 - wbanks) * CBUF_BANK_SIZE,
        )
    } else {
        let fb = bank_cap_banks * CBUF_BANK_SIZE;
        let fd = div_ceil(fb.max(1), CBUF_BANK_SIZE);
        if fd + 1 + wbanks > RK_CBUF_BANKS {
            return None;
        }
        fb
    };
    if feat_budget < rows_min {
        return None;
    }
    let max_ih = (feat_budget / (in_w * icp)).min(1022);
    if max_ih < 4 {
        return None;
    }
    let tiles = plan_row_tiles_n(
        in_h, out_h, kh, stride, pad_top, max_ih, n_tiles,
    )?;
    Some((vec![units], tiles, wbanks))
}

fn pack_weights_dw_i8(
    weight: &[i8],
    real_c: usize,
    cpad: usize,
    kh: usize,
    kw: usize,
) -> Vec<i8> {
    let taps = kh * kw;
    let mut out = vec![0i8; cpad * taps];
    for c in 0..real_c {
        for t in 0..taps {
            let idx = (c / 64) * taps * 64 + t * 64 + (c % 64);
            out[idx] = weight[c * taps + t];
        }
    }
    out
}

fn pack_weights_dw_i8_compact(
    weight: &[i8],
    real_c: usize,
    pack_c: usize,
    kh: usize,
    kw: usize,
) -> Vec<i8> {
    let taps = kh * kw;
    let mut out = Vec::with_capacity(pack_c * taps);
    let mut c0 = 0usize;
    while c0 < pack_c {
        let r = (pack_c - c0).min(64);
        for t in 0..taps {
            for lane in 0..r {
                let c = c0 + lane;
                out.push(if c < real_c {
                    weight[c * taps + t]
                } else {
                    0
                });
            }
        }
        c0 += r;
    }
    assert_eq!(out.len(), pack_c * taps);
    out
}

/// Prepared int8 conv with persistent prepacked weights/bias, prebuilt tiled
/// PC-chain register program, 3-core segmentation and optional direct native
/// int8 input from a producer conv (or CPU Add) buffer.
pub struct ConvI8Model {
    pub shape: Conv2dShape,
    pub is_dw: bool,
    pub out_h: usize,
    pub out_w: usize,
    pub out_c: usize,
    pub out_c_padded: usize,
    pub out_ws: usize,
    pub out_c1_alloc: usize,
    pub q: I8Quant,
    pub in_c: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub in_icp: usize,
    pub direct: bool,
    direct_dma: Option<u64>,
    argb: bool,
    input_buf: Option<Buffer>,
    out_buf: Buffer,
    out_dma: u64,
    out_ext_ptr: Option<usize>,
    weight_buf: Buffer,
    bias_buf: Buffer,
    regcmd: Buffer,
    tasks: Buffer,
    n_tasks: usize,
    multicore: bool,
    segs: [(usize, usize); 3],
    cacheable: bool,
    job_bases: Vec<usize>,
    job_lens: Vec<usize>,
    job_bands: Vec<Option<(usize, usize)>>,
    job_in_rows: Vec<Option<(usize, usize)>>,
    job_chan: Vec<Option<(usize, usize)>>,
    block_count: usize,
}

impl ConvI8Model {
    pub fn new(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        direct: Option<DirectInputI8>,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales(dev, s, weight, bias, q, None, direct)
    }

    /// Per-channel weight scales path: `w_scales[c] = max|w[c]|/127`. Uses the
    /// DPU BS per-channel multiplier (`C[c]`) with one OUT_CVT gain and BS shift 15.
    pub fn new_with_scales(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales_opts(dev, s, weight, bias, q, w_scales, direct, None, false, None, false, None, false, None, false)
    }

    /// Full plan control (forced row-tile count, single-core execution and
    /// optional EW residual add).
    pub fn new_with_plan(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
        forced_nt: Option<usize>,
        single_core: bool,
        ew_add: Option<I8EwAdd>,
        argb: bool,
        target_tasks: Option<usize>,
        stream_weights: bool,
        row_bands: Option<Vec<(usize, usize)>>,
        preserve_job_order: bool,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales_opts(
            dev, s, weight, bias, q, w_scales, direct, forced_nt, single_core, ew_add,
            argb, target_tasks, stream_weights, row_bands, preserve_job_order,
        )
    }

    /// Like `new_with_plan`, but optionally redirects the conv output writes
    /// to an external shared buffer slice at `(dma_addr, host_ptr)` (used to
    /// write concat branches directly into a combined feature buffer).
    pub fn new_with_plan_ext(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
        forced_nt: Option<usize>,
        single_core: bool,
        ew_add: Option<I8EwAdd>,
        argb: bool,
        target_tasks: Option<usize>,
        stream_weights: bool,
        row_bands: Option<Vec<(usize, usize)>>,
        preserve_job_order: bool,
        external_out: Option<(u64, usize)>,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales_opts_ex(
            dev, s, weight, bias, q, w_scales, direct, forced_nt, single_core, ew_add,
            argb, target_tasks, stream_weights, row_bands, preserve_job_order, external_out,
        )
    }

    /// Per-channel scales plus an optional fused int8 EW residual add.
    pub fn new_with_scales_ew(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
        ew_add: Option<I8EwAdd>,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales_opts(
            dev, s, weight, bias, q, w_scales, direct, None, false, ew_add, false, None, false, None, false,
        )
    }

    /// Like `new_with_scales`, but forces a single channel block/chunk and an
    /// exact row-tile count so consecutive pointwise layers share the same
    /// per-core row bands (enables safe cross-layer chaining).
    pub fn new_with_scales_forced_nt(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
        n_tiles: usize,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales_opts(
            dev, s, weight, bias, q, w_scales, direct, Some(n_tiles), false, None, false, None, false, None, false,
        )
    }

    /// Per-channel scales, forced row-tile count and optional EW residual add.
    pub fn new_with_scales_ew_nt(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
        n_tiles: usize,
        ew_add: Option<I8EwAdd>,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales_opts(
            dev, s, weight, bias, q, w_scales, direct, Some(n_tiles), false, ew_add, false, None, false, None, false,
        )
    }

    /// Whether a forced single-block plan with `n_tiles` row tiles fits the
    /// current shape (packing geometry only).
    pub fn forced_nt_feasible(s: &Conv2dShape, n_tiles: usize) -> bool {
        let is_dw = s.is_depthwise();
        if (!is_dw && check_shape(s).is_err())
            || (is_dw && (s.kh == 0 || s.kw == 0 || s.out_c == 0))
            || (is_dw && s.in_c != s.out_c)
        {
            return false;
        }
        let in_h = s.in_h;
        let in_w = s.in_w;
        let out_h = s.out_h();
        let out_w = s.out_w();
        if in_h < 4 || out_h < 4 || out_w == 0 || out_w != s.out_w() {
            return false;
        }
        let _ = out_w;
        if is_dw {
            let out_c_padded = align_up(s.out_c, 64);
            let units = out_c_padded / 64;
            let dw_compact = std::env::var("RSRCNN_I8_DW16").as_deref() != Ok("0");
            let _ = out_c_padded;
            let mut dw_icp = if dw_compact { align_up(s.out_c, 16) } else { out_c_padded };
            if (dw_icp / 16) % 4 == 3 {
                dw_icp += 16;
            }
            choose_plan_forced(
                units,
                64,
                s.kh * s.kw,
                8,
                in_h,
                out_h,
                in_w,
                dw_icp,
                s.kh,
                s.stride_h,
                s.pad_top,
                n_tiles,
            )
            .is_some()
        } else {
            let mut in_icp = align_up(s.in_c, 16);
            if (in_icp / 16) % 4 == 3 {
                in_icp += 16;
            }
            let out_c_padded = align_up(s.out_c, 32);
            let units = out_c_padded / 32;
            let w_per_oc = in_icp * s.kh * s.kw;
            choose_plan_forced(
                units,
                32,
                w_per_oc,
                0,
                in_h,
                out_h,
                in_w,
                in_icp,
                s.kh,
                s.stride_h,
                s.pad_top,
                n_tiles,
            )
            .is_some()
        }
    }

    /// Whether a custom single-block per-core row-band plan is feasible.
    pub fn forced_bands_feasible(
        s: &Conv2dShape,
        bands: &[(usize, usize)],
    ) -> bool {
        let is_dw = s.is_depthwise();
        if (!is_dw && check_shape(s).is_err())
            || (is_dw && (s.kh == 0 || s.kw == 0 || s.out_c == 0))
            || (is_dw && s.in_c != s.out_c)
        {
            return false;
        }
        let in_h = s.in_h;
        let in_w = s.in_w;
        let out_h = s.out_h();
        let out_w = s.out_w();
        if in_h < 4 || out_h < 4 || out_w == 0 {
            return false;
        }
        if is_dw {
            let out_c_padded = align_up(s.out_c, 64);
            let units = out_c_padded / 64;
            let dw_compact = std::env::var("RSRCNN_I8_DW16").as_deref() != Ok("0");
            let mut dw_icp = if dw_compact { align_up(s.out_c, 16) } else { out_c_padded };
            if (dw_icp / 16) % 4 == 3 {
                dw_icp += 16;
            }
            let wbanks = div_ceil(units * 64 * s.kh * s.kw, CBUF_BANK_SIZE);
            let fd = div_ceil(8 * CBUF_BANK_SIZE, CBUF_BANK_SIZE);
            if fd + 1 + wbanks > RK_CBUF_BANKS {
                return false;
            }
            let feat_budget = 8 * CBUF_BANK_SIZE;
            if feat_budget < in_w * dw_icp * 4 {
                return false;
            }
            let max_ih = (feat_budget / (in_w * dw_icp)).min(1022);
            plan_row_tiles_bands(
                in_h, out_h, s.kh, s.stride_h, s.pad_top, max_ih, bands,
            )
            .is_some()
        } else {
            let mut in_icp = align_up(s.in_c, 16);
            if (in_icp / 16) % 4 == 3 {
                in_icp += 16;
            }
            let out_c_padded = align_up(s.out_c, 32);
            let units = out_c_padded / 32;
            let w_per_oc = in_icp * s.kh * s.kw;
            let wbanks = div_ceil(units * 32 * w_per_oc, CBUF_BANK_SIZE);
            if wbanks > 10 {
                return false;
            }
            let bottleneck = (RK_CBUF_BANKS as usize).saturating_sub(1 + wbanks);
            let feat_budget = (7 * CBUF_BANK_SIZE).min(bottleneck.max(1) * CBUF_BANK_SIZE);
            if feat_budget < in_w * in_icp * 4 {
                return false;
            }
            let max_ih = (feat_budget / (in_w * in_icp)).min(1022);
            plan_row_tiles_bands(
                in_h, out_h, s.kh, s.stride_h, s.pad_top, max_ih, bands,
            )
            .is_some()
        }
    }

    fn new_with_scales_opts(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
        forced_nt: Option<usize>,
        single_core: bool,
        ew_add: Option<I8EwAdd>,
        argb: bool,
        target_tasks_override: Option<usize>,
        stream_weights: bool,
        row_bands: Option<Vec<(usize, usize)>>,
        preserve_job_order: bool,
    ) -> io::Result<ConvI8Model> {
        Self::new_with_scales_opts_ex(
            dev, s, weight, bias, q, w_scales, direct, forced_nt, single_core, ew_add,
            argb, target_tasks_override, stream_weights, row_bands, preserve_job_order, None,
        )
    }

    fn new_with_scales_opts_ex(
        dev: &Device,
        s: &Conv2dShape,
        weight: &[i8],
        bias: &[i32],
        q: I8Quant,
        w_scales: Option<&[f32]>,
        direct: Option<DirectInputI8>,
        forced_nt: Option<usize>,
        single_core: bool,
        ew_add: Option<I8EwAdd>,
        argb: bool,
        target_tasks_override: Option<usize>,
        stream_weights: bool,
        row_bands: Option<Vec<(usize, usize)>>,
        preserve_job_order: bool,
        external_out: Option<(u64, usize)>,
    ) -> io::Result<ConvI8Model> {
        if !s.is_depthwise() {
            check_shape(s)?;
        } else if s.kh == 0 || s.kw == 0 || s.out_c == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "ConvI8Model: empty shape"));
        }
        if q.w_zp != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ConvI8Model supports symmetric weights only (w_zp == 0) for hw_pad",
            ));
        }
        let is_dw = s.is_depthwise();
        if is_dw && s.in_c != s.out_c {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ConvI8Model: depthwise needs in_c == out_c",
            ));
        }
        let in_h = s.in_h;
        let in_w = s.in_w;
        let out_h = s.out_h();
        let out_w = s.out_w();
        if in_h < 4 || out_h < 4 || out_w == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("ConvI8Model: unsupported tiny spatial shape {in_h}x{in_w}->{out_h}x{out_w}"),
            ));
        }
        let use_argb = argb
            && !is_dw
            && s.in_c >= 1
            && s.in_c <= 4
            && s.in_w % 16 == 0
            && direct.is_none();
        if argb && !use_argb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "ConvI8Model: ARGB input requires dense conv, in_c<=4, in_w%16==0 and no direct input",
            ));
        }
        let out_ws = out_h * out_w;
        let out_c = s.out_c;
        let out_c_padded = if is_dw {
            align_up(out_c, 64)
        } else {
            align_up(out_c, 32)
        };
        let out_c1_alloc = (align_up(out_c, 64) / 16).max(1);
        let dw_compact = is_dw
            && std::env::var("RSRCNN_I8_DW16").as_deref() != Ok("0");
        let mut in_icp = if is_dw {
            if dw_compact {
                align_up(out_c, 16)
            } else {
                align_up(out_c, 64)
            }
        } else {
            align_up(s.in_c, 16)
        };
        // The int8 feature DMA's 4-plane lines mis-address spatial rows when
        // the channel-plane count ends in a 3-plane partial group (IC % 64 ==
        // 48). Pad to the next 64-channel multiple (one more 16-channel plane).
        if (in_icp / 16) % 4 == 3 {
            in_icp += 16;
        }
        let kh = s.kh;
        let kw = s.kw;

        // Per-channel weight scales: derive one OUT_CVT gain + BS shift 15 and the
        // per-channel int16 C[c] = round(M[c] * 2^15 / G_hw), max channel 32767.
        let perc = if let Some(scales) = w_scales {
            if scales.len() < out_c {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ConvI8Model: w_scales shorter than out_c",
                ));
            }
            let mut max_m = 0f32;
            for &ws in scales.iter().take(out_c) {
                max_m = max_m.max(q.in_scale * ws / q.out_scale);
            }
            if !(max_m > 0.0) || !max_m.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ConvI8Model: bad per-channel weight scales",
                ));
            }
            let g_req = max_m * (32768.0 / 32767.0);
            let (mul, shift) = out_cvt_pair(g_req);
            let g_hw = mul as f64 * 2f64.powi(-(shift as i32));
            let bs_shift = 15u32;
            let mut cvec = vec![0i16; out_c];
            for c in 0..out_c {
                let m = q.in_scale * scales[c] / q.out_scale;
                let cv = (m as f64 * 32768.0 / g_hw).round();
                cvec[c] = cv.clamp(1.0, 32767.0) as i16;
            }
            Some((mul, shift, bs_shift, cvec))
        } else {
            None
        };
        let cvt_mul_shift = match &perc {
            Some((mul, shift, _, _)) => (*mul, *shift),
            None => out_cvt_pair((q.in_scale * q.w_scale) / q.out_scale),
        };
        let bs_shift = perc.as_ref().map(|p| p.2);
        let ew_params: Option<(I8EwAdd, i16, u32, i32)> = if let Some(ew) = ew_add {
            if is_dw {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ConvI8Model: EW add requires dense conv",
                ));
            }
            let (mul, shift) = cvt_mul_shift;
            let g_hw = mul as f64 * 2f64.powi(-(shift as i32));
            let gain = ew.skip_scale as f64 / (q.out_scale as f64 * g_hw);
            let (escale, eshift) = ew_cvt_pair(gain).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ConvI8Model: EW converter gain out of range",
                )
            })?;
            Some((ew, escale, eshift, -ew.skip_zp))
        } else {
            None
        };

        // Channel blocks (dense) or chunks (depthwise) with their packed weights/bias.
        // We build packed weight/bias byte vectors, then upload them.
        struct BlockData {
            c0: usize,
            real_out: usize,
            ocp: usize,
            icp: usize,
            w_bytes: Vec<i8>,
            bias_bytes: Vec<u8>,
            row_tiles: Vec<RowTile>,
            in_real: usize,
            out_real: usize,
            weight_kernels: usize,
        }
        let target_tasks: usize = if single_core {
            1
        } else if let Some(t) = target_tasks_override {
            t.max(1)
        } else {
            std::env::var("RSRCNN_I8_MIN_TASKS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(3)
                .max(1)
        };
        let dense_k1_compact = !is_dw;
        let mut block_datas: Vec<BlockData> = Vec::new();
        if !is_dw {
            let w_per_oc = in_icp * kh * kw;
            let units = out_c_padded / 32;
            let (usplit, tiles, _wbanks): (Vec<usize>, Vec<RowTile>, usize) = if let Some(bands) = row_bands.as_deref() {
              if use_argb {
                let tiles = plan_row_tiles_bands(
                    in_h, out_h, kh, s.stride_h, s.pad_top, 1022, bands,
                )
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: cannot tile forced ARGB bands",
                    )
                })?;
                if tiles.iter().any(|t| {
                    in_w
                        .saturating_mul(t.h_sub)
                        .saturating_mul(3)
                        > 65_536
                }) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: ARGB tile exceeds 64 KiB CNA tile budget",
                    ));
                }
                Some((vec![units], tiles, 0))
              } else {
                let wbanks = div_ceil(units * 32 * w_per_oc, CBUF_BANK_SIZE);
                if wbanks > 10 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: forced bands weight bank overflow",
                    ));
                }
                let bottleneck = (RK_CBUF_BANKS as usize).saturating_sub(1 + wbanks);
                let feat_budget = (7 * CBUF_BANK_SIZE).min(bottleneck.max(1) * CBUF_BANK_SIZE);
                if feat_budget < in_w * in_icp * 4 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: forced bands feature budget too small",
                    ));
                }
                let max_ih = (feat_budget / (in_w * in_icp)).min(1022);
                let tiles = plan_row_tiles_bands(
                    in_h, out_h, kh, s.stride_h, s.pad_top, max_ih, bands,
                )
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: cannot tile forced bands",
                    )
                })?;
                Some((vec![units], tiles, wbanks))
              }
            } else if use_argb {
                // The ARGB stream packs 3 bytes/pixel into the CNA input
                // buffer, and the hardware path only handles up to a 64 KiB
                // input tile correctly; wider tiles (e.g. 640-wide 640p stem
                // convs) silently read the wrong rows. Limit each tile to
                // that byte budget (~21k pixels).
                let mut nt = out_h.min(3);
                let tiles = loop {
                    if nt > out_h {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "ConvI8Model: cannot tile ARGB conv",
                        ));
                    }
                    if let Some(tiles) = plan_row_tiles_n(
                        in_h, out_h, kh, s.stride_h, s.pad_top, 1022, nt,
                    ) {
                        if tiles.iter().all(|t| {
                            in_w
                                .saturating_mul(t.h_sub)
                                .saturating_mul(3)
                                <= 65_536
                        })
                        {
                            break tiles;
                        }
                    }
                    if nt == out_h {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "ConvI8Model: cannot tile ARGB conv",
                        ));
                    }
                    nt = (nt + 3).min(out_h);
                };
                Some((vec![units], tiles, 0))
            } else if let Some(nt) = forced_nt {
                choose_plan_forced(
                    units, 32, w_per_oc, 0, in_h, out_h, in_w, in_icp,
                    kh, s.stride_h, s.pad_top, nt,
                )
            } else {
                choose_plan(
                    units, 32, w_per_oc, 0, in_h, out_h, in_w, in_icp,
                    kh, s.stride_h, s.pad_top, target_tasks,
                    if stream_weights { 64 } else { 10 },
                )
            }
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ConvI8Model: cannot tile dense conv",
                )
            })?;
            if stream_weights {
                // Weight cube may exceed the weight banks only when the CNA's
                // streamed-weight floor is met on every task.
                let atom_banks = div_ceil(w_per_oc * 32, CBUF_BANK_SIZE).max(2);
                let min_wbanks = atom_banks + 1;
                let max_units = *usplit.iter().max().unwrap_or(&1);
                let block_w = max_units * 32 * w_per_oc;
                for t in &tiles {
                    let fb = in_w * t.h_sub.max(4) * in_icp;
                    let fd = div_ceil(fb, CBUF_BANK_SIZE);
                    let db = (fd + 1).min(RK_CBUF_BANKS - 1);
                    let wb = RK_CBUF_BANKS - db;
                    if block_w > wb * CBUF_BANK_SIZE && wb < min_wbanks {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "ConvI8Model: streamed weight banks below hardware floor",
                        ));
                    }
                }
            }
            let mut c0 = 0usize;
            for u in usplit {
                let ocp = u * 32;
                let real_out = out_c.saturating_sub(c0).min(ocp);
                if real_out == 0 {
                    break;
                }
                let w_src_len = real_out * s.in_c * kh * kw;
                let w_src = &weight[c0 * s.in_c * kh * kw..c0 * s.in_c * kh * kw + w_src_len];
                let sub_shape = Conv2dShape { out_c: real_out, ..*s };
                let w_packed = pack_weights_i8_compact(&sub_shape, w_src, in_icp);
                let b_src: Vec<i32> = (0..real_out)
                    .map(|i| bias.get(c0 + i).copied().unwrap_or(0))
                    .collect();
                let a = folded_bias_i8(&sub_shape, w_src, &b_src, &q);
                let bias_bytes = if let Some((_, _, _, ref cvec)) = perc {
                    let mut b = vec![0u8; ocp * 8];
                    for j in 0..real_out {
                        let g = j / 8;
                        let lane = j % 8;
                        let off = g * 64;
                        b[off + lane * 4..off + lane * 4 + 4]
                            .copy_from_slice(&a[j].to_le_bytes());
                        let cv = cvec[c0 + j];
                        b[off + 48 + lane * 2..off + 48 + lane * 2 + 2]
                            .copy_from_slice(&cv.to_le_bytes());
                    }
                    b
                } else {
                    let mut b = vec![0u8; ocp * 4];
                    for j in 0..real_out {
                        b[j * 4..j * 4 + 4].copy_from_slice(&a[j].to_le_bytes());
                    }
                    b
                };
                block_datas.push(BlockData {
                    c0,
                    real_out,
                    ocp,
                    icp: in_icp,
                    w_bytes: w_packed,
                    bias_bytes,
                    row_tiles: tiles.clone(),
                    in_real: if dense_k1_compact { s.in_c } else { real_out },
                    out_real: if dense_k1_compact { real_out } else { ocp },
                    weight_kernels: if dense_k1_compact { real_out } else { ocp },
                });
                c0 += ocp;
            }
        } else {
            let units = out_c_padded / 64;
            let dw_icp = if dw_compact { in_icp } else { out_c_padded };
            let (usplit, tiles, _wbanks) = if let Some(bands) = row_bands.as_deref() {
                let wbanks = div_ceil(units * 64 * kh * kw, CBUF_BANK_SIZE);
                let fd = div_ceil(8 * CBUF_BANK_SIZE, CBUF_BANK_SIZE);
                if fd + 1 + wbanks > RK_CBUF_BANKS {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: forced bands dw weight bank overflow",
                    ));
                }
                let feat_budget = 8 * CBUF_BANK_SIZE;
                if feat_budget < in_w * dw_icp * 4 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: forced bands dw feature budget too small",
                    ));
                }
                let max_ih = (feat_budget / (in_w * dw_icp)).min(1022);
                let tiles = plan_row_tiles_bands(
                    in_h, out_h, kh, s.stride_h, s.pad_top, max_ih, bands,
                )
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "ConvI8Model: cannot tile forced bands dw",
                    )
                })?;
                Some((vec![units], tiles, wbanks))
            } else if let Some(nt) = forced_nt {
                choose_plan_forced(
                    units, 64, kh * kw, 8, in_h, out_h, in_w, dw_icp,
                    kh, s.stride_h, s.pad_top, nt,
                )
            } else {
                choose_plan(
                    units, 64, kh * kw, 8, in_h, out_h, in_w, dw_icp,
                    kh, s.stride_h, s.pad_top, target_tasks, 10,
                )
            }
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ConvI8Model: cannot tile depthwise conv",
                )
            })?;
            let mut c0 = 0usize;
            for u in usplit {
                let cc = u * 64;
                let chunk_real = out_c.saturating_sub(c0).min(cc);
                if chunk_real == 0 {
                    break;
                }
                let taps = kh * kw;
                let w_src = &weight[c0 * taps..(c0 + chunk_real) * taps];
                let mut block_icp = if dw_compact {
                    align_up(chunk_real, 16)
                } else {
                    cc
                };
                if dw_compact && (block_icp / 16) % 4 == 3 {
                    block_icp += 16;
                }
                let w_packed = if dw_compact {
                    pack_weights_dw_i8_compact(w_src, chunk_real, block_icp, kh, kw)
                } else {
                    pack_weights_dw_i8(w_src, chunk_real, cc, kh, kw)
                };
                let mut a_vec = vec![0i32; cc];
                for c in 0..chunk_real {
                    let mut sw: i64 = 0;
                    for t in 0..taps {
                        sw += w_src[c * taps + t] as i64 - q.w_zp as i64;
                    }
                    let v = bias.get(c0 + c).copied().unwrap_or(0) as i64
                        - q.in_zp as i64 * sw;
                    a_vec[c] = v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                }
                let bias_bytes = if let Some((_, _, _, ref cvec)) = perc {
                    let mut b = vec![0u8; cc * 8];
                    for j in 0..chunk_real {
                        let g = j / 8;
                        let lane = j % 8;
                        let off = g * 64;
                        b[off + lane * 4..off + lane * 4 + 4]
                            .copy_from_slice(&a_vec[j].to_le_bytes());
                        let cv = cvec[c0 + j];
                        b[off + 48 + lane * 2..off + 48 + lane * 2 + 2]
                            .copy_from_slice(&cv.to_le_bytes());
                    }
                    b
                } else {
                    let mut b = vec![0u8; cc * 4];
                    for j in 0..chunk_real {
                        b[j * 4..j * 4 + 4].copy_from_slice(&a_vec[j].to_le_bytes());
                    }
                    b
                };
                block_datas.push(BlockData {
                    c0,
                    real_out: chunk_real,
                    ocp: cc,
                    icp: block_icp,
                    w_bytes: w_packed,
                    bias_bytes,
                    row_tiles: tiles.clone(),
                    in_real: chunk_real,
                    out_real: if dw_compact { chunk_real } else { cc },
                    weight_kernels: 1,
                });
                c0 += cc;
            }
        }

        // Allocate output & input buffers.
        let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
        let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;
        let cacheable = true;
        let out_bytes = out_c1_alloc * out_ws * 16;
        let mut out_buf = dev.alloc(out_bytes + 65536, data_flags)?;
        if external_out.is_none() {
            for b in out_buf.as_mut_slice().iter_mut() {
                *b = 0;
            }
            out_buf.sync_to_device()?;
        }
        let out_dma = external_out
            .map(|(d, _)| d)
            .unwrap_or_else(|| out_buf.dma_addr());
        let out_ext_ptr = external_out.map(|(_, p)| p);

        let input_buf; let input_dma; let input_plane_stride;
        if let Some(d) = direct {
            let need_planes = align_up(s.in_c, 64) / 16;
            if d.planes_avail < need_planes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "ConvI8Model: direct input has {} planes, need {}",
                        d.planes_avail, need_planes
                    ),
                ));
            }
            input_buf = None;
            input_dma = d.dma;
            input_plane_stride = d.plane_stride_atoms;
        } else {
            let ibytes = if use_argb {
                in_h * in_w * s.in_c
            } else {
                (in_icp / 16) * in_h * in_w * 16
            };
            // The input BO is written by the CPU and synced once per run; a
            // contiguous allocation makes the sync range cheaper (the NPU
            // reads it back with the stem). Fall back to the page-backed
            // allocation if a contiguous chunk is unavailable.
            let in_flags = if std::env::var("RSRCNN_I8_INPUT_CONTIG").as_deref() == Ok("0") {
                data_flags
            } else {
                RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU
            };
            let mut b = dev
                .alloc(ibytes + 65536, in_flags)
                .or_else(|_| dev.alloc(ibytes + 65536, data_flags))?;
            for x in b.as_mut_slice().iter_mut() {
                *x = 0;
            }
            b.sync_to_device()?;
            input_dma = b.dma_addr();
            input_plane_stride = if use_argb { 0 } else { in_h * in_w };
            input_buf = Some(b);
        }

        // Upload weights and bias blocks.
        let mut w_total = 0usize;
        let mut b_total = 0usize;
        for bd in &block_datas {
            w_total = align_up(w_total, 64) + bd.w_bytes.len();
            b_total = align_up(b_total, 64) + bd.bias_bytes.len();
        }
        let mut weight_buf = dev.alloc(w_total + 65536, data_flags)?;
        for x in weight_buf.as_mut_slice().iter_mut() {
            *x = 0;
        }
        let mut bias_buf = dev.alloc(b_total + 4096, data_flags)?;
        for x in bias_buf.as_mut_slice().iter_mut() {
            *x = 0;
        }
        let mut w_offs = Vec::with_capacity(block_datas.len());
        let mut b_offs = Vec::with_capacity(block_datas.len());
        let mut wo = 0usize;
        let mut bo = 0usize;
        for bd in &block_datas {
            wo = align_up(wo, 64);
            w_offs.push(wo);
            let bytes = unsafe {
                std::slice::from_raw_parts(bd.w_bytes.as_ptr() as *const u8, bd.w_bytes.len())
            };
            weight_buf.as_mut_slice()[wo..wo + bytes.len()].copy_from_slice(bytes);
            wo += bytes.len();
            bo = align_up(bo, 64);
            b_offs.push(bo);
            let bbytes = &bd.bias_bytes;
            bias_buf.as_mut_slice()[bo..bo + bbytes.len()].copy_from_slice(bbytes);
            bo += bbytes.len();
        }
        weight_buf.sync_to_device()?;
        bias_buf.sync_to_device()?;

        // Build job list: (block idx, row tile idx).
        #[derive(Clone, Copy)]
        struct Job {
            bi: usize,
            tile: RowTile,
        }
        let mut jobs: Vec<Job> = Vec::new();
        for (bi, bd) in block_datas.iter().enumerate() {
            for &t in &bd.row_tiles {
                jobs.push(Job { bi, tile: t });
            }
        }
        let n_tasks = jobs.len();
        let multicore = n_tasks >= 3
            && !single_core
            && std::env::var("RSRCNN_MULTICORE").as_deref() != Ok("0");
        let mut segs = [(0usize, 0usize); 3];
        if multicore {
            if preserve_job_order {
                // Keep tile order while assigning contiguous chunks to each
                // core (rather than round-robin), so each core owns adjacent
                // row bands and matches the previous/following model's tile
                // order for chained halo coverage.
                let old = jobs;
                let mut new_jobs = Vec::with_capacity(n_tasks);
                let base = n_tasks / 3;
                let rem = n_tasks % 3;
                let mut src = 0usize;
                for c in 0..3 {
                    let cnt = base + usize::from(c < rem);
                    let start = new_jobs.len();
                    for j in old.iter().skip(src).take(cnt) {
                        new_jobs.push(*j);
                    }
                    src += cnt;
                    segs[c] = (start, new_jobs.len() - start);
                }
                jobs = new_jobs;
            } else {
                let work_of = |j: &Job| -> usize {
                    let bd = &block_datas[j.bi];
                    bd.real_out.max(1) * j.tile.m.max(1)
                };
                let mut loads = [0usize; 3];
                let mut core_of = vec![0usize; n_tasks];
                let mut idxs: Vec<usize> = (0..n_tasks).collect();
                idxs.sort_by_key(|&i| std::cmp::Reverse(work_of(&jobs[i])));
                for &i in &idxs {
                    let c = (0..3).min_by_key(|&c| loads[c]).unwrap();
                    core_of[i] = c;
                    loads[c] += work_of(&jobs[i]);
                }
                let old = jobs;
                let mut new_jobs = Vec::with_capacity(n_tasks);
                for c in 0..3 {
                    let start = new_jobs.len();
                    for (i, j) in old.iter().enumerate() {
                        if core_of[i] == c {
                            new_jobs.push(*j);
                        }
                    }
                    segs[c] = (start, new_jobs.len() - start);
                }
                jobs = new_jobs;
            }
        } else {
            segs[0] = (0, n_tasks);
        }

        // Build per-job register programs.
        let job_bands: Vec<Option<(usize, usize)>> = jobs
            .iter()
            .map(|j| Some((j.tile.oy0, j.tile.m)))
            .collect();
        let job_in_rows: Vec<Option<(usize, usize)>> = jobs
            .iter()
            .map(|j| Some((j.tile.rs, j.tile.h_sub)))
            .collect();
        let job_chan: Vec<Option<(usize, usize)>> = jobs
            .iter()
            .map(|j| {
                let bd = &block_datas[j.bi];
                Some((bd.c0, bd.real_out))
            })
            .collect();
        let block_count = block_datas.len();
        let mut regs_per_job: Vec<Vec<u64>> = Vec::with_capacity(n_tasks);
        for j in &jobs {
            let bd = &block_datas[j.bi];
            let t = j.tile;
            let ih_j = t.h_sub.max(4);
            let icp = bd.icp;
            let ocp = bd.ocp;
            let in_bytes = if is_dw {
                ((bd.c0 / 16) as u64) * (input_plane_stride as u64) * 16
                    + (t.rs as u64) * (in_w as u64) * 16
            } else if use_argb {
                (t.rs as u64) * (in_w as u64) * (s.in_c as u64)
            } else {
                (t.rs as u64) * (in_w as u64) * 16
            };
            let out_bytes_off = (((bd.c0 / 16) as u64) * (out_ws as u64)
                + (t.oy0 as u64) * (out_w as u64))
                * 16;
            let (line_stride, surf_stride) = if use_argb {
                (
                    in_w as u32,
                    (in_w * s.in_h.saturating_sub(1)) as u32,
                )
            } else {
                (
                    (in_w * 4) as u32,
                    input_plane_stride.saturating_sub(4 * in_w) as u32,
                )
            };
            let ew_job = ew_params.as_ref().map(|&(ew, scale, shift, offset)| {
                let plane = ew.plane_stride_atoms as u64;
                let dma = ew.dma
                    + ((bd.c0 / 16) as u64) * plane * 16
                    + (t.oy0 as u64) * (out_w as u64) * 16;
                EwJob {
                    dma,
                    plane_atoms: ew.plane_stride_atoms as u32,
                    scale,
                    shift,
                    offset,
                    relu_before: ew.relu_before,
                }
            });
            let regs = make_job_regs_i8(
                bd.in_real,
                icp,
                ocp,
                bd.out_real,
                bd.weight_kernels,
                is_dw,
                kh,
                kw,
                s.stride_h,
                s.stride_w,
                ih_j,
                in_w,
                t.pad_top,
                s.pad_left,
                t.m,
                out_w,
                out_ws,
                line_stride,
                surf_stride,
                input_dma + in_bytes,
                weight_buf.dma_addr() + w_offs[j.bi] as u64,
                out_dma + out_bytes_off,
                bias_buf.dma_addr() + b_offs[j.bi] as u64,
                &q,
                cvt_mul_shift,
                bs_shift,
                ew_job,
                use_argb,
            );
            regs_per_job.push(regs);
        }
        let mut bases = Vec::with_capacity(n_tasks);
        let mut regcmd_words = 0usize;
        for regs in &regs_per_job {
            bases.push(regcmd_words);
            regcmd_words += align_up(regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
        }
        let is_seg_end = |ji: usize| -> bool {
            if !multicore {
                ji + 1 == n_tasks
            } else {
                segs.iter().any(|&(st, cnt)| cnt > 0 && ji + 1 == st + cnt)
            }
        };
        let mut regcmd = dev.alloc(regcmd_words.max(16) * 8, data_flags)?;
        let mut tasks = dev.alloc(n_tasks * std::mem::size_of::<RknpuTask>(), task_flags)?;
        let mut words = vec![0u64; regcmd_words];
        let enable = e(T_PC, PC_OPERATION_ENABLE, 0x1d);
        let tsize = std::mem::size_of::<RknpuTask>();
        for (ji, regs) in regs_per_job.iter().enumerate() {
            let base = bases[ji];
            words[base..base + regs.len()].copy_from_slice(regs);
            let tail: [u64; 4] = if !is_seg_end(ji) {
                let next_addr = regcmd.dma_addr() + (bases[ji + 1] * 8) as u64;
                let next_len = regs_per_job[ji + 1].len();
                [
                    e(T_PC_REG, PC_BASE_ADDRESS, (next_addr & 0xffff_fff0) as u32),
                    e(
                        T_PC_REG,
                        PC_REGISTER_AMOUNTS,
                        (div_ceil(next_len, 2) + 1) as u32,
                    ),
                    e(T_VERSION, 0, 0),
                    enable,
                ]
            } else {
                [
                    e(T_PC_REG, PC_BASE_ADDRESS, 0),
                    e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
                    e(T_VERSION, 0, 0),
                    enable,
                ]
            };
            words[base + regs.len()..base + regs.len() + 4].copy_from_slice(&tail);
            let task = RknpuTask {
                op_idx: 1,
                enable_mask: 0xd,
                int_mask: (1 << 8) | (1 << 9),
                int_clear: 0x1ffff,
                regcfg_amount: regs.len() as u32,
                regcmd_addr: regcmd.dma_addr() + (base * 8) as u64,
                ..Default::default()
            };
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    (&task as *const RknpuTask) as *const u8,
                    tsize,
                )
            };
            tasks.as_mut_slice()[ji * tsize..ji * tsize + bytes.len()]
                .copy_from_slice(bytes);
        }
        write_u64_slice(&mut regcmd, &words);
        if cacheable {
            regcmd.sync_to_device()?;
            tasks.sync_to_device()?;
        }

        Ok(ConvI8Model {
            shape: *s,
            is_dw,
            out_h,
            out_w,
            out_c,
            out_c_padded,
            out_ws,
            out_c1_alloc,
            q,
            in_c: s.in_c,
            in_h,
            in_w,
            in_icp,
            direct: direct.is_some(),
            direct_dma: direct.map(|d| d.dma),
            argb: use_argb,
            input_buf,
            out_buf,
            out_dma,
            out_ext_ptr,
            weight_buf,
            bias_buf,
            regcmd,
            tasks,
            n_tasks,
            multicore,
            segs,
            cacheable,
            job_bases: bases,
            job_lens: regs_per_job.iter().map(|r| r.len()).collect(),
            job_bands,
            job_in_rows,
            job_chan,
            block_count,
        })
    }

    pub fn job_band(&self, ji: usize) -> Option<(usize, usize)> {
        self.job_bands.get(ji).copied().flatten()
    }
    pub fn job_in_rows(&self, ji: usize) -> Option<(usize, usize)> {
        self.job_in_rows.get(ji).copied().flatten()
    }
    pub fn job_chan(&self, ji: usize) -> Option<(usize, usize)> {
        self.job_chan.get(ji).copied().flatten()
    }
    pub fn block_count(&self) -> usize {
        self.block_count
    }
    pub fn seg(&self, c: usize) -> (usize, usize) {
        self.segs[c]
    }
    pub fn direct_dma(&self) -> Option<u64> {
        self.direct_dma
    }
    pub fn multicore_for_test(&self) -> bool {
        self.multicore
    }
    pub fn n_tasks(&self) -> usize {
        self.n_tasks
    }
    pub fn out_dma(&self) -> u64 {
        self.out_dma
    }
    pub fn out_c1_alloc(&self) -> usize {
        self.out_c1_alloc
    }
    pub fn out_ws(&self) -> usize {
        self.out_ws
    }
    pub fn submit_with_sync(&self, dev: &Device, sync_out: bool) -> io::Result<()> {
        self.submit_with_options(dev, sync_out, true)
    }

    /// Submit without waiting for completion (driver queues jobs per core in
    /// order; a later blocking submit or driver job barrier orders them).
    pub fn submit_async(&self, dev: &Device) -> io::Result<()> {
        self.submit_with_options(dev, false, false)
    }

    /// Build the submit descriptor for this model (used by normal submits
    /// and by the batched kernel job path).
    pub fn make_submit(&self, block: bool) -> RknpuSubmit {
        let mut subcore = [
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
        ];
        let core_mask = if self.multicore {
            for ci in 0..3 {
                let (st, cnt) = self.segs[ci];
                subcore[2 + ci] = RknpuSubcoreTask {
                    task_start: st as u32,
                    task_number: cnt as u32,
                };
            }
            0x7u32
        } else {
            subcore[0] = RknpuSubcoreTask {
                task_start: 0,
                task_number: self.n_tasks as u32,
            };
            1u32
        };
        let mut submit_flags = if std::env::var("RSRCNN_I8_PP").as_deref() != Ok("0") {
            RKNPU_JOB_PC | RKNPU_JOB_PINGPONG
        } else {
            RKNPU_JOB_PC | RKNPU_JOB_BLOCK
        };
        if !block {
            submit_flags |= RKNPU_JOB_NONBLOCK;
        }
        RknpuSubmit {
            flags: submit_flags,
            timeout: 6000,
            task_start: 0,
            task_number: self.n_tasks as u32,
            task_counter: 0,
            priority: 0,
            task_obj_addr: self.tasks.obj_addr(),
            iommu_domain_id: 0,
            reserved: 0,
            task_base_addr: 0,
            hw_elapse_time: 0,
            core_mask,
            fence_fd: -1,
            subcore_task: subcore,
        }
    }

    fn submit_with_options(
        &self,
        dev: &Device,
        sync_out: bool,
        block: bool,
    ) -> io::Result<()> {
        super::ensure_family(dev, super::FAMILY_CNA)?;
        let mut submit = self.make_submit(block);
        dev.submit(&mut submit)?;
        if sync_out && self.cacheable && self.out_ext_ptr.is_none() {
            let bytes = ((self.out_c + 15) / 16) * self.out_ws * 16;
            self.out_buf.sync_from_device_range(0, bytes)?;
        }
        Ok(())
    }

    pub fn submit(&self, dev: &Device) -> io::Result<()> {
        self.submit_with_sync(dev, true)
    }

    /// Quantize NCHW fp32 into the owned input cube (for the graph input layer).
    pub fn fill_from_nchw_f32(&mut self, src: &[f32], h: usize, w: usize) -> io::Result<()> {
        let buf = self.input_buf.as_mut().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "ConvI8Model::fill_from_nchw_f32: model has direct input",
            )
        })?;
        assert_eq!((h, w), (self.in_h, self.in_w));
        assert_eq!(src.len(), self.in_c * h * w);
        let tfill = std::time::Instant::now();
        let raw = buf.as_mut_slice();
        let inv = 1.0f32 / self.q.in_scale;
        let zp = self.q.in_zp as f32;
        let plane = h * w;
        if self.argb {
            if self.in_c == 3 {
                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    unsafe {
                        let s0 = &src[0..plane];
                        let s1 = &src[plane..2 * plane];
                        let s2 = &src[2 * plane..3 * plane];
                        let vinv = vdupq_n_f32(inv);
                        let vzp = vdupq_n_f32(zp);
                        let vz16 = vdup_n_s16(0);
                        let idx: [u8; 16] = [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 16, 16, 16, 16];
                        let vt = vld1q_u8(idx.as_ptr());
                        let base_ptr = raw.as_mut_ptr();
                        let mut p = 0usize;
                        macro_rules! pack16 {
                            ($s:expr, $pp:expr) => {{
                                let sp = $s.as_ptr().add($pp);
                                let y0 = vcvtnq_s32_f32(vfmaq_f32(
                                    vzp, vld1q_f32(sp), vinv));
                                let y1 = vcvtnq_s32_f32(vfmaq_f32(
                                    vzp, vld1q_f32(sp.add(4)), vinv));
                                let y2 = vcvtnq_s32_f32(vfmaq_f32(
                                    vzp, vld1q_f32(sp.add(8)), vinv));
                                let y3 = vcvtnq_s32_f32(vfmaq_f32(
                                    vzp, vld1q_f32(sp.add(12)), vinv));
                                let t01 = vqmovn_high_s32(vqmovn_s32(y0), y1);
                                let t23 = vqmovn_high_s32(vqmovn_s32(y2), y3);
                                let lo = vqmovn_s16(t01);
                                vreinterpretq_u8_s8(vqmovn_high_s16(lo, t23))
                            }};
                        }
                        while p + 64 <= plane {
                            for k in 0..4 {
                                let q = p + k * 16;
                                let rv = pack16!(s0, q);
                                let gv = pack16!(s1, q);
                                let bv = pack16!(s2, q);
                                vst3q_u8(
                                    base_ptr.add(q * 3),
                                    uint8x16x3_t(rv, gv, bv),
                                );
                            }
                            p += 64;
                        }
                        while p + 16 <= plane {
                            let rv = pack16!(s0, p);
                            let gv = pack16!(s1, p);
                            let bv = pack16!(s2, p);
                            vst3q_u8(base_ptr.add(p * 3), uint8x16x3_t(rv, gv, bv));
                            p += 16;
                        }
                        macro_rules! do4 {
                            ($pp:expr) => {{
                                let pp = $pp;
                                let x0 = vld1q_f32(s0.as_ptr().add(pp));
                                let x1 = vld1q_f32(s1.as_ptr().add(pp));
                                let x2 = vld1q_f32(s2.as_ptr().add(pp));
                                let y0 = vcvtnq_s32_f32(vfmaq_f32(vzp, x0, vinv));
                                let y1 = vcvtnq_s32_f32(vfmaq_f32(vzp, x1, vinv));
                                let y2 = vcvtnq_s32_f32(vfmaq_f32(vzp, x2, vinv));
                                let a16 = vqmovn_s32(y0);
                                let b16 = vqmovn_s32(y1);
                                let c16 = vqmovn_s32(y2);
                                let ab8 = vqmovn_s16(vcombine_s16(a16, b16));
                                let c8 = vqmovn_s16(vcombine_s16(c16, vz16));
                                let abc = vcombine_s8(ab8, c8);
                                let outp =
                                    vqtbl1q_u8(vreinterpretq_u8_s8(abc), vt);
                                // 12 valid bytes; the next chunk overwrites the
                                // 4-byte tail, and the guard covers the final one.
                                vst1q_u8(base_ptr.add(pp * 3), outp);
                            }};
                        }
                        while p + 4 <= plane {
                            do4!(p);
                            p += 4;
                        }
                        while p < plane {
                            let off = p * 3;
                            let q0 = (s0[p] * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
                            let q1 = (s1[p] * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
                            let q2 = (s2[p] * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
                            raw[off] = q0;
                            raw[off + 1] = q1;
                            raw[off + 2] = q2;
                            p += 1;
                        }
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for p in 0..plane {
                    let off = p * 3;
                    raw[off] = (src[p] * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
                    raw[off + 1] =
                        (src[plane + p] * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
                    raw[off + 2] =
                        (src[2 * plane + p] * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
                }
            } else {
                for p in 0..plane {
                    for c in 0..self.in_c {
                        let x = src[c * plane + p];
                        let qv = (x * inv + zp).round().clamp(-128.0, 127.0) as i8;
                        raw[p * self.in_c + c] = qv as u8;
                    }
                }
            }
            return buf.sync_to_device_range(0, plane * self.in_c);
        }
        if self.in_c == 3 {
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                unsafe {
                let s0 = &src[0..plane];
                let s1 = &src[plane..2 * plane];
                let s2 = &src[2 * plane..3 * plane];
                let vinv = vdupq_n_f32(inv);
                let vzp = vdupq_n_f32(zp);
                let vz16 = vdup_n_s16(0);
                let vz8 = vdup_n_s8(0);
                let idx0: [u8; 16] = [0, 1, 2, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16];
                let idx1: [u8; 16] = [4, 5, 6, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16];
                let idx2: [u8; 16] = [8, 9, 10, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16];
                let idx3: [u8; 16] = [12, 13, 14, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16];
                let vt0 = vld1q_u8(idx0.as_ptr());
                let vt1 = vld1q_u8(idx1.as_ptr());
                let vt2 = vld1q_u8(idx2.as_ptr());
                let vt3 = vld1q_u8(idx3.as_ptr());
                let mut p = 0usize;
                while p + 4 <= plane {
                    let x0 = vld1q_f32(s0.as_ptr().add(p));
                    let x1 = vld1q_f32(s1.as_ptr().add(p));
                    let x2 = vld1q_f32(s2.as_ptr().add(p));
                    let y0 = vcvtnq_s32_f32(vfmaq_f32(vzp, x0, vinv));
                    let y1 = vcvtnq_s32_f32(vfmaq_f32(vzp, x1, vinv));
                    let y2 = vcvtnq_s32_f32(vfmaq_f32(vzp, x2, vinv));
                    let a_vec = vcombine_s8(
                        vqmovn_s16(vcombine_s16(vqmovn_s32(y0), vz16)),
                        vz8,
                    );
                    let b_vec = vcombine_s8(
                        vqmovn_s16(vcombine_s16(vqmovn_s32(y1), vz16)),
                        vz8,
                    );
                    let c_vec = vcombine_s8(
                        vqmovn_s16(vcombine_s16(vqmovn_s32(y2), vz16)),
                        vz8,
                    );
                    let zero = vdupq_n_s8(0);
                    let ab = vzip1q_u8(vreinterpretq_u8_s8(a_vec), vreinterpretq_u8_s8(b_vec));
                    let cd = vzip1q_u8(vreinterpretq_u8_s8(c_vec), vreinterpretq_u8_s8(zero));
                    let packed = vzip1q_u16(
                        vreinterpretq_u16_u8(ab),
                        vreinterpretq_u16_u8(cd),
                    );
                    let base_ptr = raw.as_mut_ptr();
                    let packed8 = vreinterpretq_u8_u16(packed);
                    let o0 = vqtbl1q_u8(packed8, vt0);
                    let o1 = vqtbl1q_u8(packed8, vt1);
                    let o2 = vqtbl1q_u8(packed8, vt2);
                    let o3 = vqtbl1q_u8(packed8, vt3);
                    vst1q_u8(base_ptr.add(p * 16), o0);
                    vst1q_u8(base_ptr.add((p + 1) * 16), o1);
                    vst1q_u8(base_ptr.add((p + 2) * 16), o2);
                    vst1q_u8(base_ptr.add((p + 3) * 16), o3);
                    p += 4;
                }
                while p < plane {
                    let off = p * 16;
                    let w32 = ((s0[p] * inv + zp).round().clamp(-128.0, 127.0) as i32 as i8
                        as u8) as u32
                        | (((s1[p] * inv + zp).round().clamp(-128.0, 127.0) as i32 as i8
                            as u8) as u32)
                            << 8
                        | (((s2[p] * inv + zp).round().clamp(-128.0, 127.0) as i32 as i8
                            as u8) as u32)
                            << 16;
                    (raw.as_mut_ptr().add(off) as *mut u32)
                        .write_unaligned(w32.to_le());
                    p += 1;
                }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let s0 = &src[0..plane];
                let s1 = &src[plane..2 * plane];
                let s2 = &src[2 * plane..3 * plane];
                for p in 0..plane {
                    let off = p * 16;
                    raw[off] = (s0[p] * inv + zp).round().clamp(-128.0, 127.0) as i32 as i8 as u8;
                    raw[off + 1] = (s1[p] * inv + zp).round().clamp(-128.0, 127.0) as i32 as i8 as u8;
                    raw[off + 2] = (s2[p] * inv + zp).round().clamp(-128.0, 127.0) as i32 as i8 as u8;
                }
            }
        } else {
            let c1 = (self.in_c + 15) / 16;
            for p in 0..plane {
                for g in 0..c1 {
                    let off = (g * plane + p) * 16;
                    let lanes = (self.in_c - g * 16).min(16);
                    for lane in 0..lanes {
                        let x = src[(g * 16 + lane) * plane + p];
                        let qv = (x * inv + zp).round().clamp(-128.0, 127.0) as i8;
                        raw[off + lane] = qv as u8;
                    }
                }
            }
        }
        let tloop = tfill.elapsed();
        let c1_real = (self.in_c + 15) / 16;
        let r = buf.sync_to_device_range(0, c1_real * plane * 16);
        if std::env::var("RSRCNN_TIMING_VERBOSE").is_ok() {
            eprintln!("  fill loop={:?} sync={:?}", tloop, tfill.elapsed() - tloop);
        }
        r
    }

    /// Size in bytes of the packed ARGB int8 input consumed by this model,
    /// if this is an ARGB (3-channel packed) input model.
    pub fn packed_input_len(&self) -> Option<usize> {
        if self.argb && self.in_c == 3 && self.input_buf.is_some() {
            Some(self.in_h * self.in_w * 3)
        } else {
            None
        }
    }

    /// Copy of the currently filled packed int8 RGB input (for prequantized
    /// input reuse).
    pub fn packed_input_snapshot(&self) -> Option<Vec<u8>> {
        let n = self.packed_input_len()?;
        let buf = self.input_buf.as_ref()?;
        Some(buf.as_slice()[..n].to_vec())
    }

    /// Copy pre-quantized packed RGB int8 bytes into the input buffer.  The
    /// byte layout is `[pixel0_rgb, pixel1_rgb, ...]` (`w*h*3` bytes), the
    /// same layout produced by `fill_from_nchw_f32` for an ARGB input model.
    pub fn fill_packed_argb(&mut self, packed: &[u8]) -> io::Result<()> {
        let need = self.packed_input_len().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "ConvI8Model::fill_packed_argb: model is not an ARGB input",
            )
        })?;
        if packed.len() != need {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "ConvI8Model::fill_packed_argb: packed len {} != {}",
                    packed.len(),
                    need
                ),
            ));
        }
        let buf = self.input_buf.as_mut().unwrap();
        buf.as_mut_slice()[..need].copy_from_slice(packed);
        buf.sync_to_device_range(0, need)
    }

    /// Quantize a length-`in_c` vector into row 0 of a 4-row feature cube
    /// (used for the int8 Gemm head; rows 1..3 stay zero).
    pub fn fill_gemv_f32(&mut self, src: &[f32]) -> io::Result<()> {
        let buf = self.input_buf.as_mut().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "ConvI8Model::fill_gemv_f32: model has direct input",
            )
        })?;
        assert_eq!(src.len(), self.in_c);
        assert_eq!((self.in_h, self.in_w), (4, 1));
        let inv = 1.0f32 / self.q.in_scale;
        let zp = self.q.in_zp as f32;
        let raw = buf.as_mut_slice();
        let c1 = self.in_icp / 16;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let vinv = vdupq_n_f32(inv);
            let vzp = vdupq_n_f32(zp);
            for g in 0..c1 {
                let base = g * 4 * 16;
                let lanes = (self.in_c - g * 16).min(16);
                if lanes == 16 {
                    let sp = src.as_ptr().add(g * 16);
                    macro_rules! q4 {
                        ($off:expr) => {{
                            vcvtnq_s32_f32(vfmaq_f32(
                                vzp, vld1q_f32(sp.add($off)), vinv))
                        }};
                    }
                    let y0 = q4!(0);
                    let y1 = q4!(4);
                    let y2 = q4!(8);
                    let y3 = q4!(12);
                    let lo = vqmovn_s16(vcombine_s16(
                        vqmovn_s32(y0), vqmovn_s32(y1)));
                    let hi = vqmovn_s16(vcombine_s16(
                        vqmovn_s32(y2), vqmovn_s32(y3)));
                    vst1q_s8(
                        raw.as_mut_ptr().add(base) as *mut i8,
                        vcombine_s8(lo, hi),
                    );
                } else {
                    for lane in 0..lanes {
                        let x = src[g * 16 + lane];
                        raw[base + lane] =
                            (x * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
                    }
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for g in 0..c1 {
            let base = g * 4 * 16;
            let lanes = (self.in_c - g * 16).min(16);
            for lane in 0..lanes {
                let x = src[g * 16 + lane];
                raw[base + lane] = (x * inv + zp).round().clamp(-128.0, 127.0) as i8 as u8;
            }
        }
        buf.sync_to_device_range(0, c1 * 4 * 16)
    }

    /// Read the real first row of a 4-row quantized Gemm output and dequantize.
    pub fn read_gemv_dequant(&self, n: usize) -> Vec<f32> {
        let raw = self.out_raw();
        let plane = self.out_h * self.out_w;
        let q = self.q;
        let mut out = vec![0f32; n];
        let mut oc = 0usize;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let zpv = vdupq_n_s32(q.out_zp);
            let sc = vdupq_n_f32(q.out_scale);
            while oc + 16 <= n {
                let g = oc / 16;
                let idx = g * plane * 16;
                let v = vld1q_s8(raw.as_ptr().add(idx) as *const i8);
                let lo16 = vmovl_s8(vget_low_s8(v));
                let hi16 = vmovl_s8(vget_high_s8(v));
                let v0 = vmovl_s16(vget_low_s16(lo16));
                let v1 = vmovl_s16(vget_high_s16(lo16));
                let v2 = vmovl_s16(vget_low_s16(hi16));
                let v3 = vmovl_s16(vget_high_s16(hi16));
                let op = out.as_mut_ptr().add(oc);
                vst1q_f32(op, vmulq_f32(vcvtq_f32_s32(vsubq_s32(v0, zpv)), sc));
                vst1q_f32(op.add(4), vmulq_f32(vcvtq_f32_s32(vsubq_s32(v1, zpv)), sc));
                vst1q_f32(op.add(8), vmulq_f32(vcvtq_f32_s32(vsubq_s32(v2, zpv)), sc));
                vst1q_f32(op.add(12), vmulq_f32(vcvtq_f32_s32(vsubq_s32(v3, zpv)), sc));
                oc += 16;
            }
        }
        for i in oc..n {
            let g = i / 16;
            let lane = i % 16;
            let idx = (g * plane) * 16 + lane;
            out[i] = (raw[idx] as i8 as f32 - q.out_zp as f32) * q.out_scale;
        }
        out
    }

    pub fn sync_out_cache(&self) -> io::Result<()> {
        if self.cacheable && self.out_ext_ptr.is_none() {
            let bytes = ((self.out_c + 15) / 16) * self.out_ws * 16;
            self.out_buf.sync_from_device_range(0, bytes)?;
        }
        Ok(())
    }

    /// Raw native cube bytes `[c1][H*W][16]` (sync first via submit/sync_out_cache).
    pub fn out_raw(&self) -> &[u8] {
        if let Some(p) = self.out_ext_ptr {
            let len = self.out_c1_alloc * self.out_ws * 16;
            unsafe { std::slice::from_raw_parts(p as *const u8, len) }
        } else {
            self.out_buf.as_slice()
        }
    }

    /// Read real channels out of the native cube into NCHW i8.
    pub fn read_out_nchw_i8(&self) -> Vec<i8> {
        let raw = self.out_raw();
        let plane = self.out_h * self.out_w;
        let mut out = vec![0i8; self.out_c * plane];
        for c in 0..self.out_c {
            let g = c / 16;
            let lane = c % 16;
            for p in 0..plane {
                out[c * plane + p] = raw[(g * plane + p) * 16 + lane] as i8;
            }
        }
        out
    }
}


/// One prebuilt multi-model 3-core chained job: all per-core tasks of each
/// model run back-to-back on the same core, with no cross-core dependencies.
/// The models' regcmd buffers are patched once at preparation time.
pub struct ChainedI8Job {
    tasks: Buffer,
    total_tasks: usize,
    starts: [usize; 3],
    counts: [usize; 3],
    single_core: bool,
}

impl ChainedI8Job {
    pub fn n_tasks(&self) -> usize {
        self.total_tasks
    }

    pub fn submit(&self, dev: &Device) -> io::Result<()> {
        self.submit_with_block(dev, true)
    }

    pub fn submit_async(&self, dev: &Device) -> io::Result<()> {
        self.submit_with_block(dev, false)
    }

    pub fn make_submit(&self, block: bool) -> RknpuSubmit {
        let mut subcore = [RknpuSubcoreTask::default(); 5];
        let core_mask;
        if self.single_core {
            subcore[0] = RknpuSubcoreTask {
                task_start: 0,
                task_number: self.total_tasks as u32,
            };
            core_mask = 1u32;
        } else {
            for c in 0..3 {
                subcore[2 + c] = RknpuSubcoreTask {
                    task_start: self.starts[c] as u32,
                    task_number: self.counts[c] as u32,
                };
            }
            core_mask = 0x7u32;
        }
        let mut submit_flags = if std::env::var("RSRCNN_I8_PP").as_deref() != Ok("0") {
            RKNPU_JOB_PC | RKNPU_JOB_PINGPONG
        } else {
            RKNPU_JOB_PC | RKNPU_JOB_BLOCK
        };
        if !block {
            submit_flags |= RKNPU_JOB_NONBLOCK;
        }
        RknpuSubmit {
            flags: submit_flags,
            timeout: 6000,
            task_start: 0,
            task_number: self.total_tasks as u32,
            task_counter: 0,
            priority: 0,
            task_obj_addr: self.tasks.obj_addr(),
            iommu_domain_id: 0,
            reserved: 0,
            task_base_addr: 0,
            hw_elapse_time: 0,
            core_mask,
            fence_fd: -1,
            subcore_task: subcore,
        }
    }

    fn submit_with_block(&self, dev: &Device, block: bool) -> io::Result<()> {
        super::ensure_family(dev, super::FAMILY_CNA)?;
        let mut submit = self.make_submit(block);
        dev.submit(&mut submit)?;
        Ok(())
    }
}

/// Prepare a single 3-core job chaining `indices` (in order) from `models`.
/// Requires every model to be multicore with the same per-core segment layout
/// and identical row-band metadata on each core (so every task in a later
/// pointwise model depends only on earlier tasks on that same core).
pub fn prepare_chained_i8_job(
    dev: &Device,
    models: &mut [ConvI8Model],
    indices: &[usize],
) -> io::Result<ChainedI8Job> {
    if indices.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "prepare_chained_i8_job: empty indices",
        ));
    }
    for &i in indices {
        if i >= models.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prepare_chained_i8_job: bad model index",
            ));
        }
    }
    let single_core = !models[indices[0]].multicore;
    for &i in indices {
        let m = &models[i];
        if m.multicore != !single_core {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prepare_chained_i8_job: mixed core plans",
            ));
        }
        if m.multicore {
            if m.segs.iter().any(|&(_, c)| c == 0) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "prepare_chained_i8_job: model is not 3-core multicore",
                ));
            }
        } else if m.segs[0] != (0, m.n_tasks)
            || m.segs[1].1 != 0
            || m.segs[2].1 != 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prepare_chained_i8_job: bad single-core segments",
            ));
        }
    }
    // Validate layout compatibility before mutating anything.
    for w in indices.windows(2) {
        let (ia, ib) = (w[0], w[1]);
        let (left, right) = models.split_at_mut(ib);
        let a = &left[ia];
        let b = &right[0];
        if b.direct_dma != Some(a.out_dma()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prepare_chained_i8_job: next model does not read this output",
            ));
        }
        if !single_core {
            let chan_mode = a.block_count > 1 || b.block_count > 1;
            if chan_mode && (a.block_count <= 1 || b.block_count <= 1) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "prepare_chained_i8_job: mixed channel/row split",
                ));
            }
            for c in 0..3 {
                let (sta, cnta) = a.segs[c];
                let (stb, cntb) = b.segs[c];
                if cnta == 0 || cntb == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "prepare_chained_i8_job: empty core segment",
                    ));
                }
                if chan_mode {
                    if cnta != cntb {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "prepare_chained_i8_job: mixed channel split task counts",
                        ));
                    }
                    for k in 0..cnta {
                        if a.job_band(sta + k) != b.job_in_rows(stb + k) {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "prepare_chained_i8_job: row bands differ",
                            ));
                        }
                        if a.job_chan(sta + k) != b.job_chan(stb + k) {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "prepare_chained_i8_job: channel blocks differ",
                            ));
                        }
                    }
                    continue;
                }
                // Row-split chains: all of A's tasks on a core complete before
                // any of B's tasks on that core start, so B's input rows only
                // need to be covered by the union of A's output bands on that
                // core. This allows A to use coarser bands (e.g. 3 tasks)
                // feeding B's finer bands (e.g. 6 tasks).
                let mut iv: Vec<(usize, usize)> = Vec::with_capacity(cnta);
                for k in 0..cnta {
                    let (oy, m) = a.job_band(sta + k).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "prepare_chained_i8_job: missing output band",
                        )
                    })?;
                    iv.push((oy, oy + m));
                }
                iv.sort_unstable();
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(iv.len());
                for (s0, e0) in iv {
                    if let Some(last) = merged.last_mut() {
                        if s0 <= last.1 {
                            if e0 > last.1 {
                                last.1 = e0;
                            }
                            continue;
                        }
                    }
                    merged.push((s0, e0));
                }
                for k in 0..cntb {
                    let (rs, m) = b.job_in_rows(stb + k).ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "prepare_chained_i8_job: missing input band",
                        )
                    })?;
                    let end = rs + m;
                    let covered = merged
                        .iter()
                        .any(|&(s0, e0)| s0 <= rs && end <= e0);
                    if !covered {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "prepare_chained_i8_job: row bands not covered",
                        ));
                    }
                }
            }
        }
    }
    // Patch each model's per-core last-task trailer to the next model's
    // per-core first task.
    for w in indices.windows(2) {
        let (ia, ib) = (w[0], w[1]);
        let (left, right) = models.split_at_mut(ib);
        let a = &mut left[ia];
        let b = &right[0];
        let enable = e(T_PC, PC_OPERATION_ENABLE, 0x1d);
        let ncores = if single_core { 1 } else { 3 };
        for c in 0..ncores {
            let (st_a, cnt_a) = a.segs[c];
            let last = st_a + cnt_a - 1;
            let tail = a.job_bases[last] + a.job_lens[last];
            let b_first = b.segs[c].0;
            let next_addr =
                b.regcmd.dma_addr() + (b.job_bases[b_first] * 8) as u64;
            let next_len = b.job_lens[b_first];
            let words: [u64; 4] = [
                e(T_PC_REG, PC_BASE_ADDRESS, (next_addr & 0xffff_fff0) as u32),
                e(
                    T_PC_REG,
                    PC_REGISTER_AMOUNTS,
                    (div_ceil(next_len, 2) + 1) as u32,
                ),
                e(T_VERSION, 0, 0),
                enable,
            ];
            {
                let raw = a.regcmd.as_slice().as_ptr() as *mut u8;
                for (k, w) in words.iter().enumerate() {
                    let off = (tail + k) * 8;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            w.to_le_bytes().as_ptr(),
                            raw.add(off),
                            8,
                        );
                    }
                }
            }
        }
        a.regcmd.sync_to_device()?;
    }
    // Build combined task descriptors in core-major blocks.
    let tsize = std::mem::size_of::<RknpuTask>();
    let mut per_core = [0usize; 3];
    if single_core {
        per_core[0] = indices.iter().map(|&i| models[i].n_tasks).sum();
    } else {
        for &i in indices {
            for c in 0..3 {
                per_core[c] += models[i].segs[c].1;
            }
        }
    }
    let total: usize = per_core.iter().sum();
    let data_flags =
        RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;
    let mut all_tasks = dev.alloc(total * tsize, task_flags)?;
    all_tasks.as_mut_slice().fill(0);
    let mut starts = [0usize; 3];
    let mut off = 0usize;
    if single_core {
        starts[0] = 0;
        for &i in indices {
            let m = &models[i];
            let src = m.tasks.as_slice();
            let nbytes = m.n_tasks * tsize;
            all_tasks.as_mut_slice()[off * tsize..off * tsize + nbytes]
                .copy_from_slice(&src[..nbytes]);
            off += m.n_tasks;
        }
    } else {
        for c in 0..3 {
            starts[c] = off;
            for &i in indices {
                let m = &models[i];
                let (seg_st, seg_cnt) = m.segs[c];
                let src = m.tasks.as_slice();
                let nbytes = seg_cnt * tsize;
                let s0 = seg_st * tsize;
                all_tasks.as_mut_slice()[off * tsize..off * tsize + nbytes]
                    .copy_from_slice(&src[s0..s0 + nbytes]);
                off += seg_cnt;
            }
        }
    }
    all_tasks.sync_to_device()?;
    Ok(ChainedI8Job {
        tasks: all_tasks,
        total_tasks: total,
        starts,
        counts: per_core,
        single_core,
    })
}

/// Experimental: submit a sequence of ConvI8Models as ONE 3-core chained job
/// (one ioctl / one completion IRQ), linking each core's segment end to the
/// next model's segment start on the same core. Requires every model to be
/// multicore with non-empty segments on all 3 cores.
pub fn submit_chained_i8(
    dev: &Device,
    models: &mut [ConvI8Model],
    sync_out_last: bool,
) -> io::Result<()> {
    if models.is_empty() {
        return Ok(());
    }
    let nm = models.len();
    for m in models.iter() {
        if !m.multicore || m.segs.iter().any(|&(_, c)| c == 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "submit_chained_i8: all models must be 3-core multicore",
            ));
        }
    }
    // Patch regcmd trailer links from each model's per-core last job to the
    // next model's per-core first job.
    for i in 0..nm - 1 {
        let (left, right) = models.split_at_mut(i + 1);
        let a = &mut left[i];
        let b = &right[0];
        let enable = e(T_PC, PC_OPERATION_ENABLE, 0x1d);
        for c in 0..3 {
            let (st_a, cnt_a) = a.segs[c];
            let _ = st_a;
            let last = a.segs[c].0 + cnt_a - 1;
            let base = a.job_bases[last];
            let regs_len = a.job_lens[last];
            let tail = base + regs_len;
            let next_base = b.job_bases[b.segs[c].0];
            let next_addr = b.regcmd.dma_addr() + (next_base * 8) as u64;
            let next_len = b.job_lens[b.segs[c].0];
            let words: [u64; 4] = [
                e(T_PC_REG, PC_BASE_ADDRESS, (next_addr & 0xffff_fff0) as u32),
                e(
                    T_PC_REG,
                    PC_REGISTER_AMOUNTS,
                    (div_ceil(next_len, 2) + 1) as u32,
                ),
                e(T_VERSION, 0, 0),
                enable,
            ];
            {
                let raw = a.regcmd.as_slice().as_ptr() as *mut u8;
                for (k, w) in words.iter().enumerate() {
                    let off = (tail + k) * 8;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            w.to_le_bytes().as_ptr(),
                            raw.add(off),
                            8,
                        );
                    }
                }
            }
            a.regcmd.sync_to_device()?;
        }
    }
    // Build a combined task descriptor array in core-major blocks.
    let tsize = std::mem::size_of::<RknpuTask>();
    let mut per_core: [usize; 3] = [0; 3];
    for m in models.iter() {
        for c in 0..3 {
            per_core[c] += m.segs[c].1;
        }
    }
    let total: usize = per_core.iter().sum();
    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;
    let mut all_tasks = dev.alloc(total * tsize, task_flags)?;
    all_tasks.as_mut_slice().fill(0);
    let mut starts = [0usize; 3];
    let mut off = 0usize;
    for c in 0..3 {
        starts[c] = off;
        for m in models.iter() {
            let (seg_st, seg_cnt) = m.segs[c];
            let src = m.tasks.as_slice();
            let nbytes = seg_cnt * tsize;
            let s0 = seg_st * tsize;
            all_tasks.as_mut_slice()[off * tsize..off * tsize + nbytes]
                .copy_from_slice(&src[s0..s0 + nbytes]);
            off += seg_cnt;
        }
    }
    all_tasks.sync_to_device()?;
    super::ensure_family(dev, super::FAMILY_CNA)?;
    let mut subcore = [RknpuSubcoreTask::default(); 5];
    for c in 0..3 {
        subcore[2 + c] = RknpuSubcoreTask {
            task_start: starts[c] as u32,
            task_number: per_core[c] as u32,
        };
    }
    let submit_flags = if std::env::var("RSRCNN_I8_PP").as_deref() != Ok("0") {
        RKNPU_JOB_PC | RKNPU_JOB_PINGPONG
    } else {
        RKNPU_JOB_PC | RKNPU_JOB_BLOCK
    };
    let mut submit = RknpuSubmit {
        flags: submit_flags,
        timeout: 6000,
        task_start: 0,
        task_number: total as u32,
        task_counter: 0,
        priority: 0,
        task_obj_addr: all_tasks.obj_addr(),
        iommu_domain_id: 0,
        reserved: 0,
        task_base_addr: 0,
        hw_elapse_time: 0,
        core_mask: 0x7,
        fence_fd: -1,
        subcore_task: subcore,
    };
    dev.submit(&mut submit)?;
    if sync_out_last {
        models[nm - 1].out_buf.sync_from_device()?;
    }
    Ok(())
}
