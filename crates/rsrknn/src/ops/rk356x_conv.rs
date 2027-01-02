//! Dense FP16 convolution for the RK3566/RK3568 single-core NPU (RKNPU1).
//!
//! Layout and register conventions (verified on RK3566 against vendor
//! librknnrt captures and CPU references):
//!   * input feature: `[C/4][H][W][4]` fp16 (compact plane stride `H*W`),
//!   * weight: `[N/8][C/16][kh*kw][8][16]` fp16,
//!   * output feature: `[N/4][align4(Hout*Wout)][4]` fp16,
//!   * CNA uses 8 x 32 KiB CBUF banks, separate CMAC/ACCU blocks, and the
//!     RK356x precision field positions.

use std::io;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::ioctl::*;
use crate::ops::conv::Conv2dShape;

const FP16_BYTES: usize = 2;
const CBUF_BANK_SIZE: usize = 32768;
const CBUF_BANKS: usize = 8;

const T_CNA: u64 = 0x0201;
const T_CMAC: u64 = 0x0401;
const T_ACCU: u64 = 0x0801;
const T_DPU: u64 = 0x1001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;
const T_NOP: u64 = 0x0001;
const ENABLE_UNITS: u32 = 0x0f;

#[inline]
fn e(target: u64, addr: u64, value: u32) -> u64 {
    (target << 48) | (((value as u64) & 0xffff_ffff) << 16) | (addr & 0xffff)
}

fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

fn u16_bytes(data: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) }
}

fn u64_bytes(data: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) }
}

fn task_bytes(data: &[RknpuTask]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(
            data.as_ptr() as *const u8,
            std::mem::size_of_val(data),
        )
    }
}

fn write_buf(buf: &mut Buffer, bytes: &[u8]) {
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn zero_buf(buf: &mut Buffer) {
    for b in buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
}

/// Register body for a single RK356x dense conv task (no bias/activation).
pub fn encode_conv_body(
    in_h: usize,
    in_w: usize,
    c_pad: usize,
    out_c_pad: usize,
    out_h: usize,
    out_w: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_top: usize,
    pad_left: usize,
    input_dma: u32,
    weight_dma: u32,
    output_dma: u32,
) -> Vec<u64> {
    let in_bytes = c_pad * in_h * in_w * FP16_BYTES;
    let channels_entries = in_w * c_pad / 16;
    let data_banks = in_bytes.div_ceil(CBUF_BANK_SIZE).max(1).min(CBUF_BANKS - 1);
    let weight_banks = CBUF_BANKS - data_banks;
    let cbuf_cfg = ((weight_banks as u32) << 4) | data_banks as u32;
    let grains = in_h.min(stride_h + kh + stride_h * (16 / out_w.max(1)));
    let pad_cfg = ((pad_left as u32) << 4) | pad_top as u32;
    let weight_bytes = out_c_pad * c_pad * kh * kw * FP16_BYTES;
    let weight_per_ch = c_pad * kh * kw * FP16_BYTES;
    let pixels_aligned = align_up(out_h * out_w, 4);
    let mut b = Vec::with_capacity(113);
    let mut r = |target: u64, addr: u64, val: u32| b.push(e(target, addr, val));

    // Sub-unit wake-up.
    r(T_CNA, 0x1004, 0x0000_000e);
    r(T_CMAC, 0x2004, 0x0000_000e);
    r(T_ACCU, 0x3004, 0x0000_000e);
    r(T_CNA, 0x1040, cbuf_cfg);
    r(T_DPU, 0x4004, 0x0000_000e);

    // CNA configuration: FP16, feature grains, strides, geometry.
    r(T_CNA, 0x100c, 0x0000_0220);
    r(T_CNA, 0x1010, (grains as u32) << 4);
    r(T_CNA, 0x1014, ((stride_h as u32) << 3) | stride_w as u32);
    r(T_CNA, 0x1018, 0);
    r(T_CNA, 0x1020, ((in_w as u32) << 16) | in_h as u32);
    r(T_CNA, 0x1024, (((c_pad - 1) as u32) << 16) | c_pad as u32);
    r(T_CNA, 0x1028, out_w as u32);
    r(T_CNA, 0x102c, (out_w * out_h) as u32);
    r(T_CNA, 0x1030, weight_bytes as u32);
    r(T_CNA, 0x1034, weight_per_ch as u32);
    r(T_CNA, 0x1038, ((kw as u32) << 24) | ((kh as u32) << 16) | out_c_pad as u32);
    r(T_CNA, 0x1040, cbuf_cfg);
    r(T_CNA, 0x1044, ((in_w as u32) << 16) | channels_entries as u32);
    r(T_CNA, 0x104c, 0x0000_000a);
    r(T_CNA, 0x1050, 0x0001_0000);
    r(T_CNA, 0x1054, 0x0001_0000);
    r(T_CNA, 0x1058, 0x0001_0000);
    r(T_CNA, 0x105c, 0x0001_0000);
    r(T_CNA, 0x1060, 0);
    r(T_CNA, 0x1064, 0);
    r(T_CNA, 0x1068, pad_cfg);
    r(T_CNA, 0x1070, input_dma);
    r(T_CNA, 0x1074, 0);
    r(T_CNA, 0x1078, 0x0017_1c07);
    r(T_CNA, 0x107c, in_w as u32);
    r(T_CNA, 0x1080, (in_h * in_w) as u32);
    r(T_CNA, 0x1084, ((in_w as u32) << 16) | in_h as u32);
    r(T_CNA, 0x1088, c_pad as u32);
    r(T_CNA, 0x1100, 0);
    r(T_CNA, 0x1104, 0);
    r(T_CNA, 0x1110, weight_dma);
    for off in (0x1114..=0x114c).step_by(4) {
        r(T_CNA, off, 0);
    }
    r(T_CNA, 0x1210, 0);
    for off in (0x1214..=0x1230).step_by(4) {
        r(T_CNA, off, 0);
    }

    // CMAC / ACCU: FP16 multiply/accumulate.
    r(T_CMAC, 0x200c, 0x0000_2001);
    r(T_ACCU, 0x300c, 0x0000_2000);
    r(T_ACCU, 0x3010, (((out_h - 1) as u32) << 16) | (out_w - 1) as u32);
    r(T_ACCU, 0x3014, (out_c_pad - 1) as u32);
    r(T_ACCU, 0x302c, 0);

    // DPU: write FP16 C2=4 feature output.
    r(T_DPU, 0x400c, 0x0000_0108);
    r(T_DPU, 0x4010, 0x4800_0002);
    r(T_DPU, 0x4014, 0);
    r(T_DPU, 0x4020, output_dma);
    r(T_DPU, 0x4024, (8 * pixels_aligned) as u32);
    r(T_DPU, 0x4030, (out_w - 1) as u32);
    r(T_DPU, 0x4034, (out_h - 1) as u32);
    r(T_DPU, 0x4038, 0);
    r(T_DPU, 0x403c, (((out_c_pad - 1) as u32) << 16) | (out_c_pad - 1) as u32);
    r(T_DPU, 0x4040, 0x53);
    r(T_DPU, 0x4044, 0);
    r(T_DPU, 0x4048, 0);
    r(T_DPU, 0x404c, 0);
    r(T_DPU, 0x4050, 0x126);
    r(T_DPU, 0x4054, 0);
    r(T_DPU, 0x4060, 0x53);
    r(T_DPU, 0x4064, 0);
    r(T_DPU, 0x4068, 0);
    r(T_DPU, 0x406c, 0);
    r(T_DPU, 0x4070, 0x383);
    r(T_DPU, 0x4074, 0);
    r(T_DPU, 0x4078, 1);
    r(T_DPU, 0x407c, 0);
    r(T_DPU, 0x4080, 0);
    r(T_DPU, 0x4084, 1);
    r(T_DPU, 0x4088, 0);
    for off in (0x4090..=0x40ac).step_by(4) {
        r(T_DPU, off, 0);
    }
    r(T_DPU, 0x40c0, (16 * pixels_aligned) as u32);
    r(T_DPU, 0x40c4, 0);
    for off in (0x4100..=0x412c).step_by(4) {
        r(T_DPU, off, 0);
    }
    b
}

fn write_chain_rk356x(body: &[u64], regcmd_dma: u64, task: &mut RknpuTask) -> Vec<u64> {
    let total = align_up(body.len() + 4, 2);
    let mut words = vec![0u64; total];
    words[..body.len()].copy_from_slice(body);
    let tail = [
        e(T_NOP, 0, 0),
        e(T_PC_REG, 0x0014, 0),
        e(T_VERSION, 0, 0),
        e(T_PC, 0x0008, ENABLE_UNITS),
    ];
    words[body.len()..body.len() + 4].copy_from_slice(&tail);
    task.regcmd_addr = regcmd_dma;
    task.regcfg_amount = body.len() as u32;
    task.op_idx = 1;
    task.enable_mask = ENABLE_UNITS;
    task.int_mask = (1 << 8) | (1 << 9);
    task.int_clear = 0x1ffff;
    words
}

/// Dense FP16 convolution on RK3566/RK3568, NCHW fp16 input/weight -> NCHW fp32.
pub fn conv2d_f16_rk356x(
    dev: &Device,
    s: Conv2dShape,
    input: &[u16],
    weight: &[u16],
) -> io::Result<Vec<f32>> {
    let unsupported = |msg: String| io::Error::new(io::ErrorKind::Unsupported, msg);
    if s.groups != 1 {
        return Err(unsupported(format!(
            "rk356x dense conv backend: groups={} unsupported (depthwise not yet ported)",
            s.groups
        )));
    }
    if s.kh == 0 || s.kw == 0 || s.kh > 7 || s.kw > 7 {
        return Err(unsupported(format!(
            "rk356x conv kernel {}x{} unsupported",
            s.kh, s.kw
        )));
    }
    if s.stride_h == 0 || s.stride_w == 0 || s.stride_h > 7 || s.stride_w > 7 {
        return Err(unsupported("rk356x conv stride unsupported".into()));
    }
    let out_h = s.out_h();
    let out_w = s.out_w();
    if out_h == 0 || out_w == 0 {
        return Err(unsupported("rk356x conv empty output".into()));
    }
    let c_pad = align_up(s.in_c, 16);
    let out_c_pad = align_up(s.out_c, 8);

    let in_bytes = c_pad * s.in_h * s.in_w * FP16_BYTES;
    let data_banks = in_bytes.div_ceil(CBUF_BANK_SIZE).max(1);
    if data_banks > CBUF_BANKS - 1 {
        return Err(unsupported(format!(
            "rk356x conv input {} bytes needs {} CBUF data banks (max 7)",
            in_bytes, data_banks
        )));
    }
    let weight_banks = CBUF_BANKS - data_banks;
    let weight_bytes = out_c_pad * c_pad * s.kh * s.kw * FP16_BYTES;
    if weight_bytes > weight_banks * CBUF_BANK_SIZE {
        return Err(unsupported(format!(
            "rk356x conv weight {} bytes exceeds {} CBUF banks",
            weight_bytes, weight_banks
        )));
    }

    // Pack input into C2=4 feature planes `[C/4][H][W][4]`.
    let mut packed_in = vec![0u16; c_pad * s.in_h * s.in_w];
    for c in 0..s.in_c {
        let c2 = c / 4;
        let lane = c % 4;
        for p in 0..s.in_h * s.in_w {
            let dst = (c2 * s.in_h * s.in_w + p) * 4 + lane;
            packed_in[dst] = input[c * s.in_h * s.in_w + p];
        }
    }
    // Pack weight into `[N/8][C/16][tap][8][16]`.
    let in_per = s.in_c;
    let kh_kw = s.kh * s.kw;
    let mut packed_w = vec![0u16; out_c_pad * c_pad * kh_kw];
    for oc in 0..s.out_c {
        let n0 = oc / 8;
        let ni = oc % 8;
        for ic in 0..s.in_c {
            let c0 = ic / 16;
            let ci = ic % 16;
            for tap in 0..kh_kw {
                let src = weight[(oc * in_per + ic) * kh_kw + tap];
                let dst = (((n0 * (c_pad / 16) + c0) * kh_kw + tap) * 8 + ni) * 16 + ci;
                packed_w[dst] = src;
            }
        }
    }

    let data_flags = dev.data_alloc_flags();
    let task_flags = dev.task_alloc_flags();
    let mut in_buf = dev.alloc(in_bytes.max(256), data_flags)?;
    let mut w_buf = dev.alloc(weight_bytes.max(256), data_flags)?;
    let align_p = align_up(out_h * out_w, 4);
    let out_bytes = out_c_pad * align_p * FP16_BYTES;
    let mut out_buf = dev.alloc(out_bytes.max(256) + 4096, data_flags)?;
    zero_buf(&mut in_buf);
    zero_buf(&mut w_buf);
    zero_buf(&mut out_buf);
    write_buf(&mut in_buf, u16_bytes(&packed_in));
    write_buf(&mut w_buf, u16_bytes(&packed_w));
    in_buf.sync_to_device()?;
    w_buf.sync_to_device()?;
    out_buf.sync_to_device()?;

    let body = encode_conv_body(
        s.in_h,
        s.in_w,
        c_pad,
        out_c_pad,
        out_h,
        out_w,
        s.kh,
        s.kw,
        s.stride_h,
        s.stride_w,
        s.pad_top,
        s.pad_left,
        in_buf.dma_addr() as u32,
        w_buf.dma_addr() as u32,
        out_buf.dma_addr() as u32,
    );
    let regcmd_bytes = align_up(body.len() + 4, 2) * 8;
    let mut regcmd = dev.alloc(regcmd_bytes.max(256), data_flags)?;
    let mut tasks_buf = dev.alloc(std::mem::size_of::<RknpuTask>().max(64), task_flags)?;
    zero_buf(&mut regcmd);
    zero_buf(&mut tasks_buf);
    let mut task = RknpuTask::default();
    let words = write_chain_rk356x(&body, regcmd.dma_addr(), &mut task);
    write_buf(&mut regcmd, u64_bytes(&words));
    write_buf(&mut tasks_buf, task_bytes(std::slice::from_ref(&task)));
    regcmd.sync_to_device()?;
    tasks_buf.sync_to_device()?;

    crate::ops::ensure_family(dev, crate::ops::FAMILY_CNA)?;
    let mut submit = RknpuSubmit {
        flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK | RKNPU_JOB_PINGPONG,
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
        subcore_task: {
            let mut st = [RknpuSubcoreTask::default(); 5];
            st[0] = RknpuSubcoreTask {
                task_start: 0,
                task_number: 1,
            };
            st
        },
    };
    dev.submit(&mut submit)?;
    out_buf.sync_from_device()?;

    let raw = out_buf.as_slice();
    let words16 =
        unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2) };
    let mut result = vec![0f32; s.out_c * out_h * out_w];
    for oc in 0..s.out_c {
        let c2 = oc / 4;
        let lane = oc % 4;
        for p in 0..out_h * out_w {
            let idx = (c2 * align_p + p) * 4 + lane;
            result[oc * out_h * out_w + p] = crate::half::to_f32(words16[idx]);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(body: &[u64], target: u64, reg: u64) -> Option<u32> {
        body.iter()
            .find(|&&w| (w >> 48) == target && (w & 0xffff) == reg)
            .map(|&w| ((w >> 16) & 0xffff_ffff) as u32)
    }

    #[test]
    fn conv_body_layout() {
        let body = encode_conv_body(
            5, 5, 16, 8, 3, 3, 3, 3, 1, 1, 0, 0, 0x1000, 0x2000, 0x3000,
        );
        assert_eq!(body.len(), 113);
        assert_eq!(get(&body, T_CNA, 0x100c), Some(0x220));
        assert_eq!(get(&body, T_CNA, 0x1014), Some(0x9));
        assert_eq!(get(&body, T_CNA, 0x1038), Some((3 << 24) | (3 << 16) | 8));
        assert_eq!(get(&body, T_CNA, 0x1068), Some(0));
        assert_eq!(get(&body, T_CNA, 0x1080), Some(25));
        assert_eq!(get(&body, T_CMAC, 0x200c), Some(0x2001));
        assert_eq!(get(&body, T_ACCU, 0x300c), Some(0x2000));
        assert_eq!(get(&body, T_ACCU, 0x3010), Some((2 << 16) | 2));
        assert_eq!(get(&body, T_ACCU, 0x3014), Some(7));
        assert_eq!(get(&body, T_DPU, 0x4010), Some(0x4800_0002));
        assert_eq!(get(&body, T_DPU, 0x4024), Some(8 * 12)); // align4(3*3)=12
        assert_eq!(get(&body, T_DPU, 0x40c0), Some(16 * 12));
        assert_eq!(get(&body, T_CNA, 0x1040), Some((7 << 4) | 1));
    }

    #[test]
    fn conv_pad_and_stride_fields() {
        let body = encode_conv_body(
            7, 7, 32, 16, 4, 4, 3, 3, 2, 2, 1, 1, 0x1000, 0x2000, 0x3000,
        );
        assert_eq!(get(&body, T_CNA, 0x1014), Some((2 << 3) | 2));
        assert_eq!(get(&body, T_CNA, 0x1068), Some((1 << 4) | 1));
        assert_eq!(get(&body, T_CNA, 0x1028), Some(4));
        assert_eq!(get(&body, T_CNA, 0x102c), Some(16));
    }
}
