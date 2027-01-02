//! Elementwise FP16 operations for RK3566/RK3568 (DPU + DPU-RDMA).
//!
//! Flat fp16 arrays are viewed as a `C=4, H=elements/4, W=1` feature in the
//! RK356x C2=4 plane layout (`[C/4][H][W][4]`), which is contiguous for a
//! single 4-channel group.  The DPU EW registers and the second operand
//! (DPU_RDMA) configuration follow the RK3566 vendor captures.

use std::io;

use crate::device::Device;
use crate::ioctl::*;
use crate::ops::eltwise::EltwiseOp;

const FP16_BYTES: usize = 2;
const MAX_PIXELS_PER_TASK: usize = 8192; // 13-bit height field, 4 channels per pixel

const T_DPU: u64 = 0x1001;
const T_RDMA: u64 = 0x2001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;
const T_NOP: u64 = 0x0001;
const ENABLE_UNITS: u32 = 0x18; // DPU | DPU_RDMA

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

struct EwConfig {
    ew_cfg: u32,
    data_format: u32,
    bs_cfg: u32,
    reg_4048: u32,
    rdma_feature: u32,
}

fn config(op: EltwiseOp) -> EwConfig {
    match op {
        EltwiseOp::Add => EwConfig {
            ew_cfg: 0x1000_02d0,
            data_format: 0x4800_0002,
            bs_cfg: 0x53,
            reg_4048: 0,
            rdma_feature: 0x14041,
        },
        EltwiseOp::Sub => EwConfig {
            ew_cfg: 0x1000_02d0,
            data_format: 0x4800_0002,
            bs_cfg: 0x42,
            reg_4048: 0xbc00_0000,
            rdma_feature: 0x14041,
        },
        EltwiseOp::Mul => EwConfig {
            ew_cfg: 0x1000_02c4,
            data_format: 0x4800_0002,
            bs_cfg: 0x53,
            reg_4048: 0,
            rdma_feature: 0x14041,
        },
        EltwiseOp::Max => EwConfig {
            ew_cfg: 0x1000_02c0,
            data_format: 0x4800_0002,
            bs_cfg: 0x53,
            reg_4048: 0,
            rdma_feature: 0x14041,
        },
    }
}

/// DPU-only + DPU_RDMA EW task for `C=4, H=pixels, W=1`.
fn encode_ew_body(
    op: EltwiseOp,
    pixels: usize,
    a_dma: u32,
    b_dma: u32,
    out_dma: u32,
) -> Vec<u64> {
    let cfg = config(op);
    let plane_bytes = (pixels * 4 * FP16_BYTES) as u32;
    // Hardware Sub is second - first; swap operands so the op is A - B.
    let (first, second) = if op == EltwiseOp::Sub {
        (b_dma, a_dma)
    } else {
        (a_dma, b_dma)
    };
    let mut b = Vec::with_capacity(69);
    let mut r = |target: u64, addr: u64, val: u32| b.push(e(target, addr, val));
    r(T_DPU, 0x4004, 0x0e);
    r(T_RDMA, 0x5004, 0x0e);
    r(T_DPU, 0x400c, 0x0000_0109);
    r(T_DPU, 0x4010, cfg.data_format);
    r(T_DPU, 0x4014, 0);
    r(T_DPU, 0x4020, out_dma);
    r(T_DPU, 0x4024, plane_bytes);
    r(T_DPU, 0x4030, 0);
    r(T_DPU, 0x4034, (pixels - 1) as u32);
    r(T_DPU, 0x4038, 0);
    r(T_DPU, 0x403c, 3 | (3 << 16));
    r(T_DPU, 0x4040, cfg.bs_cfg);
    r(T_DPU, 0x4044, 0);
    r(T_DPU, 0x4048, cfg.reg_4048);
    r(T_DPU, 0x404c, 0);
    r(T_DPU, 0x4050, 0x0000_0002);
    r(T_DPU, 0x4054, 0);
    r(T_DPU, 0x4060, 0x0000_0053);
    r(T_DPU, 0x4064, 0);
    r(T_DPU, 0x4068, 0);
    r(T_DPU, 0x406c, 0);
    r(T_DPU, 0x4070, cfg.ew_cfg);
    r(T_DPU, 0x4074, 0);
    r(T_DPU, 0x4078, 1);
    r(T_DPU, 0x407c, 0);
    r(T_DPU, 0x4080, 0);
    r(T_DPU, 0x4084, 1);
    r(T_DPU, 0x4088, 0);
    for off in (0x4090..=0x40ac).step_by(4) {
        r(T_DPU, off, 0);
    }
    r(T_DPU, 0x40c0, plane_bytes);
    r(T_DPU, 0x40c4, 0);
    for off in (0x4100..=0x412c).step_by(4) {
        r(T_DPU, off, 0);
    }
    r(T_RDMA, 0x500c, 0);
    r(T_RDMA, 0x5010, (pixels - 1) as u32);
    r(T_RDMA, 0x5014, 3);
    r(T_RDMA, 0x5018, first);
    r(T_RDMA, 0x501c, 1);
    r(T_RDMA, 0x5020, 0);
    r(T_RDMA, 0x5024, 0);
    r(T_RDMA, 0x5028, 1);
    r(T_RDMA, 0x502c, 0);
    r(T_RDMA, 0x5030, 0);
    r(T_RDMA, 0x5034, 0x4000_0004);
    r(T_RDMA, 0x5038, second);
    r(T_RDMA, 0x503c, plane_bytes - 8);
    r(T_RDMA, 0x5040, plane_bytes);
    r(T_RDMA, 0x5044, cfg.rdma_feature);
    r(T_RDMA, 0x5048, 0);
    r(T_RDMA, 0x504c, 0);
    r(T_RDMA, 0x5064, 0);
    r(T_RDMA, 0x5068, 0x0101_0101);
    b
}

pub fn eltwise_f16_rk356x(
    dev: &Device,
    op: EltwiseOp,
    a: &[u16],
    b: &[u16],
) -> io::Result<Vec<u16>> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    assert!(n > 0, "empty eltwise");
    // C=4 plane needs a multiple of 4 pixels; pad to 16 elements so a single
    // compact 4-channel plane stays aligned.
    let padded = align_up(n, 16);
    let mut a_pad = vec![0u16; padded];
    a_pad[..n].copy_from_slice(a);
    let mut b_pad = vec![0u16; padded];
    b_pad[..n].copy_from_slice(b);

    let data_flags = dev.data_alloc_flags();
    let task_flags = dev.task_alloc_flags();
    let total_bytes = padded * FP16_BYTES;
    let mut a_buf = dev.alloc(total_bytes.max(256), data_flags)?;
    let mut b_buf = dev.alloc(total_bytes.max(256), data_flags)?;
    let mut out_buf = dev.alloc(total_bytes.max(256) + 4096, data_flags)?;
    for x in a_buf.as_mut_slice().iter_mut() {
        *x = 0;
    }
    for x in b_buf.as_mut_slice().iter_mut() {
        *x = 0;
    }
    for x in out_buf.as_mut_slice().iter_mut() {
        *x = 0;
    }
    a_buf.as_mut_slice()[..u16_bytes(&a_pad).len()].copy_from_slice(u16_bytes(&a_pad));
    b_buf.as_mut_slice()[..u16_bytes(&b_pad).len()].copy_from_slice(u16_bytes(&b_pad));
    a_buf.sync_to_device()?;
    b_buf.sync_to_device()?;
    out_buf.sync_to_device()?;

    let pixels_total = padded / 4;
    let mut start_pixel = 0usize;
    while start_pixel < pixels_total {
        let pixels = MAX_PIXELS_PER_TASK.min(pixels_total - start_pixel);
        let byte_off = (start_pixel * 4 * FP16_BYTES) as u64;
        let body = encode_ew_body(
            op,
            pixels,
            (a_buf.dma_addr() + byte_off) as u32,
            (b_buf.dma_addr() + byte_off) as u32,
            (out_buf.dma_addr() + byte_off) as u32,
        );
        let total_words = align_up(body.len() + 4, 2);
        let mut regcmd = dev.alloc(total_words * 8, data_flags)?;
        let mut tasks_buf = dev.alloc(64, task_flags)?;
        for x in regcmd.as_mut_slice().iter_mut() {
            *x = 0;
        }
        for x in tasks_buf.as_mut_slice().iter_mut() {
            *x = 0;
        }
        let mut words = vec![0u64; total_words];
        words[..body.len()].copy_from_slice(&body);
        words[body.len()] = e(T_NOP, 0, 0);
        words[body.len() + 1] = e(T_PC_REG, 0x0014, 0);
        words[body.len() + 2] = e(T_VERSION, 0, 0);
        words[body.len() + 3] = e(T_PC, 0x0008, ENABLE_UNITS);
        regcmd.as_mut_slice()[..u64_bytes(&words).len()].copy_from_slice(u64_bytes(&words));
        let task = RknpuTask {
            op_idx: 1,
            enable_mask: ENABLE_UNITS,
            int_mask: (1 << 8) | (1 << 9),
            int_clear: 0x1ffff,
            regcfg_amount: body.len() as u32,
            regcmd_addr: regcmd.dma_addr(),
            ..Default::default()
        };
        let tbytes = unsafe {
            std::slice::from_raw_parts(
                (&task as *const RknpuTask) as *const u8,
                std::mem::size_of::<RknpuTask>(),
            )
        };
        tasks_buf.as_mut_slice()[..tbytes.len()].copy_from_slice(tbytes);
        regcmd.sync_to_device()?;
        tasks_buf.sync_to_device()?;

        crate::ops::ensure_family(dev, crate::ops::FAMILY_EW)?;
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
        start_pixel += pixels;
    }

    out_buf.sync_from_device()?;
    let raw = out_buf.as_slice();
    let words = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, padded) };
    Ok(words[..n].to_vec())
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
    fn ew_body_configs() {
        for (op, ew) in [
            (EltwiseOp::Add, 0x1000_02d0),
            (EltwiseOp::Sub, 0x1000_02d0),
            (EltwiseOp::Mul, 0x1000_02c4),
            (EltwiseOp::Max, 0x1000_02c0),
        ] {
            let body = encode_ew_body(op, 64, 0x1000, 0x2000, 0x3000);
            assert_eq!(body.len(), 69);
            assert_eq!(get(&body, T_DPU, 0x4010), Some(0x4800_0002));
            assert_eq!(get(&body, T_DPU, 0x4070), Some(ew));
            assert_eq!(get(&body, T_DPU, 0x4024), Some(64 * 8));
            assert_eq!(get(&body, T_RDMA, 0x5010), Some(63));
            assert_eq!(get(&body, T_RDMA, 0x503c), Some(64 * 8 - 8));
            if op == EltwiseOp::Sub {
                assert_eq!(get(&body, T_DPU, 0x4040), Some(0x42));
                assert_eq!(get(&body, T_DPU, 0x4048), Some(0xbc00_0000));
                assert_eq!(get(&body, T_RDMA, 0x5018), Some(0x2000));
                assert_eq!(get(&body, T_RDMA, 0x5038), Some(0x1000));
            } else {
                assert_eq!(get(&body, T_RDMA, 0x5018), Some(0x1000));
                assert_eq!(get(&body, T_RDMA, 0x5038), Some(0x2000));
            }
        }
    }
}
