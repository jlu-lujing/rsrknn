//! Elementwise fp16 ops on the RK3588 NPU (DPU + DPU-RDMA).

use std::io;

use crate::device::Device;
use crate::ioctl::*;

const FP16_BYTES: usize = 2;
const PC_CHAIN_TAIL_QWORDS: usize = 4;
/// Elements per task (channel-is-8 atoms: 8000 * 8).
const MAX_TILE_ELEMS: usize = 8000 * 8;

const T_RDMA: u64 = 0x2001;
const T_DPU: u64 = 0x1001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;

const PC_OPERATION_ENABLE: u64 = 0x0008;
const PC_BASE_ADDRESS: u64 = 0x0010;
const PC_REGISTER_AMOUNTS: u64 = 0x0014;

const DPU_S_POINTER: u64 = 0x4004;
const DPU_FEATURE_MODE_CFG: u64 = 0x400c;
const DPU_DATA_FORMAT: u64 = 0x4010;
const DPU_DST_BASE_ADDR: u64 = 0x4020;
const DPU_DATA_CUBE_WIDTH: u64 = 0x4030;
const DPU_DATA_CUBE_HEIGHT: u64 = 0x4034;
const DPU_DATA_CUBE_NOTCH: u64 = 0x4038;
const DPU_DATA_CUBE_CHANNEL: u64 = 0x403c;
const DPU_EW_CFG: u64 = 0x4070;
const DPU_OUT_CVT_SCALE: u64 = 0x4084;

const RDMA_S_POINTER: u64 = 0x5004;
const RDMA_DATA_CUBE_WIDTH: u64 = 0x500c;
const RDMA_DATA_CUBE_HEIGHT: u64 = 0x5010;
const RDMA_DATA_CUBE_CHANNEL: u64 = 0x5014;
const RDMA_SRC_BASE_ADDR: u64 = 0x5018;
const RDMA_ERDMA_CFG: u64 = 0x5034;
const RDMA_EW_BASE_ADDR: u64 = 0x5038;
const RDMA_FEATURE_MODE_CFG: u64 = 0x5044;

/// DPU EW_CFG base: data_mode=1, data_size=2 (fp16), bypasses, op_src=1.
const EW_BASE: u32 = 0x1080_02c0;

#[inline]
fn e(target: u64, addr: u64, value: u32) -> u64 {
    (target << 48) | (((value as u64) & 0xffff_ffff) << 16) | (addr & 0xffff)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EltwiseOp {
    Add,
    Sub,
    Mul,
    Max,
}

impl EltwiseOp {
    fn ew_cfg(self) -> u32 {
        match self {
            EltwiseOp::Add => EW_BASE | (2 << 16),
            EltwiseOp::Sub => EW_BASE | (4 << 16),
            EltwiseOp::Mul => EW_BASE | (1 << 2) | (1 << 8),
            EltwiseOp::Max => EW_BASE,
        }
    }
}

fn make_eltwise_regs(op: EltwiseOp, dataout_width: u32, a_dma: u64, b_dma: u64, out_dma: u64) -> Vec<u64> {
    vec![
        e(T_DPU, DPU_S_POINTER, 0xe),
        e(T_DPU, DPU_FEATURE_MODE_CFG, (15 << 5) | (2 << 1) | 1),
        e(T_DPU, DPU_DATA_FORMAT, (2 << 29) | (2 << 26) | 2),
        e(T_DPU, DPU_DATA_CUBE_WIDTH, dataout_width),
        e(T_DPU, DPU_DATA_CUBE_HEIGHT, 0),
        e(T_DPU, DPU_DATA_CUBE_NOTCH, 0),
        e(T_DPU, DPU_DATA_CUBE_CHANNEL, (7 << 16) | 7),
        e(T_DPU, DPU_EW_CFG, op.ew_cfg()),
        e(T_DPU, DPU_OUT_CVT_SCALE, (1 << 16) | 1),
        e(T_RDMA, RDMA_S_POINTER, 0xe),
        e(T_RDMA, RDMA_DATA_CUBE_WIDTH, dataout_width),
        e(T_RDMA, RDMA_DATA_CUBE_HEIGHT, 0),
        e(T_RDMA, RDMA_DATA_CUBE_CHANNEL, 7),
        e(T_RDMA, RDMA_ERDMA_CFG, (1 << 30) | (2 << 2)),
        e(T_DPU, DPU_DST_BASE_ADDR, out_dma as u32),
        e(T_RDMA, RDMA_SRC_BASE_ADDR, a_dma as u32),
        e(T_RDMA, RDMA_EW_BASE_ADDR, b_dma as u32),
        e(
            T_RDMA,
            RDMA_FEATURE_MODE_CFG,
            (2 << 15) | (15 << 11) | (2 << 5) | (1 << 3) | 1,
        ),
    ]
}

fn write_u16_slice(buf: &mut crate::buffer::Buffer, data: &[u16]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

/// Elementwise binary fp16 op over flat arrays (`a` and `b` same length).
///
/// The result is fp16-rounded by the NPU.
pub fn eltwise_f16(
    dev: &Device,
    op: EltwiseOp,
    a: &[u16],
    b: &[u16],
) -> io::Result<Vec<u16>> {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    assert!(n > 0, "empty eltwise");
    if dev.is_rk356x() {
        return super::rk356x_eltwise::eltwise_f16_rk356x(dev, op, a, b);
    }
    let padded = (n + 7) & !7;

    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;

    let mut a_buf = dev.alloc(padded * FP16_BYTES, data_flags)?;
    let mut b_buf = dev.alloc(padded * FP16_BYTES, data_flags)?;
    let mut out_buf = dev.alloc(padded * FP16_BYTES, data_flags)?;

    let mut a_pad = vec![0u16; padded];
    a_pad[..n].copy_from_slice(a);
    let mut b_pad = vec![0u16; padded];
    b_pad[..n].copy_from_slice(b);
    write_u16_slice(&mut a_buf, &a_pad);
    write_u16_slice(&mut b_buf, &b_pad);
    a_buf.sync_to_device()?;
    b_buf.sync_to_device()?;
    for x in out_buf.as_mut_slice().iter_mut() {
        *x = 0;
    }
    out_buf.sync_to_device()?;

    let mut start = 0usize;
    while start < padded {
        let tile_n = MAX_TILE_ELEMS.min(padded - start);
        let dataout_width = (tile_n / 8 - 1) as u32;
        let byte_offset = (start * FP16_BYTES) as u64;
        let regs = make_eltwise_regs(
            op,
            dataout_width,
            a_buf.dma_addr() + byte_offset,
            b_buf.dma_addr() + byte_offset,
            out_buf.dma_addr() + byte_offset,
        );
        let regcmd_words = (regs.len() + PC_CHAIN_TAIL_QWORDS).div_ceil(2) * 2;
        let mut regcmd_buf = dev.alloc(regcmd_words * 8, data_flags)?;
        let mut tasks_buf = dev.alloc(std::mem::size_of::<RknpuTask>(), task_flags)?;

        let enable = e(T_PC, PC_OPERATION_ENABLE, 0x18);
        let mut words = vec![0u64; regcmd_words];
        words[..regs.len()].copy_from_slice(&regs);
        words[regs.len()] = e(T_PC_REG, PC_BASE_ADDRESS, 0);
        words[regs.len() + 1] = e(T_PC_REG, PC_REGISTER_AMOUNTS, 0);
        words[regs.len() + 2] = e(T_VERSION, 0, 0);
        words[regs.len() + 3] = enable;
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8)
            };
            regcmd_buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        }
        let task = RknpuTask {
            op_idx: 4,
            enable_mask: 0x18,
            int_mask: (1 << 8) | (1 << 9),
            int_clear: 0x1ffff,
            regcfg_amount: (regs.len() + 4) as u32,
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

        super::ensure_family(dev, super::FAMILY_EW)?;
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
        start += tile_n;
    }

    out_buf.sync_from_device()?;
    let raw = out_buf.as_slice();
    let words = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, padded) };
    Ok(words[..n].to_vec())
}

/// fp16 add.
pub fn add_f16(dev: &Device, a: &[u16], b: &[u16]) -> io::Result<Vec<u16>> {
    eltwise_f16(dev, EltwiseOp::Add, a, b)
}
