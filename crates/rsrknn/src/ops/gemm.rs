//! FP16 GEMM on the RK3588 NPU (CNA → CORE → DPU) via PC-chained register commands.
//!
//! A (m×k, fp16, row-major) times B (k×n, fp16, row-major) → C (m×n, fp32).
//! Register layout follows the public RK3588 NPU programming references
//! (RK3588 TRM, Mesa Rocket, allbilly/rk3588 notes).

use std::io;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::ioctl::*;

const FP16_BYTES: usize = 2;
const FP32_BYTES: usize = 4;
const CBUF_ENTRY_BYTES: usize = 128;
const CBUF_ENTRIES_PER_BANK: usize = 256;
const RK_CBUF_BANKS: usize = 12;
const MIN_CHANNEL_TILE: usize = 32;
const CBUF_BANK_SIZE: usize = CBUF_ENTRIES_PER_BANK * CBUF_ENTRY_BYTES;
const RK_LINE_STRIDE_GROUP_CAP: usize = 13;
const RK_MIN_WIDE_FEATURE_GRAINS: u32 = 80;
const PC_CHAIN_TAIL_QWORDS: usize = 4;
const GEMM_INPUT_BANKS: usize = RK_CBUF_BANKS - 2;
const GEMM_MAX_ALIGN_IN: usize = RK_CBUF_BANKS * MIN_CHANNEL_TILE;

// Stream/target IDs (bits 48..63 of a register command word).
const T_CNA: u64 = 0x0201;
const T_CORE: u64 = 0x0801;
const T_DPU: u64 = 0x1001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;
const T_NOP: u64 = 0x0001;

// PC registers
const PC_OPERATION_ENABLE: u64 = 0x0008;
const PC_BASE_ADDRESS: u64 = 0x0010;
const PC_REGISTER_AMOUNTS: u64 = 0x0014;

// DPU registers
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
const DPU_BS_OW_CFG: u64 = 0x4050;
const DPU_WDMA_SIZE_0: u64 = 0x4058;
const DPU_WDMA_SIZE_1: u64 = 0x405c;
const DPU_BN_CFG: u64 = 0x4060;
const DPU_EW_CFG: u64 = 0x4070;
const DPU_OUT_CVT_SCALE: u64 = 0x4084;
const DPU_SURFACE_ADD: u64 = 0x40c0;

// CNA registers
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
const CNA_FEATURE_DATA_ADDR: u64 = 0x1070;
const CNA_DMA_CON0: u64 = 0x1078;
const CNA_DMA_CON1: u64 = 0x107c;
const CNA_DMA_CON2: u64 = 0x1080;
const CNA_FC_DATA_SIZE0: u64 = 0x1084;
const CNA_FC_DATA_SIZE1: u64 = 0x1088;
const CNA_DCOMP_ADDR0: u64 = 0x1110;

// CORE registers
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

/// Tiling layout chosen for an m×n×k GEMM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmLayout {
    pub align_in: usize,
    pub align_out: usize,
    pub eff_k: usize,
}

pub fn gemm_layout(_m: usize, n: usize, k: usize) -> GemmLayout {
    let aligned_k = MIN_CHANNEL_TILE.max(align_up(k, MIN_CHANNEL_TILE));
    let align_out = MIN_CHANNEL_TILE.max(align_up(n, MIN_CHANNEL_TILE));
    let align_in = aligned_k.max(align_out);
    let eff_k = if align_in != aligned_k { align_in } else { k };
    GemmLayout {
        align_in,
        align_out,
        eff_k,
    }
}

/// Register program for one tile (one task): CNA reads A rows and B weights,
/// CORE multiplies, DPU writes the fp32 (or fp16) output surface.
pub fn make_gemm_regs(
    m: usize,
    n: usize,
    k: usize,
    in_dma: u64,
    wt_dma: u64,
    out_dma: u64,
    out_fp16: bool,
) -> Vec<u64> {
    let GemmLayout {
        align_in,
        align_out,
        eff_k,
    } = gemm_layout(m, n, k);
    let input_row_bytes = align_in * FP16_BYTES;
    let out_precision: u32 = if out_fp16 { 2 } else { 5 };
    let size_e: u32 = if out_fp16 { 1 } else { 3 };

    let even_rows_per_two_banks =
        ((div_ceil(2 * CBUF_BANK_SIZE, input_row_bytes) + 1) & !1) as u32;
    let feature_grains = RK_MIN_WIDE_FEATURE_GRAINS.max(even_rows_per_two_banks);

    let data_banks = div_ceil(m * input_row_bytes, CBUF_BANK_SIZE).clamp(1, RK_CBUF_BANKS - 1) as u32;
    let line_stride = 4 * div_ceil(eff_k, MIN_CHANNEL_TILE).min(RK_LINE_STRIDE_GROUP_CAP) as u32;
    let notch_val = (8 * (align_out / MIN_CHANNEL_TILE).min(RK_LINE_STRIDE_GROUP_CAP) - 1) as u32;
    let align_out_u32 = align_out as u32;
    let m_u32 = m as u32;

    vec![
        e(T_DPU, DPU_S_POINTER, (1 << 3) | (1 << 2) | (1 << 1)),
        e(T_CNA, CNA_CONV_CON1, (2 << 4) | (2 << 7) | (1 << 29)),
        e(T_CNA, CNA_CONV_CON2, feature_grains << 4),
        e(T_CNA, CNA_CONV_CON3, (1 << 3) | 1),
        e(T_CNA, CNA_DATA_SIZE0, (1 << 16) | m_u32),
        e(
            T_CNA,
            CNA_DATA_SIZE1,
            (((align_in - 1) as u32) << 16) | align_in as u32,
        ),
        e(T_CNA, CNA_DATA_SIZE2, 1),
        e(T_CNA, CNA_DATA_SIZE3, m_u32),
        e(
            T_CNA,
            CNA_WEIGHT_SIZE0,
            (input_row_bytes * align_out) as u32,
        ),
        e(T_CNA, CNA_WEIGHT_SIZE1, input_row_bytes as u32),
        e(
            T_CNA,
            CNA_WEIGHT_SIZE2,
            (1 << 24) | (1 << 16) | align_out_u32,
        ),
        e(
            T_CNA,
            CNA_CBUF_CON0,
            ((RK_CBUF_BANKS as u32 - data_banks) << 4) | data_banks,
        ),
        e(
            T_CNA,
            CNA_CBUF_CON1,
            div_ceil(align_in, MIN_CHANNEL_TILE) as u32,
        ),
        e(T_CNA, CNA_CVT_CON0, (1 << 3) | (1 << 1) | 1),
        e(T_CNA, CNA_CVT_CON1, 1 << 16),
        e(T_CNA, CNA_CVT_CON2, 1 << 16),
        e(T_CNA, CNA_CVT_CON3, 1 << 16),
        e(T_CNA, CNA_CVT_CON4, 1 << 16),
        e(T_CNA, CNA_FEATURE_DATA_ADDR, in_dma as u32),
        e(T_CNA, CNA_DMA_CON0, (15 << 16) | 15),
        e(T_CNA, CNA_DMA_CON1, line_stride),
        e(T_CNA, CNA_DMA_CON2, 0),
        e(T_CNA, CNA_FC_DATA_SIZE0, (1 << 16) | m_u32),
        e(T_CNA, CNA_FC_DATA_SIZE1, align_in as u32),
        e(T_CNA, CNA_DCOMP_ADDR0, wt_dma as u32),
        e(T_CORE, CORE_MISC_CFG, (2 << 8) | 1),
        e(T_CORE, CORE_DATAOUT_SIZE_0, ((m - 1) as u32) << 16),
        e(T_CORE, CORE_DATAOUT_SIZE_1, align_out_u32 - 1),
        e(T_CORE, CORE_RESERVED_3030, 0),
        e(T_DPU, DPU_FEATURE_MODE_CFG, (15 << 5) | (2 << 1)),
        e(
            T_DPU,
            DPU_DATA_FORMAT,
            (out_precision << 29) | (2 << 26) | 2,
        ),
        e(T_DPU, DPU_DST_BASE_ADDR, out_dma as u32),
        e(T_DPU, DPU_DST_SURF_STRIDE, 1 << 4),
        e(T_DPU, DPU_DATA_CUBE_WIDTH, 0),
        e(T_DPU, DPU_DATA_CUBE_HEIGHT, (m - 1) as u32),
        e(
            T_DPU,
            DPU_DATA_CUBE_NOTCH,
            (notch_val << 16) | notch_val,
        ),
        e(
            T_DPU,
            DPU_DATA_CUBE_CHANNEL,
            ((align_out_u32 - 1) << 16) | (align_out_u32 - 1),
        ),
        e(T_DPU, DPU_BS_CFG, (1 << 6) | (1 << 4) | (1 << 1) | 1),
        e(
            T_DPU,
            DPU_BS_OW_CFG,
            (size_e << 8) | (size_e << 5) | (size_e << 2) | (1 << 1),
        ),
        e(T_DPU, DPU_WDMA_SIZE_0, align_out_u32 - 1),
        e(T_DPU, DPU_WDMA_SIZE_1, ((m - 1) as u32) << 16),
        e(T_DPU, DPU_BN_CFG, (1 << 6) | (1 << 4) | (1 << 1) | 1),
        e(
            T_DPU,
            DPU_EW_CFG,
            (1 << 9) | (1 << 8) | (1 << 7) | (1 << 1) | 1,
        ),
        e(
            T_DPU,
            DPU_OUT_CVT_SCALE,
            if out_fp16 { (1 << 16) | 1 } else { 0 },
        ),
        e(T_DPU, DPU_SURFACE_ADD, (1 * 4) << 4),
    ]
}

/// Write the register programs for all tasks plus the PC-chain tails into a
/// flat command buffer and fill the corresponding task descriptors.
///
/// `regcmd_dma` is the NPU address of the command buffer; `out_tasks` must have
/// one entry per task program.
pub fn build_chain(
    task_regs: &[Vec<u64>],
    regcmd_dma: u64,
    out_tasks: &mut [RknpuTask],
) -> Vec<u64> {
    assert_eq!(task_regs.len(), out_tasks.len());
    let mut offsets = Vec::with_capacity(task_regs.len());
    let mut offset = 0usize;
    for regs in task_regs {
        offsets.push(offset);
        offset += align_up(regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
    }
    let mut words = vec![0u64; offset];

    let enable_units = e(T_PC, PC_OPERATION_ENABLE, (6 << 1) | 1);

    for (idx, regs) in task_regs.iter().enumerate() {
        let base = offsets[idx];
        words[base..base + regs.len()].copy_from_slice(regs);
        let next_len = if idx + 1 < task_regs.len() {
            task_regs[idx + 1].len()
        } else {
            0
        };
        let tail: [u64; 4] = if idx + 1 < task_regs.len() {
            let next_offset = offsets[idx + 1];
            let next_addr = regcmd_dma + (next_offset * 8) as u64;
            [
                e(T_PC_REG, PC_BASE_ADDRESS, (next_addr & 0xffff_fff0) as u32),
                e(
                    T_PC_REG,
                    PC_REGISTER_AMOUNTS,
                    (div_ceil(next_len, 2) + 1) as u32,
                ),
                e(T_VERSION, 0, 0),
                enable_units,
            ]
        } else {
            [
                e(T_NOP, 0, 0),
                e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
                e(T_VERSION, 0, 0),
                enable_units,
            ]
        };
        words[base + regs.len()..base + regs.len() + 4].copy_from_slice(&tail);

        let task = &mut out_tasks[idx];
        task.regcmd_addr = regcmd_dma + (base * 8) as u64;
        task.regcfg_amount = regs.len() as u32;
        task.op_idx = 0;
        task.enable_mask = 0xd;
        task.int_mask = (1 << 8) | (1 << 9);
        task.int_clear = 0x1ffff;
    }
    words
}

/// Minimum size in bytes of the regcmd buffer for `n_tasks` tasks.
pub fn regcmd_bytes(regs_len: usize, n_tasks: usize) -> usize {
    n_tasks * align_up(regs_len + PC_CHAIN_TAIL_QWORDS, 2) * 8
}

fn write_u16_slice(buf: &mut crate::buffer::Buffer, data: &[u16]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn write_u64_slice(buf: &mut crate::buffer::Buffer, data: &[u64]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn write_tasks(buf: &mut crate::buffer::Buffer, tasks: &[RknpuTask]) {
    let bytes = unsafe {
        std::slice::from_raw_parts(tasks.as_ptr() as *const u8, std::mem::size_of_val(tasks))
    };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

/// FP16 A (m×k) × FP16 B (k×n) → FP32 C (m×n), computed on the NPU.
///
/// `a` and `b` are row-major binary16 bit patterns (`crate::half::from_f32`).
pub fn gemm_f16(
    dev: &Device,
    m: usize,
    n: usize,
    k: usize,
    a: &[u16],
    b: &[u16],
) -> io::Result<Vec<f32>> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    if dev.is_rk356x() {
        return super::rk356x_gemm::gemm_f16_rk356x(dev, m, n, k, a, b);
    }
    let GemmLayout {
        align_in,
        align_out,
        ..
    } = gemm_layout(m, n, k);
    let input_row_bytes = align_in * FP16_BYTES;
    let row_stride_bytes = align_out * FP32_BYTES;

    let m_tile = if align_in <= GEMM_MAX_ALIGN_IN {
        (GEMM_INPUT_BANKS * CBUF_BANK_SIZE / input_row_bytes).max(1)
    } else {
        1
    };
    let n_tasks = div_ceil(m, m_tile);

    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;

    let regs_len = make_gemm_regs(m.min(m_tile), n, k, 0, 0, 0, false).len();
    let regcmd_size = regcmd_bytes(regs_len, n_tasks);

    let mut input = dev.alloc(m * input_row_bytes, data_flags)?;
    let mut weight = dev.alloc(align_out * align_in * FP16_BYTES, data_flags)?;
    let output = dev.alloc((m * row_stride_bytes).max(256), data_flags)?;
    let mut regcmd = dev.alloc(regcmd_size, data_flags)?;
    let mut tasks_buf = dev.alloc(n_tasks * std::mem::size_of::<RknpuTask>(), task_flags)?;

    // Pack A: m rows of align_in fp16, zero padded after k.
    let mut packed_a = vec![0u16; m * align_in];
    for r in 0..m {
        packed_a[r * align_in..r * align_in + k].copy_from_slice(&a[r * k..r * k + k]);
    }
    // Pack B as W[align_out][align_in] = B^T padded, then reorder into
    // (align_out/16, align_in/32, 16, 32) tiles.
    let mut w = vec![0u16; align_out * align_in];
    for i in 0..k {
        for o in 0..n {
            w[o * align_in + i] = b[i * n + o];
        }
    }
    let mut packed_w = vec![0u16; align_out * align_in];
    let mut idx = 0usize;
    for to in 0..align_out / 16 {
        for ti in 0..align_in / 32 {
            for oo in 0..16 {
                for ii in 0..32 {
                    packed_w[idx] = w[(to * 16 + oo) * align_in + ti * 32 + ii];
                    idx += 1;
                }
            }
        }
    }

    write_u16_slice(&mut input, &packed_a);
    write_u16_slice(&mut weight, &packed_w);
    input.sync_to_device()?;
    weight.sync_to_device()?;

    let mut task_regs = Vec::with_capacity(n_tasks);
    let mut start = 0usize;
    while start < m {
        let tile_m = m_tile.min(m - start);
        let in_dma = input.dma_addr() + (start * input_row_bytes) as u64;
        let out_dma = output.dma_addr() + (start * row_stride_bytes) as u64;
        task_regs.push(make_gemm_regs(
            tile_m,
            n,
            k,
            in_dma,
            weight.dma_addr(),
            out_dma,
            false,
        ));
        start += tile_m;
    }

    let mut tasks = vec![RknpuTask::default(); n_tasks];
    let words = build_chain(&task_regs, regcmd.dma_addr(), &mut tasks);
    write_u64_slice(&mut regcmd, &words);
    write_tasks(&mut tasks_buf, &tasks);
    regcmd.sync_to_device()?;
    tasks_buf.sync_to_device()?;

    super::ensure_family(dev, super::FAMILY_CNA)?;
    let n_tasks_u32 = n_tasks as u32;
    let mut submit = RknpuSubmit {
        flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK | RKNPU_JOB_PINGPONG,
        timeout: 6000,
        task_start: 0,
        task_number: n_tasks_u32,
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
                task_number: n_tasks_u32,
            },
            RknpuSubcoreTask {
                task_start: n_tasks_u32,
                task_number: 0,
            },
            RknpuSubcoreTask {
                task_start: n_tasks_u32,
                task_number: 0,
            },
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
        ],
    };
    dev.submit(&mut submit)?;

    output.sync_from_device()?;
    let raw = output.as_slice();
    let words_out = unsafe {
        std::slice::from_raw_parts(raw.as_ptr() as *const u32, m * align_out)
    };
    let mut result = vec![0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            result[r * n + c] = f32::from_bits(words_out[r * align_out + c]);
        }
    }
    Ok(result)
}

/// A GEMM (m = 1, fp16 inputs, fp32 output) prepared for repeated execution
/// with persistent buffers and a prebuilt register program.
pub struct GemmModel {
    pub n: usize,
    pub k: usize,
    backend: GemmBackend,
}

enum GemmBackend {
    Rk3588 {
        align_in: usize,
        align_out: usize,
        input: Buffer,
        weight: Buffer,
        output: Buffer,
        regcmd: Buffer,
        tasks: Buffer,
        n_tasks: usize,
    },
    Rk356x {
        b: Vec<u16>,
    },
}

impl GemmModel {
    /// Build from B in row-major `[k][n]` fp16 (already transposed if needed).
    pub fn new(dev: &Device, n: usize, k: usize, b: &[u16]) -> io::Result<GemmModel> {
        assert_eq!(b.len(), k * n);
        if dev.is_rk356x() {
            return Ok(GemmModel {
                n,
                k,
                backend: GemmBackend::Rk356x { b: b.to_vec() },
            });
        }
        let GemmLayout {
            align_in,
            align_out,
            ..
        } = gemm_layout(1, n, k);
        let input_row_bytes = align_in * FP16_BYTES;
        let row_stride_bytes = align_out * FP32_BYTES;
        let _m_tile = if align_in <= GEMM_MAX_ALIGN_IN {
            (GEMM_INPUT_BANKS * CBUF_BANK_SIZE / input_row_bytes).max(1)
        } else {
            1
        };
        let _n_tasks = 1usize;

        let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
        let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;

        let mut input = dev.alloc(align_in * FP16_BYTES, data_flags)?;
        for x in input.as_mut_slice().iter_mut() {
            *x = 0;
        }
        // Pack B^T into the 16x32 output-tile layout.
        let mut packed_w = vec![0u16; align_out * align_in];
        let mut idx = 0usize;
        for to in 0..align_out / 16 {
            for ti in 0..align_in / 32 {
                for oo in 0..16 {
                    let o = to * 16 + oo;
                    for ii in 0..32 {
                        let i = ti * 32 + ii;
                        packed_w[idx] = if o < n && i < k { b[i * n + o] } else { 0 };
                        idx += 1;
                    }
                }
            }
        }
        // CNA weight DMA can over-read past the requested weight span; keep a
        // guard tail (and below for the output surface) so a task whose slice
        // ends exactly at the logical end never faults/hangs.
        let mut weight = dev.alloc(align_out * align_in * FP16_BYTES + 65536, data_flags)?;
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(packed_w.as_ptr() as *const u8, packed_w.len() * 2)
            };
            weight.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        }
        let mut output = dev.alloc(row_stride_bytes.max(256) + 4096, data_flags)?;
        for x in output.as_mut_slice().iter_mut() {
            *x = 0;
        }
        // Split the output tiles across the 3 NPU cores (m=1 GEMM is memory
        // bound on the weight stream; 3 cores read weight memory in parallel).
        let total_tiles = align_out / 16;
        let num_tasks = if total_tiles >= 3 && n >= 48 { 3 } else { 1 };
        let mut tile_ranges: Vec<(usize, usize)> = Vec::new();
        if num_tasks == 3 {
            let base = total_tiles / 3;
            let rem = total_tiles % 3;
            let mut t0 = 0usize;
            for ci in 0..3 {
                let cnt = base + if ci < rem { 1 } else { 0 };
                tile_ranges.push((t0, cnt));
                t0 += cnt;
            }
        } else {
            tile_ranges.push((0, total_tiles));
        }
        let mut task_regs: Vec<Vec<u64>> = Vec::new();
        for &(t0, cnt) in &tile_ranges {
            let n_sub = cnt * 16;
            let w_off = (t0 * 16 * align_in * FP16_BYTES) as u64;
            let o_off = (t0 * 16 * FP32_BYTES) as u64;
            task_regs.push(make_gemm_regs(
                1,
                n_sub,
                k,
                input.dma_addr(),
                weight.dma_addr() + w_off,
                output.dma_addr() + o_off,
                false,
            ));
        }
        let enable = e(T_PC, PC_OPERATION_ENABLE, (6 << 1) | 1);
        let mut starts = Vec::with_capacity(num_tasks);
        let mut total_words = 0usize;
        for regs in &task_regs {
            starts.push(total_words);
            total_words += align_up(regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
        }
        let mut regcmd = dev.alloc(total_words * 8, data_flags)?;
        let mut tasks = dev.alloc(num_tasks * std::mem::size_of::<RknpuTask>(), task_flags)?;
        let mut words = vec![0u64; total_words];
        let tsize = std::mem::size_of::<RknpuTask>();
        for (ti, regs) in task_regs.iter().enumerate() {
            let base = starts[ti];
            words[base..base + regs.len()].copy_from_slice(regs);
            let tail: [u64; 4] = [
                e(T_PC_REG, PC_BASE_ADDRESS, 0),
                e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
                e(T_VERSION, 0, 0),
                enable,
            ];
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
            tasks.as_mut_slice()[ti * tsize..ti * tsize + bytes.len()].copy_from_slice(bytes);
        }
        {
            let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 8) };
            regcmd.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        }
        input.sync_to_device()?;
        weight.sync_to_device()?;
        output.sync_to_device()?;
        regcmd.sync_to_device()?;
        tasks.sync_to_device()?;
        Ok(GemmModel {
            n,
            k,
            backend: GemmBackend::Rk3588 {
                align_in,
                align_out,
                input,
                weight,
                output,
                regcmd,
                tasks,
                n_tasks: num_tasks,
            },
        })
    }

    /// Run m=1 GEMM: `a` has `k` fp16 words; returns `n` f32 outputs.
    pub fn run(&self, dev: &Device, a: &[u16]) -> io::Result<Vec<f32>> {
        assert_eq!(a.len(), self.k);
        let (align_in, align_out, input, tasks, n_tasks) = match &self.backend {
            GemmBackend::Rk356x { b } => {
                return super::rk356x_gemm::gemm_f16_rk356x(dev, 1, self.n, self.k, a, b);
            }
            GemmBackend::Rk3588 {
                align_in,
                align_out,
                input,
                output: _,
                regcmd: _,
                weight: _,
                tasks,
                n_tasks,
            } => (*align_in, *align_out, input, tasks, *n_tasks),
        };
        // The buffer is not &mut through &self; use a raw write.
        let ptr = input.as_slice().as_ptr() as *mut u8;
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, align_in * FP16_BYTES) };
        let bytes = unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, self.k * 2) };
        dst[..bytes.len()].copy_from_slice(bytes);
        for v in dst[self.k * 2..].iter_mut() {
            *v = 0;
        }
        input.sync_to_device()?;
        super::ensure_family(dev, super::FAMILY_CNA)?;
        let n_tasks_u32 = n_tasks as u32;
        let multi = n_tasks > 1;
        let mut subcore = [
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
        ];
        let core_mask = if multi {
            for ci in 0..n_tasks {
                subcore[2 + ci] = RknpuSubcoreTask {
                    task_start: ci as u32,
                    task_number: 1,
                };
            }
            0x7u32
        } else {
            subcore[0] = RknpuSubcoreTask {
                task_start: 0,
                task_number: n_tasks_u32,
            };
            1u32
        };
        let mut submit = RknpuSubmit {
            flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK | RKNPU_JOB_PINGPONG,
            timeout: 6000,
            task_start: 0,
            task_number: n_tasks_u32,
            task_counter: 0,
            priority: 0,
            task_obj_addr: tasks.obj_addr(),
            iommu_domain_id: 0,
            reserved: 0,
            task_base_addr: 0,
            hw_elapse_time: 0,
            core_mask,
            fence_fd: -1,
            subcore_task: subcore,
        };
        dev.submit(&mut submit)?;
        let output = match &self.backend {
            GemmBackend::Rk3588 { output, .. } => output,
            GemmBackend::Rk356x { .. } => unreachable!(),
        };
        output.sync_from_device()?;
        let raw = output.as_slice();
        let words32 = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u32, raw.len() / 4) };
        let _ = align_out;
        Ok(words32[..self.n].iter().map(|&w| f32::from_bits(w)).collect())
    }
}
