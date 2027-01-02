//! FP16 Conv2D on the RK3588 NPU (CNA → CORE → DPU), batch 1, groups 1,
//! stride 1, no padding (valid).
//!
//! Register layout follows the publicly documented RK3588 NPU programming
//! references (RK3588 TRM, Mesa Rocket, allbilly/rk3588 notes).

use std::io;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::half;
use crate::ioctl::*;

const FP16_BYTES: usize = 2;
const FP32_BYTES: usize = 4;
const FP16_ATOM_ELEMENTS: usize = 16;
const CBUF_ENTRY_BYTES: usize = 128;
const CBUF_ENTRIES_PER_BANK: usize = 256;
const RK_CBUF_BANKS: usize = 12;
/// Spare zeroed C1 planes allocated after the native output.
const OUT_EXTRA_PLANES: usize = 2;
const CBUF_BANK_SIZE: usize = CBUF_ENTRIES_PER_BANK * CBUF_ENTRY_BYTES;
const RK_MAX_CONV_FLAT_STRIDE: usize = 992;
const PC_CHAIN_TAIL_QWORDS: usize = 4;

const T_CNA: u64 = 0x0201;
const T_CORE: u64 = 0x0801;
const T_DPU: u64 = 0x1001;
const T_RDMA: u64 = 0x2001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;

// PC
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
const DPU_BS_OW_CFG: u64 = 0x4050;
const DPU_WDMA_SIZE_0: u64 = 0x4058;
const DPU_WDMA_SIZE_1: u64 = 0x405c;
const DPU_BN_CFG: u64 = 0x4060;
const DPU_EW_CFG: u64 = 0x4070;
const DPU_EW_CVT_SCALE_VALUE: u64 = 0x4078;
const DPU_OUT_CVT_SCALE: u64 = 0x4084;
const DPU_SURFACE_ADD: u64 = 0x40c0;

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
const RDMA_EW_BASE_ADDR: u64 = 0x5038;
const RDMA_EW_SURF_STRIDE: u64 = 0x5040;
const RDMA_SRC_DMA_CFG: u64 = 0x5048;
const RDMA_WEIGHT: u64 = 0x5068;
const RDMA_EW_SURF_NOTCH: u64 = 0x506c;
const DPU_BS_ALU_CFG: u64 = 0x4044;
const DPU_BS_MUL_CFG: u64 = 0x4048;
const DPU_BN_ALU_CFG: u64 = 0x4064;
const DPU_BN_MUL_CFG: u64 = 0x4068;
const DPU_BN_RELUX_CMP: u64 = 0x406c;
const RDMA_ERDMA_CFG: u64 = 0x5034;
const RDMA_FEATURE_MODE_CFG: u64 = 0x5044;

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
const CNA_PAD_CON0: u64 = 0x1068;
const CNA_PAD_CON1: u64 = 0x1184;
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

/// Shape of a 2D convolution (batch 1). Supports groups = 1 and depthwise
/// (groups == in_c == out_c).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dShape {
    pub in_c: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub out_c: usize,
    pub kh: usize,
    pub kw: usize,
    pub groups: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_top: usize,
    pub pad_right: usize,
    pub pad_bottom: usize,
    pub pad_left: usize,
}

impl Conv2dShape {
    /// Valid (unpadded, stride 1, groups 1) convolution.
    pub fn valid(in_c: usize, in_h: usize, in_w: usize, out_c: usize, kh: usize, kw: usize) -> Self {
        Self {
            in_c,
            in_h,
            in_w,
            out_c,
            kh,
            kw,
            groups: 1,
            stride_h: 1,
            stride_w: 1,
            pad_top: 0,
            pad_right: 0,
            pad_bottom: 0,
            pad_left: 0,
        }
    }

    pub fn padded_in_h(&self) -> usize {
        self.in_h + self.pad_top + self.pad_bottom
    }

    pub fn padded_in_w(&self) -> usize {
        self.in_w + self.pad_left + self.pad_right
    }

    pub fn is_depthwise(&self) -> bool {
        self.groups > 1 && self.groups == self.in_c && self.out_c == self.in_c
    }

    pub fn out_h(&self) -> usize {
        (self.padded_in_h() - self.kh) / self.stride_h + 1
    }

    pub fn out_w(&self) -> usize {
        (self.padded_in_w() - self.kw) / self.stride_w + 1
    }

    pub fn weight_len(&self) -> usize {
        self.out_c * (self.in_c / self.groups) * self.kh * self.kw
    }
}

#[derive(Debug, Clone, Copy)]
struct ConvParams {
    is_spatial: bool,
    is_depthwise: bool,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    align_c: usize,
    out_channel_field: usize,
    width_stride: usize,
    out_width_stride: usize,
    input_pack_c2: usize,
    use_nhwc: bool,
}

fn conv_align_c(in_c: usize) -> usize {
    // groups == 1, not depthwise
    if in_c > 4 {
        16
    } else {
        8
    }
}


fn conv_params(s: &Conv2dShape) -> ConvParams {
    conv_params_hw(s, false)
}

/// When `hw_pad` is set the input layout uses the *real* (unpadded) input
/// dimensions; padding is applied by the CNA unit via CNA_PAD_CON0/PAD_CON1.
fn conv_params_hw(s: &Conv2dShape, hw_pad: bool) -> ConvParams {
    let is_depthwise = s.is_depthwise();
    let is_spatial = s.kh != 1 || s.kw != 1;
    let in_h_p = s.padded_in_h();
    let in_w_p = s.padded_in_w();
    let out_h = (in_h_p - s.kh) / s.stride_h + 1;
    let out_w = (in_w_p - s.kw) / s.stride_w + 1;
    let (in_h, in_w) = if hw_pad {
        (s.in_h, s.in_w)
    } else {
        (in_h_p, in_w_p)
    };
    let align_c = if is_depthwise {
        let bl = if s.in_c <= 1 {
            0
        } else {
            usize::BITS - (s.in_c - 1).leading_zeros()
        };
        8.max((1usize << bl).min(32))
    } else if s.groups == 1 && s.in_c > 16 {
        32
    } else {
        conv_align_c(s.in_c)
    };
    let align_out_c = 16.max(align_up(s.out_c, 16));
    let out_channel_field = if is_depthwise {
        align_up(align_out_c, 32) - 1
    } else {
        align_out_c - 1
    };
    let width_stride = align_up(in_w, 1.max(div_ceil(16, align_c)));
    let out_atoms = (out_h * out_w).max(1);
    let out_width_stride = if !is_spatial && out_atoms < 4 {
        out_atoms
    } else {
        align_up(out_atoms, 4)
    };
    let input_pack_c2 = if s.in_c == 1 { 2 } else { 8 };
    // NHWC (pixel-interleaved) input path only when the channel count divides
    // the atom lane count (1, 2, 4); other small channel counts such as 3 use
    // the NC1HWC2 feature path (the NHWC RGB path misbehaves for 3 channels).
    let use_nhwc = !is_depthwise && !(s.groups > 1 && is_spatial) && s.in_c < input_pack_c2;
    ConvParams {
        is_spatial,
        is_depthwise,
        in_h,
        in_w,
        out_h,
        out_w,
        align_c,
        out_channel_field,
        width_stride,
        out_width_stride,
        input_pack_c2,
        use_nhwc,
    }
}

/// Output geometry of a conv in the native fp16 layout: (out_h, out_w, out_c1,
/// out_ws) where out_ws is the C1-plane stride in 8-channel atoms.
pub fn conv_output_layout(s: &Conv2dShape) -> (usize, usize, usize, usize) {
    let p = conv_params(s);
    let out_c1 = div_ceil(p.out_channel_field + 1, 8);
    (p.out_h, p.out_w, out_c1, p.out_width_stride)
}

/// Estimated CBUF data-bank count for a conv shape (mirrors make_conv2d_regs_fused).
fn est_data_bank(s: &Conv2dShape) -> u32 {
    let p = conv_params_hw(s, false);
    let aligned = align_up(s.in_c, p.align_c);
    data_bank(
        p.width_stride,
        p.in_h as u32,
        aligned,
        p.use_nhwc,
        p.is_spatial,
        p.is_depthwise,
    )
}

/// Two adjacent convs (1x1 expand -> depthwise) submitted as one PC job:
/// channel blocks are aligned so each NPU core runs the producer's channel
/// blocks followed by the consumer's matching blocks (no cross-core barrier
/// needed because depthwise blocks depend only on the same input channels).
pub struct MergedConvPair {
    regcmd: Buffer,
    tasks: Buffer,
    segs: [(usize, usize); 3],
    n_tasks: usize,
    pub e_model: usize,
    pub d_model: usize,
}

impl MergedConvPair {
    pub fn submit(&self, dev: &Device) -> io::Result<()> {
        super::ensure_family(dev, super::FAMILY_CNA)?;
        let mut subcore = [
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
        ];
        for ci in 0..3 {
            let (st, cnt) = self.segs[ci];
            subcore[2 + ci] = RknpuSubcoreTask {
                task_start: st as u32,
                task_number: cnt as u32,
            };
        }
        let mut submit = RknpuSubmit {
            flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK,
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
            core_mask: 0x7,
            fence_fd: -1,
            subcore_task: subcore,
        };
        dev.submit(&mut submit)?;
        Ok(())
    }

    pub fn n_tasks(&self) -> usize {
        self.n_tasks
    }
}

fn unique_sorted(v: &[usize]) -> Vec<usize> {
    let mut u: Vec<usize> = v.to_vec();
    u.sort_unstable();
    u.dedup();
    u
}

/// Try to merge conv `e` (1x1 pointwise) followed by conv `d` (depthwise,
/// reading e's output directly) into one 3-core PC submit. Returns Ok(None)
/// when the pair is not eligible.
pub fn build_merged_pair(
    dev: &Device,
    models: &[ConvModel],
    e_idx: usize,
    d_idx: usize,
) -> io::Result<Option<MergedConvPair>> {
    if dev.is_rk356x() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "merged conv pair is an RK3588 plan",
        ));
    }
    let me = &models[e_idx];
    let md = &models[d_idx];
    let se = &me.shape;
    let sd = &md.shape;
    if !(se.kh == 1
        && se.kw == 1
        && se.groups == 1
        && se.stride_h == 1
        && se.stride_w == 1
        && se.pad_top == 0
        && se.pad_bottom == 0
        && se.pad_left == 0
        && se.pad_right == 0)
    {
        return Ok(None);
    }
    if !(sd.is_depthwise()
        && sd.in_c == sd.out_c
        && sd.in_c == se.out_c
        && me.out_c == md.out_c
        && md.in_h == me.out_h
        && md.in_w == me.out_w)
    {
        return Ok(None);
    }
    let blocks = unique_sorted(me.task_c0());
    let dblocks = unique_sorted(md.task_c0());
    if blocks != dblocks || blocks.len() < 3 {
        return Ok(None);
    }
    // Distribute channel blocks across the 3 cores as evenly as possible.
    // Blocks are independent (each depthwise block only reads the matching
    // expand channels), so unequal counts like 5 -> (2, 2, 1) are valid.
    let nb = blocks.len();
    let base = nb / 3;
    let rem = nb % 3;
    let mut order: Vec<(bool, usize)> = Vec::new(); // (is_d, task_idx)
    let mut segs = [(0usize, 0usize); 3];
    let mut bi = 0usize;
    for ci in 0..3 {
        let cnt = base + if ci < rem { 1 } else { 0 };
        let start = order.len();
        for &b in &blocks[bi..bi + cnt] {
            for (ti, c) in me.task_c0().iter().enumerate() {
                if *c == b {
                    order.push((false, ti));
                }
            }
            for (ti, c) in md.task_c0().iter().enumerate() {
                if *c == b {
                    order.push((true, ti));
                }
            }
        }
        bi += cnt;
        segs[ci] = (start, order.len() - start);
    }
    if order.len() != me.n_tasks() + md.n_tasks() {
        return Ok(None);
    }
    let n_tasks = order.len();
    let mut bases = Vec::with_capacity(n_tasks);
    let mut total_words = 0usize;
    for &(is_d, ti) in &order {
        let regs = if is_d {
            &md.task_regs()[ti]
        } else {
            &me.task_regs()[ti]
        };
        bases.push(total_words);
        total_words += align_up(regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
    }
    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;
    let mut regcmd = dev.alloc(total_words * 8, data_flags)?;
    let mut tasks = dev.alloc(n_tasks * std::mem::size_of::<RknpuTask>(), task_flags)?;
    let mut words = vec![0u64; total_words];
    let tsize = std::mem::size_of::<RknpuTask>();
    let is_seg_end = |t: usize| -> bool {
        segs.iter().any(|&(st, cnt)| cnt > 0 && t + 1 == st + cnt)
    };
    for t in 0..n_tasks {
        let (is_d, ti) = order[t];
        let m = if is_d { md } else { me };
        let regs = &m.task_regs()[ti];
        let base = bases[t];
        words[base..base + regs.len()].copy_from_slice(regs);
        let enable = e(T_PC, PC_OPERATION_ENABLE, m.pc_enable());
        let tail: [u64; 4] = if !is_seg_end(t) {
            let (nd, nti) = order[t + 1];
            let nregs = if nd {
                &md.task_regs()[nti]
            } else {
                &me.task_regs()[nti]
            };
            let next_addr = regcmd.dma_addr() + (bases[t + 1] * 8) as u64;
            [
                e(
                    T_PC_REG,
                    PC_BASE_ADDRESS,
                    (next_addr & 0xffff_fff0) as u32,
                ),
                e(
                    T_PC_REG,
                    PC_REGISTER_AMOUNTS,
                    (div_ceil(nregs.len(), 2) + 1) as u32,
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
            std::slice::from_raw_parts((&task as *const RknpuTask) as *const u8, tsize)
        };
        tasks.as_mut_slice()[t * tsize..t * tsize + bytes.len()].copy_from_slice(bytes);
    }
    write_u64_slice(&mut regcmd, &words);
    regcmd.sync_to_device()?;
    tasks.sync_to_device()?;
    Ok(Some(MergedConvPair {
        regcmd,
        tasks,
        segs,
        n_tasks,
        e_model: e_idx,
        d_model: d_idx,
    }))
}

/// If the conv's input can be read directly from a producer conv's native
/// `[c1][out_ws][8]` fp16 layout (unpadded rows of real width), returns the
/// expected number of input C1 planes.
pub fn direct_input_c1(s: &Conv2dShape) -> Option<usize> {
    let p = conv_params_hw(s, true);
    if p.use_nhwc {
        return None;
    }
    if s.groups != 1 && !s.is_depthwise() {
        return None;
    }
    // The direct row stride equals the real input width, so the packed
    // width_stride (which may be padded for small channel counts) must match.
    if p.width_stride != s.in_w {
        return None;
    }
    Some(div_ceil(align_up(s.in_c, p.align_c), p.input_pack_c2))
}

/// Surface stride for a direct input buffer (row stride = `in_w` atoms).
/// A producer plane has `plane_stride_atoms` atoms; CNA expects the surface
/// step `(plane_atoms - 4 rows)` in 28-bit two's complement (negative for
/// fewer than four rows).
#[inline]
fn direct_surface_stride(plane_stride_atoms: usize, in_w: usize) -> u32 {
    let raw = plane_stride_atoms as i64 - 4 * in_w as i64;
    (raw as u32) & 0x0fff_ffff
}

/// Surface stride for a full-grid packed input plane of `in_h` rows.
#[inline]
fn packed_surface_stride(in_h: usize, width_stride: usize, use_nhwc: bool) -> u32 {
    if use_nhwc {
        if in_h > 1 {
            (width_stride * (in_h - 1)) as u32
        } else {
            0
        }
    } else {
        let raw = width_stride as i64 * (in_h as i64 - 4);
        (raw as u32) & 0x0fff_ffff
    }
}

fn dma_strides(in_h: usize, width_stride: usize, use_nhwc: bool) -> (u32, u32) {
    if use_nhwc {
        (
            width_stride as u32,
            if in_h > 1 {
                (width_stride * (in_h - 1)) as u32
            } else {
                0
            },
        )
    } else {
        let surf = if in_h >= 4 {
            (width_stride * (in_h - 4)) as i64
        } else {
            // Below four rows the CNA surface stride is negative (28-bit
            // two's complement): line_stride/4 * (h - 4) = width * (h - 4).
            (width_stride as i64) * (in_h as i64 - 4)
        };
        ((width_stride * 4) as u32, (surf as u32) & 0x0fff_ffff)
    }
}

fn cbuf_entries(
    width_stride: usize,
    data_in_channel_aligned: usize,
    in_h: usize,
    is_depthwise: bool,
) -> u32 {
    let row_entries = 1.max(div_ceil(
        width_stride * data_in_channel_aligned,
        2 * FP16_ATOM_ELEMENTS,
    ));
    if data_in_channel_aligned >= 16 || is_depthwise {
        row_entries as u32
    } else {
        (row_entries * in_h * 4) as u32
    }
}

fn feature_grains(floor_grains: usize, min_grains: usize) -> u32 {
    // CNA `FEATURE_GRAINS` is the rows-per-M-tile hint. It must cover the
    // whole input tile (plus a kernel margin for spatial convs); capping it
    // below the tile height makes weight-streaming tasks read stale CBUF
    // entries (wrong outputs at internal tile boundaries).
    floor_grains.max(min_grains) as u32
}

fn data_bank(
    width_stride: usize,
    feature_grains: u32,
    data_in_channel_aligned: usize,
    use_nhwc: bool,
    is_spatial: bool,
    is_depthwise: bool,
) -> u32 {
    if is_spatial && (use_nhwc || is_depthwise) {
        return (RK_CBUF_BANKS - 1) as u32;
    }
    let bytes = width_stride * feature_grains as usize * data_in_channel_aligned * FP16_BYTES;
    div_ceil(bytes, CBUF_BANK_SIZE).clamp(1, RK_CBUF_BANKS - 1) as u32
}

/// Register program for one fp16 conv2d task.
pub fn make_conv2d_regs(
    s: &Conv2dShape,
    in_dma: u64,
    wt_dma: u64,
    out_dma: u64,
    hw_out_fp16: bool,
) -> Vec<u64> {
    make_conv2d_regs_ex(s, in_dma, wt_dma, out_dma, hw_out_fp16, None)
}

/// Bind a conv's input to an existing buffer holding the producer conv's
/// native fp16 output (`[c1][plane_stride_atoms][8]` layout, contiguous rows
/// of `in_w` atoms).
#[derive(Debug, Clone, Copy)]
pub struct DirectInput {
    pub dma: u64,
    pub plane_stride_atoms: usize,
}

/// Parameters for the fused Paddle affine HardSwish epilogue applied while
/// copying a producer's native fp16 output into a consumer conv's input.
#[derive(Clone, Copy, Debug)]
pub struct HSwishAct {
    pub mul_in: f32,
    pub add_in: f32,
    pub shift: f32,
    pub lo: f32,
    pub hi: f32,
    pub div: f32,
    pub mul_out: f32,
    pub add_out: f32,
}

#[cfg(target_arch = "aarch64")]
unsafe fn hswish_u16_slice(src: &[u16], dst: &mut [u16], p: HSwishAct) {
    use std::arch::aarch64::*;
    let n = src.len().min(dst.len());
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let va = vdupq_n_f32(p.mul_in);
        let vb = vdupq_n_f32(p.add_in);
        let vs = vdupq_n_f32(p.shift);
        let vlo = vdupq_n_f32(p.lo);
        let vhi = vdupq_n_f32(p.hi);
        let vinv = vdupq_n_f32(1.0 / p.div);
        let vc = vdupq_n_f32(p.mul_out);
        let vd = vdupq_n_f32(p.add_out);
        let mut i = 0usize;
        while i + 8 <= n {
            let h = vreinterpretq_f16_u16(vld1q_u16(sp.add(i)));
            let x0 = vcvt_f32_f16(vget_low_f16(h));
            let x1 = vcvt_high_f32_f16(h);
            let v0 = vaddq_f32(vmulq_f32(x0, va), vb);
            let v1 = vaddq_f32(vmulq_f32(x1, va), vb);
            let t0 = vminq_f32(vmaxq_f32(vaddq_f32(v0, vs), vlo), vhi);
            let t1 = vminq_f32(vmaxq_f32(vaddq_f32(v1, vs), vlo), vhi);
            let r0 = vaddq_f32(vmulq_f32(vmulq_f32(vmulq_f32(v0, t0), vinv), vc), vd);
            let r1 = vaddq_f32(vmulq_f32(vmulq_f32(vmulq_f32(v1, t1), vinv), vc), vd);
            let out = vcvt_high_f16_f32(vcvt_f16_f32(r0), r1);
            vst1q_u16(dp.add(i), vreinterpretq_u16_f16(out));
            i += 8;
        }
        while i < n {
            let x = half::to_f32(*sp.add(i));
            let v = x * p.mul_in + p.add_in;
            let t = (v + p.shift).clamp(p.lo, p.hi);
            let y = ((v * t) * (1.0 / p.div)) * p.mul_out + p.add_out;
            *dp.add(i) = half::from_f32(y);
            i += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn hswish_u16_slice(src: &[u16], dst: &mut [u16], p: HSwishAct) {
    let n = src.len().min(dst.len());
    for i in 0..n {
        let x = half::to_f32(src[i]);
        let v = x * p.mul_in + p.add_in;
        let t = (v + p.shift).clamp(p.lo, p.hi);
        let y = ((v * t) * (1.0 / p.div)) * p.mul_out + p.add_out;
        dst[i] = half::from_f32(y);
    }
}

/// External fp16 activation surface added in the DPU EW stage after the conv
/// (and its bias/BN epilogue). `dma` points at the first pixel of the task's
/// output tile; `plane_stride_atoms` is the C1-plane stride of the tensor in
/// 8-channel atoms (`out_ws`, so one surface = `out_ws * 16` bytes).
#[derive(Debug, Clone, Copy)]
pub struct DpuAdd {
    pub dma: u64,
    pub plane_stride_atoms: usize,
}

/// DPU epilogue fusion: bias via BS ALU (external f32 operand read through
/// the DPU RDMA), ReLU+RELUX clamp (`relux_max`) via the BN unit, and an
/// optional residual fp16 add via the EW ALU (ERDMA operand).
#[derive(Debug, Clone, Copy)]
pub struct DpuEpilogue {
    /// `Some(dma)` -> BS ALU adds a per-channel f32 bias read via DPU RDMA;
    /// `None` -> BS bypassed (conv output flows straight to BN).
    pub bias_dma: Option<u64>,
    /// `Some(max)` -> BN applies ReLU + RELUX clamp to [0, max];
    /// `None` -> BN bypassed (bias only, no activation).
    pub relux_max: Option<f32>,
    /// Residual fp16 surface added by the EW ALU after conv/bias/BN.
    pub add: Option<DpuAdd>,
}

/// Like [`make_conv2d_regs`], with an optional output surface stride override
/// (used when tiled tasks write into one full-size output surface).
pub fn make_conv2d_regs_ex(
    s: &Conv2dShape,
    in_dma: u64,
    wt_dma: u64,
    out_dma: u64,
    hw_out_fp16: bool,
    out_stride_override: Option<usize>,
) -> Vec<u64> {
    make_conv2d_regs_fused(
        s,
        in_dma,
        wt_dma,
        out_dma,
        hw_out_fp16,
        out_stride_override,
        None,
        None,
        false,
    )
}

/// Same as [`make_conv2d_regs_ex`] with an optional DPU-side bias+relu6
/// epilogue (matches the register pattern found in RKNN-compiled models).
pub fn make_conv2d_regs_fused(
    s: &Conv2dShape,
    in_dma: u64,
    wt_dma: u64,
    out_dma: u64,
    hw_out_fp16: bool,
    out_stride_override: Option<usize>,
    epilogue: Option<DpuEpilogue>,
    surf_stride_override: Option<u32>,
    hw_pad: bool,
) -> Vec<u64> {
    let p = conv_params_hw(s, hw_pad);
    let out_stride = out_stride_override.unwrap_or(p.out_width_stride);
    let data_in_channel_aligned = align_up(s.in_c, p.align_c);
    let weight_bytes_per_kernel = s.kh * s.kw * data_in_channel_aligned * FP16_BYTES;
    let weight_total_bytes = if p.is_depthwise {
        weight_bytes_per_kernel
    } else {
        weight_bytes_per_kernel * s.out_c
    };
    let floor_grains = if p.use_nhwc { p.in_h } else { p.in_h + s.kh };
    let min_grains = if p.is_spatial { s.kh.max(1) } else { 1 };
    let feature_grains = feature_grains(floor_grains, min_grains);
    let data_bank = data_bank(
        p.width_stride,
        p.in_h as u32,
        data_in_channel_aligned,
        p.use_nhwc,
        p.is_spatial,
        p.is_depthwise,
    );
    let out_channel_field = p.out_channel_field as u32;
    let out_precision: u32 = if hw_out_fp16 { 2 } else { 5 };
    let size_e: u32 = if hw_out_fp16 { 1 } else { 3 };
    let bs_size_e: u32 = if p.is_depthwise { 3 } else { size_e };
    let cvt_channel_mask = if s.in_c == 1 && !p.is_depthwise {
        65535u32
    } else if !p.is_depthwise && s.groups == 1 && s.in_c > 4 {
        0u32
    } else if p.use_nhwc {
        (1u32 << s.in_c) - 1
    } else {
        (p.input_pack_c2 as u32) - 1
    };
    let conv_con1_extra: u32 = if p.use_nhwc && s.in_c <= 4 {
        (1 << 30) | (1 << 29) | (((7 + s.in_c) as u32) << 12)
    } else {
        0
    };
    let conv_mode = if p.is_depthwise { 3u32 } else { 0 };
    let out_h = p.out_h as u32;
    let out_w = p.out_w as u32;
    let (line_stride, surf_stride_default) = dma_strides(p.in_h, p.width_stride, p.use_nhwc);
    let surf_stride = surf_stride_override.unwrap_or(surf_stride_default);

    let mut regs = vec![
        e(T_DPU, DPU_S_POINTER, (1 << 3) | (1 << 2) | (1 << 1)),
        // NOTE: DPU RDMA registers are only programmed when the fused
        // epilogue is in use; zeroing them here leaves the RDMA block in a
        // state that makes a later RDMA-enabled task time out.
        e(T_CNA, CNA_CONV_CON1, (2 << 4) | (2 << 7) | conv_con1_extra | conv_mode),
        e(T_CNA, CNA_CONV_CON2, feature_grains << 4),
        e(T_CNA, CNA_CONV_CON3, ((s.stride_h as u32) << 3) | (s.stride_w as u32)),
        e(
            T_CNA,
            CNA_DATA_SIZE0,
            ((p.width_stride as u32) << 16) | p.in_h as u32,
        ),
        e(
            T_CNA,
            CNA_DATA_SIZE1,
            (((s.in_c - 1) as u32) << 16) | data_in_channel_aligned as u32,
        ),
        e(T_CNA, CNA_DATA_SIZE2, out_w),
        e(T_CNA, CNA_DATA_SIZE3, out_w * out_h),
        e(T_CNA, CNA_WEIGHT_SIZE0, weight_total_bytes as u32),
        e(T_CNA, CNA_WEIGHT_SIZE1, weight_bytes_per_kernel as u32),
        e(
            T_CNA,
            CNA_WEIGHT_SIZE2,
            ((s.kw as u32) << 24)
                | ((s.kh as u32) << 16)
                | if p.is_depthwise { 1 } else { s.out_c as u32 },
        ),
        e(
            T_CNA,
            CNA_CBUF_CON0,
            ((RK_CBUF_BANKS as u32 - data_bank) << 4) | data_bank,
        ),
        e(
            T_CNA,
            CNA_CBUF_CON1,
            cbuf_entries(p.width_stride, data_in_channel_aligned, p.in_h, p.is_depthwise),
        ),
        e(
            T_CNA,
            CNA_CVT_CON0,
            ((p.use_nhwc as u32) << 3) | ((p.use_nhwc as u32) << 1) | 1,
        ),
        e(
            T_CNA,
            CNA_PAD_CON0,
            if hw_pad {
                // bits 7:4 = pad_left, bits 3:0 = pad_top
                ((s.pad_top as u32) & 0xf) | (((s.pad_left as u32) & 0xf) << 4)
            } else {
                0
            },
        ),
        e(T_CNA, CNA_PAD_CON1, 0),
        e(T_CNA, CNA_CVT_CON1, 1 << 16),
        e(T_CNA, CNA_CVT_CON2, 1 << 16),
        e(T_CNA, CNA_CVT_CON3, 1 << 16),
        e(T_CNA, CNA_CVT_CON4, 1 << 16),
        e(T_CNA, CNA_FEATURE_DATA_ADDR, in_dma as u32),
        e(T_CNA, CNA_DMA_CON0, (15 << 16) | 15),
        e(T_CNA, CNA_DMA_CON1, line_stride),
        e(T_CNA, CNA_DMA_CON2, surf_stride),
        e(T_CNA, CNA_FC_DATA_SIZE0, ((p.in_w as u32) << 16) | p.in_h as u32),
        e(T_CNA, CNA_FC_DATA_SIZE1, data_in_channel_aligned as u32),
        e(T_CNA, CNA_DCOMP_ADDR0, wt_dma as u32),
        e(T_CNA, CNA_CVT_CON5, cvt_channel_mask),
        e(
            T_CORE,
            CORE_MISC_CFG,
            (2 << 8) | ((p.is_depthwise as u32) << 1) | (p.is_spatial as u32),
        ),
        e(
            T_CORE,
            CORE_DATAOUT_SIZE_0,
            ((out_h - 1) << 16) | (out_w - 1),
        ),
        e(T_CORE, CORE_DATAOUT_SIZE_1, out_channel_field),
        e(T_CORE, CORE_RESERVED_3030, 0),
        e(
            T_DPU,
            DPU_FEATURE_MODE_CFG,
            (15 << 5) | ((3 * p.is_depthwise as u32) << 3) | (2 << 1),
        ),
        e(
            T_DPU,
            DPU_DATA_FORMAT,
            (out_precision << 29) | (2 << 26) | 2,
        ),
        e(T_DPU, DPU_DST_BASE_ADDR, out_dma as u32),
        e(T_DPU, DPU_DST_SURF_STRIDE, (out_stride as u32) << 4),
        e(T_DPU, DPU_DATA_CUBE_WIDTH, out_w - 1),
        e(T_DPU, DPU_DATA_CUBE_HEIGHT, out_h - 1),
        e(T_DPU, DPU_DATA_CUBE_NOTCH, 0),
        e(
            T_DPU,
            DPU_DATA_CUBE_CHANNEL,
            (((s.out_c - 1) as u32) << 16) | out_channel_field,
        ),
        e(T_DPU, DPU_BS_CFG, (1 << 6) | (1 << 4) | (1 << 1) | 1),
        e(
            T_DPU,
            DPU_BS_OW_CFG,
            (bs_size_e << 8) | (bs_size_e << 5) | (bs_size_e << 2) | (1 << 1),
        ),
        e(T_DPU, DPU_WDMA_SIZE_0, out_channel_field),
        e(T_DPU, DPU_WDMA_SIZE_1, ((out_h - 1) << 16) | (out_w - 1)),
        e(T_DPU, DPU_BN_CFG, (1 << 6) | (1 << 4) | (1 << 1) | 1),
        e(
            T_DPU,
            DPU_EW_CFG,
            (1 << 9) | (1 << 8) | (1 << 7) | (1 << 1) | 1,
        ),
        e(T_DPU, DPU_EW_CVT_SCALE_VALUE, 1),
        e(
            T_DPU,
            DPU_OUT_CVT_SCALE,
            if hw_out_fp16 { (1 << 16) | 1 } else { 0 },
        ),
        e(
            T_DPU,
            DPU_SURFACE_ADD,
            ((out_stride * 2) as u32) << 4,
        ),
    ];

    if let Some(ep) = epilogue {
        // BS core: ALU = Add with external operand (bias from DPU RDMA);
        // BN core: ReLU + RELUX clamp at relux_max; EW core: optional residual
        // add with ERDMA operand.
        if ep.bias_dma.is_some() {
            patch_reg(&mut regs, T_DPU, DPU_BS_CFG, 0x20150);
        }
        if let Some(max) = ep.relux_max {
            patch_reg(&mut regs, T_DPU, DPU_BN_CFG, 0x92);
            patch_reg(&mut regs, T_DPU, DPU_BN_RELUX_CMP, max.to_bits());
        } else if ep.bias_dma.is_some() {
            patch_reg(&mut regs, T_DPU, DPU_BN_CFG, 0x53);
            patch_reg(&mut regs, T_DPU, DPU_BN_RELUX_CMP, 0);
        }
        if ep.add.is_some() {
            // EW ALU = fp16 per-pixel add of the conv result with the ERDMA
            // operand: EW_DATA_MODE(1) | EDATA_SIZE(2) | EW_ALU_ALGO(ADD=2) |
            // EW_RELU_BYPASS | EW_OP_CVT_BYPASS | EW_LUT_BYPASS | EW_OP_SRC.
            // (EW_CFG bit 9 is the OP_CVT bypass; bit 8 stays set as in the
            // validated rocket/eltwise words.)
            patch_reg(&mut regs, T_DPU, DPU_EW_CFG, 0x1082_02c0);
            patch_reg(&mut regs, T_DPU, 0x4074, 0); // EW_CVT_OFFSET
            patch_reg(&mut regs, T_DPU, 0x407c, 0); // EW_RELUX_CMP
        }
        if ep.bias_dma.is_some() || ep.add.is_some() {
            if ep.bias_dma.is_some() {
                patch_reg(&mut regs, T_DPU, DPU_BS_ALU_CFG, 0);
                patch_reg(&mut regs, T_DPU, DPU_BS_MUL_CFG, 0);
                patch_reg(&mut regs, T_DPU, DPU_BN_ALU_CFG, 0);
                patch_reg(&mut regs, T_DPU, DPU_BN_MUL_CFG, 0);
            }
            // Note: the DPU RDMA ping-pong mode (S_POINTER bits 1..3) leaves a
            // stale BS operand base across submits when tasks use different bias
            // addresses, so keep the RDMA registers single-buffered.
            patch_reg(&mut regs, T_RDMA, RDMA_S_POINTER, 0);
            patch_reg(&mut regs, T_RDMA, RDMA_DATA_CUBE_WIDTH, (p.out_w - 1) as u32);
            patch_reg(&mut regs, T_RDMA, RDMA_DATA_CUBE_HEIGHT, (p.out_h - 1) as u32);
            // Per-task channel field (not the full model's): the DPU RDMA uses
            // this as the BS/EW operand read geometry; a larger value desyncs
            // the per-channel fetch across chained tasks.
            patch_reg(
                &mut regs,
                T_RDMA,
                RDMA_DATA_CUBE_CHANNEL,
                p.out_channel_field as u32,
            );
            patch_reg(&mut regs, T_RDMA, RDMA_NRDMA_CFG, 0);
            patch_reg(&mut regs, T_RDMA, RDMA_BN_BASE_ADDR, 0);
            patch_reg(&mut regs, T_RDMA, RDMA_SRC_DMA_CFG, 0);
            patch_reg(&mut regs, T_RDMA, 0x5064, 0);
            patch_reg(&mut regs, T_RDMA, RDMA_WEIGHT, 0x01010101);
            if ep.bias_dma.is_some() {
                patch_reg(&mut regs, T_RDMA, RDMA_BRDMA_CFG, 2);
                patch_reg(&mut regs, T_RDMA, RDMA_BS_BASE_ADDR, ep.bias_dma.unwrap() as u32);
            } else {
                patch_reg(&mut regs, T_RDMA, RDMA_BRDMA_CFG, 0);
                patch_reg(&mut regs, T_RDMA, RDMA_BS_BASE_ADDR, 0);
            }
            if let Some(ad) = ep.add {
                // K-accumulation EW recipe: MRDMA reads the first 8-channel
                // surface, ERDMA the next one, COMB_USE=5 combines both feeds
                // with the conv main input. MRDMA/ERDMA read a task's tile atoms
                // sequentially (tile_atoms = out_h*out_w) and then add the
                // notch to land on the same tile in the next same-parity plane;
                // the plane stride is P atoms (padded out_ws for our layout):
                //   notch = 2*P - tile_atoms          (Mesa rkt_regcmd.c geometry)
                // EW_SURF_STRIDE = P; EW_BASE = dma + P*16 bytes.
                // For a full unpadded plane (P == tile_atoms) all three equal P;
                // for a 7x7 plane (P=52, tile=49) notch = 55; for row tiles of a
                // 14x14 plane (P=196, tile=70) notch = 322.
                let stride_atoms = ad.plane_stride_atoms as u32;
                let tile_atoms = (p.out_h * p.out_w) as u32;
                let notch_atoms = (2 * stride_atoms).saturating_sub(tile_atoms);
                let surf_bytes = (ad.plane_stride_atoms as u64) * 16;
                let stride_raw = stride_atoms << 4;
                let notch_raw = notch_atoms << 4;
                patch_reg(&mut regs, T_RDMA, RDMA_SRC_BASE_ADDR, ad.dma as u32);
                patch_reg(&mut regs, T_RDMA, RDMA_ERDMA_CFG, 0x4000_0008);
                patch_reg(&mut regs, T_RDMA, RDMA_EW_BASE_ADDR, (ad.dma + surf_bytes) as u32);
                patch_reg(&mut regs, T_RDMA, RDMA_EW_SURF_STRIDE, stride_raw);
                patch_reg(&mut regs, T_RDMA, 0x504c, notch_raw);
                patch_reg(&mut regs, T_RDMA, RDMA_EW_SURF_NOTCH, notch_raw);
                // Dense EW operand mode (COMB_USE=5, fp16 in/proc, burst 15).
                // Depthwise + EW is not supported (conv_mode=3 hangs the job
                // and the dense mode misreads the operand); FastPlan gates it.
                patch_reg(&mut regs, T_RDMA, RDMA_FEATURE_MODE_CFG, 0x17d40);
            } else {
                patch_reg(&mut regs, T_RDMA, RDMA_SRC_BASE_ADDR, 0);
                patch_reg(&mut regs, T_RDMA, RDMA_ERDMA_CFG, 1);
                patch_reg(&mut regs, T_RDMA, RDMA_EW_BASE_ADDR, 0);
                patch_reg(&mut regs, T_RDMA, RDMA_EW_SURF_STRIDE, 0);
                patch_reg(&mut regs, T_RDMA, 0x504c, 0);
                patch_reg(&mut regs, T_RDMA, RDMA_EW_SURF_NOTCH, 0);
                // feature_mode_cfg bits 2:1 = conv_mode (3 for depthwise);
                // matches RKNN (0x17850 dense / 0x17856 depthwise).
                let rfm = 0x17850u32 | (if p.is_depthwise { 3 } else { 0 } << 1);
                patch_reg(&mut regs, T_RDMA, RDMA_FEATURE_MODE_CFG, rfm);
            }
        }
    }
    regs
}

fn patch_reg(regs: &mut Vec<u64>, target: u64, addr: u64, value: u32) {
    for q in regs.iter_mut() {
        if (*q >> 48) == target && (*q & 0xffff) == addr {
            *q = e(target, addr, value);
            return;
        }
    }
    regs.push(e(target, addr, value));
}


/// Write `regs` plus a PC-chain tail into `words` at `base` (returns nothing).
/// `next` gives (dma_addr, next_regs_len) when chaining another task.
fn write_task(
    words: &mut [u64],
    base: usize,
    regs: &[u64],
    regcmd_dma: u64,
    next: Option<(usize, usize)>,
) {
    words[base..base + regs.len()].copy_from_slice(regs);
    let enable = e(T_PC, PC_OPERATION_ENABLE, (6 << 1) | 1);
    let tail: [u64; 4] = match next {
        Some((next_offset, next_len)) => {
            let next_addr = regcmd_dma + (next_offset * 8) as u64;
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
        }
        None => [
            e(T_PC_REG, PC_BASE_ADDRESS, 0),
            e(T_PC_REG, PC_REGISTER_AMOUNTS, 0),
            e(T_VERSION, 0, 0),
            enable,
        ],
    };
    words[base + regs.len()..base + regs.len() + 4].copy_from_slice(&tail);
}

fn write_u16_slice(buf: &mut crate::buffer::Buffer, data: &[u16]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn write_u64_slice(buf: &mut crate::buffer::Buffer, data: &[u64]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn pack_input(s: &Conv2dShape, p: &ConvParams, input: &[u16]) -> Vec<u16> {
    // Pad the NCHW input on the CPU side (zero padding), writing directly
    // into the packed layout (no intermediate padded plane copies).
    let ih = p.in_h;
    let pad_top = s.pad_top;
    let pad_left = s.pad_left;
    let in_plane = s.in_h * s.in_w;
    if p.use_nhwc {
        let mut out = vec![0u16; ih * p.width_stride * s.in_c];
        for c in 0..s.in_c {
            let in_c_off = c * in_plane;
            for h in 0..s.in_h {
                let src_row = &input[in_c_off + h * s.in_w..in_c_off + (h + 1) * s.in_w];
                let dst_row = ((h + pad_top) * p.width_stride + pad_left) * s.in_c + c;
                for (w, &v) in src_row.iter().enumerate() {
                    out[dst_row + w * s.in_c] = v;
                }
            }
        }
        out
    } else {
        let aligned_c = align_up(s.in_c, p.align_c);
        let c2 = p.input_pack_c2;
        let c1 = div_ceil(aligned_c, c2);
        let mut out = vec![0u16; c1 * ih * p.width_stride * c2];
        for c in 0..s.in_c {
            let c1_idx = c / c2;
            let lane = c % c2;
            let in_c_off = c * in_plane;
            for h in 0..s.in_h {
                let src_row = &input[in_c_off + h * s.in_w..in_c_off + (h + 1) * s.in_w];
                let dst_base = (((c1_idx * ih + h + pad_top) * p.width_stride) + pad_left)
                    * c2
                    + lane;
                for (w, &v) in src_row.iter().enumerate() {
                    out[dst_base + w * c2] = v;
                }
            }
        }
        out
    }
}

fn pack_weights(s: &Conv2dShape, p: &ConvParams, weight: &[u16]) -> Vec<u16> {
    let aligned_in_c = p.align_c * div_ceil(s.in_c, p.align_c);
    if p.is_depthwise {
        // Depthwise: [kh][kw][aligned_in_c]
        let mut out = vec![0u16; s.kh * s.kw * aligned_in_c];
        for c in 0..s.out_c.min(s.in_c) {
            for i in 0..s.kh {
                for j in 0..s.kw {
                    out[(i * s.kw + j) * aligned_in_c + c] =
                        weight[(c * s.kh + i) * s.kw + j];
                }
            }
        }
        return out;
    }
    let in_per_oc = s.in_c; // groups == 1
    let pack_out_c = s.out_c;
    let ic_group = if aligned_in_c >= 32 && aligned_in_c.is_multiple_of(32) {
        32
    } else {
        p.align_c
    };
    let taps = s.kh * s.kw;
    let ic_blocks = aligned_in_c / ic_group;
    let mut out = Vec::with_capacity(pack_out_c * aligned_in_c * taps);
    for ocb in 0..div_ceil(pack_out_c, 16) {
        let block_oc = 16.min(pack_out_c - ocb * 16);
        for ib in 0..ic_blocks {
            let ib0 = ib * ic_group;
            let full = ib0 + ic_group <= in_per_oc;
            for i in 0..s.kh {
                for j in 0..s.kw {
                    let tap = i * s.kw + j;
                    for o in 0..block_oc {
                        let oc = ocb * 16 + o;
                        let oc_base = oc * in_per_oc * taps;
                        if full {
                            for ii in 0..ic_group {
                                out.push(weight[oc_base + (ib0 + ii) * taps + tap]);
                            }
                        } else {
                            for ii in 0..ic_group {
                                let ic = ib0 + ii;
                                out.push(if ic < in_per_oc {
                                    weight[oc_base + ic * taps + tap]
                                } else {
                                    0
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Raw NPU output surface of a conv2d call (before channel/atom unpacking).
#[derive(Debug, Clone)]
pub enum Conv2dRawData {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

#[derive(Debug, Clone)]
pub struct Conv2dRaw {
    pub out_h: usize,
    pub out_w: usize,
    pub out_width_stride: usize,
    pub align_out_c: usize,
    pub unpack_c2: usize,
    pub data: Conv2dRawData,
}

/// Run the conv2d kernel and return the raw output surface.
///
/// Output channels are processed in 16-channel tiles, one task per tile, each
/// writing its own 16-channel slab of the output surface.
pub fn conv2d_f16_raw(
    dev: &Device,
    s: Conv2dShape,
    input: &[u16],
    weight: &[u16],
) -> io::Result<Conv2dRaw> {
    if dev.is_rk356x() {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "conv2d_f16_raw: RK356x uses conv2d_f16_rk356x; raw RK3588 plan is unsupported",
        ));
    }
    assert_eq!(input.len(), s.in_c * s.in_h * s.in_w);
    assert_eq!(weight.len(), s.weight_len());
    let pg = conv_params(&s);
    let hw_out_fp16 = pg.is_spatial
        || pg.is_depthwise
        || s.out_c >= 128
        || pg.out_width_stride > RK_MAX_CONV_FLAT_STRIDE;

    let unpack_c2 = if hw_out_fp16 {
        FP16_ATOM_ELEMENTS / FP16_BYTES
    } else {
        FP16_ATOM_ELEMENTS / FP32_BYTES
    };
    let elem_bytes = if hw_out_fp16 { FP16_BYTES } else { FP32_BYTES };
    let out_c1 = div_ceil(pg.out_channel_field + 1, unpack_c2);
    let raw_elems = out_c1 * pg.out_width_stride * unpack_c2;
    let raw_bytes = raw_elems * elem_bytes;

    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;

    let mut output_buf = dev.alloc(raw_bytes.max(256), data_flags)?;
    for b in output_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    // Flush the zero fill before the NPU writes into the same cacheable buffer.
    output_buf.sync_to_device()?;

    let packed_input = pack_input(&s, &pg, input);
    let mut input_buf = dev.alloc(packed_input.len() * FP16_BYTES, data_flags)?;
    write_u16_slice(&mut input_buf, &packed_input);
    input_buf.sync_to_device()?;

    let oc_tiles = if pg.is_depthwise { 1 } else { div_ceil(s.out_c, 16) };
    let weight_per_oc = (s.in_c / s.groups) * s.kh * s.kw;
    for t in 0..oc_tiles {
        let oc0 = t * 16;
        let oc_tile = if pg.is_depthwise { s.out_c } else { 16.min(s.out_c - oc0) };
        let ts = Conv2dShape {
            out_c: oc_tile,
            ..s
        };
        let p = conv_params(&ts);
        let w_slice = if pg.is_depthwise {
            weight
        } else {
            &weight[oc0 * weight_per_oc..(oc0 + oc_tile) * weight_per_oc]
        };
        let packed_weight = pack_weights(&ts, &p, w_slice);

        let mut weight_buf = dev.alloc(packed_weight.len() * FP16_BYTES, data_flags)?;
        write_u16_slice(&mut weight_buf, &packed_weight);
        weight_buf.sync_to_device()?;

        let regs_len = make_conv2d_regs(&ts, 0, 0, 0, hw_out_fp16).len();
        let regcmd_words = align_up(regs_len + PC_CHAIN_TAIL_QWORDS, 2);
        let mut regcmd_buf = dev.alloc(regcmd_words * 8, data_flags)?;
        let mut tasks_buf = dev.alloc(std::mem::size_of::<RknpuTask>(), task_flags)?;

        let out_dma = output_buf.dma_addr()
            + (t * pg.out_width_stride * 16 * elem_bytes) as u64;
        let regs = make_conv2d_regs(
            &ts,
            input_buf.dma_addr(),
            weight_buf.dma_addr(),
            out_dma,
            hw_out_fp16,
        );
        let mut words = vec![0u64; regcmd_words];
        write_task(&mut words, 0, &regs, regcmd_buf.dma_addr(), None);
        write_u64_slice(&mut regcmd_buf, &words);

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
        regcmd_buf.sync_to_device()?;
        tasks_buf.sync_to_device()?;

        super::ensure_family(dev, super::FAMILY_CNA)?;
    if std::env::var("RSRCNN_CONV_RESET").as_deref() == Ok("1") {
        dev.reset()?;
    }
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
    }
    output_buf.sync_from_device()?;

    let out_raw = output_buf.as_slice();
    let data = if hw_out_fp16 {
        let words = unsafe { std::slice::from_raw_parts(out_raw.as_ptr() as *const u16, raw_elems) };
        Conv2dRawData::F16(words.to_vec())
    } else {
        let words = unsafe { std::slice::from_raw_parts(out_raw.as_ptr() as *const u32, raw_elems) };
        Conv2dRawData::F32(words.iter().map(|w| f32::from_bits(*w)).collect())
    };
    Ok(Conv2dRaw {
        out_h: pg.out_h,
        out_w: pg.out_w,
        out_width_stride: pg.out_width_stride,
        align_out_c: pg.out_channel_field + 1,
        unpack_c2,
        data,
    })
}

impl Conv2dRaw {
    /// Unpack the raw output surface into `[out_c][out_h][out_w]` as f32.
    pub fn unpack(&self, out_c: usize) -> Vec<f32> {
        let atoms = self.out_h * self.out_w;
        let mut result = vec![0f32; out_c * atoms];
        for c in 0..out_c {
            let c1_idx = c / self.unpack_c2;
            let lane = c % self.unpack_c2;
            for atom in 0..atoms {
                let idx = (c1_idx * self.out_width_stride + atom) * self.unpack_c2 + lane;
                let v = match &self.data {
                    Conv2dRawData::F32(v) => v[idx],
                    Conv2dRawData::F16(v) => half::to_f32(v[idx]),
                };
                result[c * atoms + atom] = v;
            }
        }
        result
    }
}

/// FP16 Conv2D (batch 1, groups 1 or depthwise) on the NPU.
///
/// `input` is `[in_c][in_h][in_w]` binary16 bits, `weight` is
/// `[out_c][in_c/groups][kh][kw]` binary16 bits. Returns `[out_c][out_h][out_w]`
/// as `f32` (values are the hardware result, fp16-rounded when the NPU writes
/// fp16). Large outputs are split into horizontal output-row tiles.
/// One channel block of a conv: depthwise block of 32 channels or a
/// 16-channel output group, with its packed weights.
struct ChanJob {
    sub: Conv2dShape,
    weight: Vec<u16>,
    c0: usize,
    ic0: usize,
}

fn sl_in_offs_push(v: &mut Vec<usize>, x: usize) {
    v.push(x);
}

fn write_u16_slice_at(buf: &mut Buffer, off: usize, data: &[u16]) {
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) };
    let dst = &mut buf.as_mut_slice()
        [off..off + bytes.len()];
    dst.copy_from_slice(bytes);
}

/// Largest input-channel chunk that keeps one dense 16-output-channel job
/// within the CNA CBUF bank budget (features + streamed weights <= 11 banks,
/// leaving headroom to the 12-bank hardware limit). Large kernels such as
/// 1024->128 3x3 would otherwise request 9 weight banks + 3 feature banks and
/// hang the NPU.
fn dense_ic_chunk(s: &Conv2dShape, p: &ConvParams) -> usize {
    let align = p.align_c.max(1);
    let oc_tile = 16.min(s.out_c.max(1));
    let w_per_oc = s.kh * s.kw * FP16_BYTES;
    let mut chunk = align_up(s.in_c.max(1), align);
    let kh = s.kh.max(1);
    // CNA programs FEATURE_GRAINS = tile_in_h + kh, so the CBUF feature
    // footprint is (tile_in_h + kh) rows. For channel-chunk sizing use the
    // smallest achievable row tile (min(in_h, kh) input rows) and keep the
    // feature footprint strictly below the hardware limit (<= 9 banks, i.e.
    // at least 2 banks left for streamed weights) in addition to the shared
    // feature+weight <= 11 bank budget.
    let feature_rows = s.in_h.max(1).min(kh) + kh;
    loop {
        let aligned = align_up(chunk, align);
        let wb = div_ceil(oc_tile * chunk * s.kh * s.kw * FP16_BYTES, CBUF_BANK_SIZE);
        let row_bytes = p.width_stride * aligned * FP16_BYTES;
        let fb = div_ceil(row_bytes * feature_rows, CBUF_BANK_SIZE);
        if (fb <= 9 && wb + fb <= 11) || chunk <= align {
            let _ = w_per_oc;
            return chunk;
        }
        let next = align_up(div_ceil(chunk, 2), align);
        if next >= chunk {
            return align;
        }
        chunk = next;
    }
}

/// Largest CNA input width (padded columns) the hardware handles reliably.
/// Empirically inputs wider than 4096 columns corrupt outputs (the CNA reads
/// only the first 4096 columns / overflows its CBUF line entries), and wider
/// DPU outputs can hang the job. `conv2d_f16` column-tiles anything wider.
const MAX_CNA_IN_W: usize = 4096;
/// Largest kernel width the CNA weight-size register/hardware accepts: kw=31
/// works, kw>=32 hangs the job. Larger kernels are split into width chunks and
/// accumulated.
const MAX_CNA_KERNEL_W: usize = 31;

/// Maximum output columns per conv2d call so that every tile's padded input
/// width `(out_w - 1) * stride_w + kw` stays <= MAX_CNA_IN_W.
fn max_width_tile_out(s: &Conv2dShape) -> usize {
    if s.kw > MAX_CNA_IN_W {
        1
    } else {
        (MAX_CNA_IN_W - s.kw) / s.stride_w.max(1) + 1
    }
}

/// CPU fallback for convolutions whose stride cannot be represented by the
/// CNA_CONV_CON3 register (stride fields are 3 bits wide, so the NPU only
/// supports strides 0..=7; larger strides truncate in hardware and hang or
/// produce wrong results). Handles groups, depthwise, and padding.
fn conv2d_f16_cpu_stride(s: &Conv2dShape, input: &[u16], weight: &[u16]) -> Vec<f32> {
    let out_h = s.out_h();
    let out_w = s.out_w();
    let out_plane = out_h * out_w;
    let in_per = s.in_c / s.groups;
    let out_per = s.out_c / s.groups;
    let in_plane = s.in_h * s.in_w;
    let w_per_oc = in_per * s.kh * s.kw;
    let in_f: Vec<f32> = input.iter().map(|&v| half::to_f32(v)).collect();
    let w_f: Vec<f32> = weight.iter().map(|&v| half::to_f32(v)).collect();
    let mut out = vec![0f32; s.out_c * out_plane];
    for g in 0..s.groups {
        let oc_base = g * out_per;
        let ic_base = g * in_per;
        for oc in 0..out_per {
            let w_oc = &w_f[(oc_base + oc) * w_per_oc..(oc_base + oc + 1) * w_per_oc];
            for oy in 0..out_h {
                let iy0 = oy as isize * s.stride_h as isize - s.pad_top as isize;
                let ky_lo = (-iy0).max(0) as usize;
                let ky_hi = (s.in_h as isize - iy0).clamp(0, s.kh as isize) as usize;
                if ky_lo >= ky_hi {
                    continue;
                }
                for ox in 0..out_w {
                    let ix0 = ox as isize * s.stride_w as isize - s.pad_left as isize;
                    let kx_lo = (-ix0).max(0) as usize;
                    let kx_hi = (s.in_w as isize - ix0).clamp(0, s.kw as isize) as usize;
                    if kx_lo >= kx_hi {
                        continue;
                    }
                    let mut acc = 0f32;
                    for ic in 0..in_per {
                        let in_c_off = (ic_base + ic) * in_plane;
                        let w_ic_off = ic * s.kh * s.kw;
                        for ky in ky_lo..ky_hi {
                            let row = in_c_off + (iy0 + ky as isize) as usize * s.in_w;
                            let w_row = w_ic_off + ky * s.kw;
                            for kx in kx_lo..kx_hi {
                                let ix = (ix0 + kx as isize) as usize;
                                acc += in_f[row + ix] * w_oc[w_row + kx];
                            }
                        }
                    }
                    out[(oc_base + oc) * out_plane + oy * out_w + ox] = acc;
                }
            }
        }
    }
    out
}

/// Whether a shape can execute through the persistent [`ConvModel`] path
/// unchanged: standard dense/depthwise kernel, no stride truncation, width
/// within one CNA tile, and dense input channels fitting the CBUF weight bank
/// budget (no `dense_ic_chunk` summation needed).
/// True when `fill_from_native` can copy from a producer conv's native fp16
/// output layout into this conv's input layout (channel-block 8 layout, no
/// NHWC path).
pub fn native_input_layout_ok(s: &Conv2dShape) -> bool {
    let p = conv_params(s);
    !p.use_nhwc && p.input_pack_c2 == 8 && pg_fit_check(s)
}
fn pg_fit_check(_s: &Conv2dShape) -> bool { true }
pub(crate) fn conv_model_eligible(s: &Conv2dShape) -> bool {
    if !(s.groups == 1 || s.is_depthwise()) {
        return false;
    }
    if s.stride_h > 7 || s.stride_w > 7 || s.kw > MAX_CNA_KERNEL_W {
        return false;
    }
    if s.out_w() > max_width_tile_out(s) {
        return false;
    }
    if s.groups == 1 {
        let p = conv_params(s);
        if dense_ic_chunk(s, &p) < s.in_c {
            return false;
        }
    }
    true
}

pub fn conv2d_f16(
    dev: &Device,
    s: Conv2dShape,
    input: &[u16],
    weight: &[u16],
) -> io::Result<Vec<f32>> {
    if input.len() != s.in_c * s.in_h * s.in_w {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "conv2d_f16: input len {} != {}x{}x{}",
                input.len(),
                s.in_c,
                s.in_h,
                s.in_w
            ),
        ));
    }
    if weight.len() != s.weight_len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "conv2d_f16: weight len {} != {}",
                weight.len(),
                s.weight_len()
            ),
        ));
    }
    if s.groups == 0 || !s.in_c.is_multiple_of(s.groups) || !s.out_c.is_multiple_of(s.groups) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("conv2d_f16: invalid groups {} for {:?}", s.groups, s),
        ));
    }
    if dev.is_rk356x() {
        return super::rk356x_conv::conv2d_f16_rk356x(dev, s, input, weight);
    }
    // The CNA_CONV_CON3 stride fields are 3 bits wide (max stride 7); larger
    // strides such as CLIP's 32x32 patch embedding truncate in hardware.
    // Fall back to a CPU implementation for those rare shapes.
    if s.stride_h > 7 || s.stride_w > 7 {
        return Ok(conv2d_f16_cpu_stride(&s, input, weight));
    }
    // Grouped (non-depthwise) convs are executed as independent per-group
    // dense convs; the NPU weight/feature layout only models groups == 1 or
    // full depthwise. Tiny grouped convs (e.g. transformer conv modules)
    // are far cheaper on CPU than launching one NPU job per group.
    if s.groups > 1 && !s.is_depthwise() {
        let in_per = s.in_c / s.groups;
        let out_per = s.out_c / s.groups;
        let macs = s
            .out_c
            .saturating_mul(in_per)
            .saturating_mul(s.kh)
            .saturating_mul(s.kw)
            .saturating_mul(s.out_h())
            .saturating_mul(s.out_w());
        if macs <= 1 << 20 {
            return Ok(conv2d_f16_cpu_stride(&s, input, weight));
        }
        let out_h = s.out_h();
        let out_w = s.out_w();
        let out_plane = out_h * out_w;
        let mut result = vec![0f32; s.out_c * out_plane];
        let in_plane = in_per * s.in_h * s.in_w;
        let w_per_oc = in_per * s.kh * s.kw;
        let sub = Conv2dShape {
            in_c: in_per,
            out_c: out_per,
            groups: 1,
            ..s
        };
        for g in 0..s.groups {
            let in_slice = &input[g * in_plane..(g + 1) * in_plane];
            let w_slice = &weight[g * out_per * w_per_oc..(g + 1) * out_per * w_per_oc];
            let part = conv2d_f16(dev, sub, in_slice, w_slice)?;
            for oc in 0..out_per {
                let src = &part[oc * out_plane..(oc + 1) * out_plane];
                let dst = &mut result[(g * out_per + oc) * out_plane
                    ..(g * out_per + oc + 1) * out_plane];
                dst.copy_from_slice(src);
            }
        }
        return Ok(result);
    }
    let out_h = s.out_h();
    let out_w = s.out_w();
    // Wide kernels (e.g. wav2vec2 positional conv kw=128): split the kernel
    // along width into <= MAX_CNA_KERNEL_W chunks, run each over the matching
    // input slice, and sum the partial outputs.
    if s.kw > MAX_CNA_KERNEL_W {
        let in_per = s.in_c / s.groups;
        let n_k = div_ceil(s.kw, MAX_CNA_KERNEL_W);
        let base_k = s.kw / n_k;
        let rem_k = s.kw % n_k;
        let out_plane = out_h * out_w;
        let mut result = vec![0f32; s.out_c * out_plane];
        let mut k0 = 0usize;
        for ti in 0..n_k {
            let len = base_k + if ti < rem_k { 1 } else { 0 };
            if len == 0 {
                continue;
            }
            let k1 = k0 + len;
            let min_x = k0 as isize - s.pad_left as isize;
            let max_x = (out_w as isize - 1) * s.stride_w as isize
                + k1 as isize
                - 1
                - s.pad_left as isize;
            let x0 = min_x.clamp(0, s.in_w as isize) as usize;
            let x1 = (max_x + 1).clamp(0, s.in_w as isize) as usize;
            if x1 > x0 {
                let sub_w = x1 - x0;
                let pad_left_sub = (x0 as isize - min_x) as usize;
                let pad_right_sub = (max_x - (x1 as isize - 1)).max(0) as usize;
                let mut sub_input = vec![0u16; s.in_c * s.in_h * sub_w];
                for c in 0..s.in_c {
                    for yy in 0..s.in_h {
                        let src = (c * s.in_h + yy) * s.in_w + x0;
                        let dst = (c * s.in_h + yy) * sub_w;
                        sub_input[dst..dst + sub_w]
                            .copy_from_slice(&input[src..src + sub_w]);
                    }
                }
                let mut w_sub = vec![0u16; s.out_c * in_per * s.kh * len];
                for oc in 0..s.out_c {
                    for icg in 0..in_per {
                        for ky in 0..s.kh {
                            let src = ((oc * in_per + icg) * s.kh + ky) * s.kw + k0;
                            let dst = ((oc * in_per + icg) * s.kh + ky) * len;
                            w_sub[dst..dst + len].copy_from_slice(&weight[src..src + len]);
                        }
                    }
                }
                let sub = Conv2dShape {
                    kw: len,
                    in_w: sub_w,
                    pad_left: pad_left_sub,
                    pad_right: pad_right_sub,
                    ..s
                };
                let part = conv2d_f16(dev, sub, &sub_input, &w_sub)?;
                for (r, v) in result.iter_mut().zip(part.iter()) {
                    *r += *v;
                }
            }
            k0 = k1;
        }
        return Ok(result);
    }
    // Column tiles for wide Conv1D-style layers: keep every tile's padded
    // input width <= MAX_CNA_IN_W (also keeps the tile output width <= 4096).
    let max_tile_out_w = max_width_tile_out(&s);
    if out_w > max_tile_out_w {
        let n_w = div_ceil(out_w, max_tile_out_w).max(1);
        let base_w = out_w / n_w;
        let rem_w = out_w % n_w;
        let out_plane = out_h * out_w;
        let mut result = vec![0f32; s.out_c * out_plane];
        let mut ox0 = 0usize;
        for ti in 0..n_w {
            let m_w = base_w + if ti < rem_w { 1 } else { 0 };
            if m_w == 0 {
                continue;
            }
            let ix_min = ox0 as isize * s.stride_w as isize - s.pad_left as isize;
            let ix_max = (ox0 + m_w - 1) as isize * s.stride_w as isize
                + s.kw as isize
                - 1
                - s.pad_left as isize;
            let x0 = ix_min.clamp(0, s.in_w as isize) as usize;
            let x1 = (ix_max + 1).clamp(0, s.in_w as isize) as usize;
            if x1 > x0 {
                let pad_left_sub = (x0 as isize - ix_min) as usize;
                let pad_right_sub = (ix_max - (x1 as isize - 1)).max(0) as usize;
                let sub_w = x1 - x0;
                let mut sub_input = vec![0u16; s.in_c * s.in_h * sub_w];
                for c in 0..s.in_c {
                    for yy in 0..s.in_h {
                        let src = (c * s.in_h + yy) * s.in_w + x0;
                        let dst = (c * s.in_h + yy) * sub_w;
                        sub_input[dst..dst + sub_w]
                            .copy_from_slice(&input[src..src + sub_w]);
                    }
                }
                let sub = Conv2dShape {
                    in_w: sub_w,
                    pad_left: pad_left_sub,
                    pad_right: pad_right_sub,
                    ..s
                };
                let part = conv2d_f16(dev, sub, &sub_input, weight)?;
                for c in 0..s.out_c {
                    for yy in 0..out_h {
                        let src = (c * out_h + yy) * m_w;
                        let dst = c * out_plane + yy * out_w + ox0;
                        result[dst..dst + m_w].copy_from_slice(&part[src..src + m_w]);
                    }
                }
            }
            ox0 += m_w;
        }
        return Ok(result);
    }
    let pg = conv_params(&s);
    let hw_out_fp16 = pg.is_spatial
        || pg.is_depthwise
        || s.out_c >= 128
        || pg.out_width_stride > RK_MAX_CONV_FLAT_STRIDE;
    let unpack_c2 = if hw_out_fp16 {
        FP16_ATOM_ELEMENTS / FP16_BYTES
    } else {
        FP16_ATOM_ELEMENTS / FP32_BYTES
    };
    let elem_bytes = if hw_out_fp16 { FP16_BYTES } else { FP32_BYTES };

    // Row tiles: balanced sizes (no 1-row remainder; out_h == 1 is not
    // supported by the kernel configuration).
    let row_probe = if !s.is_depthwise() && s.groups == 1 {
        let pp = conv_params(&s);
        let chunk = dense_ic_chunk(&s, &pp);
        if chunk < s.in_c {
            Conv2dShape { in_c: chunk, ..s }
        } else {
            s
        }
    } else {
        s
    };
    let max_rows = tile_out_rows(&row_probe);
    let n_tiles = div_ceil(out_h, max_rows.max(1)).max(1);
    let base = out_h / n_tiles;
    let rem = out_h % n_tiles;
    let mut row_tiles: Vec<(usize, usize)> = Vec::new();
    let mut oy0 = 0usize;
    for ti in 0..n_tiles {
        let m = base + if ti < rem { 1 } else { 0 };
        if m == 0 {
            continue;
        }
        row_tiles.push((oy0, m));
        oy0 += m;
    }

    let mut chan_jobs: Vec<ChanJob> = Vec::new();
    if s.is_depthwise() {
        let w_per_oc = s.kh * s.kw;
        let mut c0 = 0usize;
        while c0 < s.out_c {
            let blk = 32.min(s.out_c - c0);
            let hw = blk.max(32);
            let sub = Conv2dShape {
                in_c: hw,
                out_c: hw,
                groups: hw,
                ..s
            };
            let mut sub_w = vec![0u16; hw * w_per_oc];
            for i in 0..blk {
                let src = (c0 + i) * w_per_oc;
                sub_w[i * w_per_oc..(i + 1) * w_per_oc]
                    .copy_from_slice(&weight[src..src + w_per_oc]);
            }
            let sp = conv_params(&sub);
            let packed = pack_weights(&sub, &sp, &sub_w);
            chan_jobs.push(ChanJob {
                sub,
                weight: packed,
                c0,
                ic0: 0,
            });
            c0 += blk;
        }
    } else {
        let weight_per_oc = s.in_c * s.kh * s.kw;
        let p_full = conv_params(&s);
        let ic_chunk = if s.groups == 1 {
            dense_ic_chunk(&s, &p_full)
        } else {
            s.in_c
        };
        let mut ii0 = 0usize;
        while ii0 < s.in_c {
            let chunk = ic_chunk.min(s.in_c - ii0);
            let mut oc0 = 0usize;
            while oc0 < s.out_c {
                let oc_tile = 16.min(s.out_c - oc0);
                let ts = Conv2dShape {
                    in_c: chunk,
                    out_c: oc_tile,
                    ..s
                };
                let tp = conv_params(&ts);
                let packed = if chunk == s.in_c {
                    pack_weights(
                        &ts,
                        &tp,
                        &weight[oc0 * weight_per_oc..(oc0 + oc_tile) * weight_per_oc],
                    )
                } else {
                    let kw_elems = s.kh * s.kw;
                    let mut w_slice = vec![0u16; oc_tile * chunk * kw_elems];
                    for o in 0..oc_tile {
                        let src_oc = (oc0 + o) * weight_per_oc + ii0 * kw_elems;
                        let dst_oc = o * chunk * kw_elems;
                        w_slice[dst_oc..dst_oc + chunk * kw_elems]
                            .copy_from_slice(&weight[src_oc..src_oc + chunk * kw_elems]);
                    }
                    pack_weights(&ts, &tp, &w_slice)
                };
                chan_jobs.push(ChanJob {
                    sub: ts,
                    weight: packed,
                    c0: oc0,
                    ic0: ii0,
                });
                oc0 += oc_tile;
            }
            ii0 += chunk;
        }
    }

    let data_flags = RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU;
    let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;

    // Pack every unique (input-channel chunk x row tile) input slice once;
    // output-channel tiles sharing that input chunk reference the same slice.
    struct Slice {
        packed: Vec<u16>,
    }
    struct Job {
        chan: usize,
        oy0: usize,
        m: usize,
        slice: usize,
    }
    let mut slices: Vec<Slice> = Vec::new();
    let mut jobs: Vec<Job> = Vec::new();
    let mut slice_map: std::collections::HashMap<(usize, usize, usize, usize), usize> =
        std::collections::HashMap::new();
    let is_dw = s.is_depthwise();
    for (ci, cj) in chan_jobs.iter().enumerate() {
        for (rt, &(oy0, m)) in row_tiles.iter().enumerate() {
            let key = (
                if is_dw { cj.c0 } else { cj.ic0 },
                cj.sub.in_c,
                if is_dw { cj.sub.groups } else { 0 },
                rt,
            );
            let si = if let Some(&idx) = slice_map.get(&key) {
                idx
            } else {
                let packed = pack_tile_input(&s, input, cj, oy0, m);
                let idx = slices.len();
                slices.push(Slice { packed });
                slice_map.insert(key, idx);
                idx
            };
            jobs.push(Job { chan: ci, oy0, m, slice: si });
        }
    }
    let mut slice_offs = vec![0usize; slices.len()];
    let mut in_total = 0usize;
    for (si, sl) in slices.iter().enumerate() {
        slice_offs[si] = in_total;
        in_total += align_up(sl.packed.len() * FP16_BYTES, 16);
    }
    let mut input_buf = dev.alloc(in_total.max(256), data_flags)?;
    for (si, sl) in slices.iter().enumerate() {
        write_u16_slice_at(&mut input_buf, slice_offs[si], &sl.packed);
    }
    input_buf.sync_to_device()?;

    let mut w_offs = vec![0usize; chan_jobs.len()];
    let mut w_total = 0usize;
    for cj in &chan_jobs {
        w_total += align_up(cj.weight.len() * FP16_BYTES, 16);
    }
    let mut weight_buf = dev.alloc(w_total.max(256) + 65536, data_flags)?;
    for b in weight_buf.as_mut_slice()[w_total.max(256)..].iter_mut() {
        *b = 0;
    }
    let mut off = 0usize;
    for (ci, cj) in chan_jobs.iter().enumerate() {
        w_offs[ci] = off;
        write_u16_slice_at(&mut weight_buf, off, &cj.weight);
        off = align_up(off + cj.weight.len() * FP16_BYTES, 16);
    }
    weight_buf.sync_to_device()?;

    let jobs = &jobs[..];
    let n = jobs.len();

    // Per-job register programs (addresses known now that buffers exist).
    // All job outputs live in one buffer (page-aligned regions).
    struct JobRegs {
        out_off: usize,
        ows: usize,
        regs: Vec<u64>,
    }
    let mut out_sizes = Vec::with_capacity(n);
    let mut out_offs = Vec::with_capacity(n);
    let mut out_total = 0usize;
    let mut ows_vec = Vec::with_capacity(n);
    for j in jobs.iter() {
        let cj = &chan_jobs[j.chan];
        let tile_sub = tile_sub_shape(&s, cj, j.oy0, j.m);
        let sp = conv_params(&tile_sub);
        let out_c1 = div_ceil(sp.out_channel_field + 1, unpack_c2);
        let ows = sp.out_width_stride;
        // DPU writes padding C1 planes beyond the nominal channel count;
        // reserve them so jobs cannot overwrite neighbouring output tiles
        // (or unrelated GEM objects on a reassigned IOVA).
        let size = ((out_c1 + OUT_EXTRA_PLANES) * ows * unpack_c2 * elem_bytes).max(256);
        out_offs.push(out_total);
        out_sizes.push(size);
        out_total += align_up(size, 4096);
        ows_vec.push(ows);
    }
    let mut out_buf = dev.alloc(out_total.max(4096), data_flags)?;
    for b in out_buf.as_mut_slice().iter_mut() {
        *b = 0;
    }
    out_buf.sync_to_device()?;
    let mut job_regs: Vec<JobRegs> = Vec::with_capacity(n);
    for (ji, j) in jobs.iter().enumerate() {
        let cj = &chan_jobs[j.chan];
        let out_dma = out_buf.dma_addr() + out_offs[ji] as u64;
        let regs = make_tile_regs(
            &s,
            cj,
            j.oy0,
            j.m,
            input_buf.dma_addr() + slice_offs[j.slice] as u64,
            weight_buf.dma_addr() + w_offs[j.chan] as u64,
            out_dma,
            hw_out_fp16,
        );
        job_regs.push(JobRegs {
            out_off: out_offs[ji],
            ows: ows_vec[ji],
            regs,
        });
    }
    let multicore = n >= 3 && std::env::var("RSRCNN_MULTICORE").as_deref() != Ok("0");
    let mut segs = [(0usize, 0usize); 3];
    if multicore {
        let base = n / 3;
        let rem = n % 3;
        let mut st = 0usize;
        for ci in 0..3 {
            let cnt = base + if ci < rem { 1 } else { 0 };
            segs[ci] = (st, cnt);
            st += cnt;
        }
    }
    let mut bases = Vec::with_capacity(n);
    let mut regcmd_words = 0usize;
    for jr in &job_regs {
        bases.push(regcmd_words);
        regcmd_words += align_up(jr.regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
    }
    let mut regcmd_buf = dev.alloc(regcmd_words.max(16) * 8, data_flags)?;
    let mut tasks_buf = dev.alloc(n * std::mem::size_of::<RknpuTask>(), task_flags)?;
    let mut words = vec![0u64; regcmd_words];
    let tsize = std::mem::size_of::<RknpuTask>();
    let enable = e(T_PC, PC_OPERATION_ENABLE, (6 << 1) | 1);
    let is_seg_end = |ji: usize| -> bool {
        if !multicore {
            ji + 1 == n
        } else {
            segs.iter().any(|&(st, cnt)| cnt > 0 && ji + 1 == st + cnt)
        }
    };
    for (ji, jr) in job_regs.iter().enumerate() {
        let base = bases[ji];
        let regs = &jr.regs;
        words[base..base + regs.len()].copy_from_slice(regs);
        let tail: [u64; 4] = if !is_seg_end(ji) {
            let next_off = bases[ji + 1];
            let next_addr = regcmd_buf.dma_addr() + (next_off * 8) as u64;
            let next_len = job_regs[ji + 1].regs.len();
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
            regcmd_addr: regcmd_buf.dma_addr() + (base * 8) as u64,
            ..Default::default()
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&task as *const RknpuTask) as *const u8,
                tsize,
            )
        };
        tasks_buf.as_mut_slice()[ji * tsize..ji * tsize + bytes.len()].copy_from_slice(bytes);
    }
    write_u64_slice(&mut regcmd_buf, &words);
    regcmd_buf.sync_to_device()?;
    tasks_buf.sync_to_device()?;
    super::ensure_family(dev, super::FAMILY_CNA)?;

    let mut subcore = [
        RknpuSubcoreTask::default(),
        RknpuSubcoreTask::default(),
        RknpuSubcoreTask::default(),
        RknpuSubcoreTask::default(),
        RknpuSubcoreTask::default(),
    ];
    let core_mask = if multicore {
        for ci in 0..3 {
            let (st, cnt) = segs[ci];
            subcore[2 + ci] = RknpuSubcoreTask {
                task_start: st as u32,
                task_number: cnt as u32,
            };
        }
        0x7u32
    } else {
        subcore[0] = RknpuSubcoreTask {
            task_start: 0,
            task_number: n as u32,
        };
        1u32
    };
    let mut submit = RknpuSubmit {
        flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK,
        timeout: 6000,
        task_start: 0,
        task_number: n as u32,
        task_counter: 0,
        priority: 0,
        task_obj_addr: tasks_buf.obj_addr(),
        iommu_domain_id: 0,
        reserved: 0,
        task_base_addr: 0,
        hw_elapse_time: 0,
        core_mask,
        fence_fd: -1,
        subcore_task: subcore,
    };
    dev.submit(&mut submit)?;

    out_buf.sync_from_device()?;
    let all_raw = out_buf.as_slice();
    let plane = out_h * out_w;
    let mut result = vec![0f32; s.out_c * plane];
    let w16_all: &[u16] = if hw_out_fp16 {
        unsafe { std::slice::from_raw_parts(all_raw.as_ptr() as *const u16, all_raw.len() / 2) }
    } else {
        &[]
    };
    let w32_all: &[u32] = if hw_out_fp16 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(all_raw.as_ptr() as *const u32, all_raw.len() / 4) }
    };
    for (ji, j) in jobs.iter().enumerate() {
        let cj = &chan_jobs[j.chan];
        let jr = &job_regs[ji];
        let base_bytes = jr.out_off / if hw_out_fp16 { 2 } else { 4 };
        let valid_c = cj.sub.out_c.min(s.out_c - cj.c0);
        let c2 = unpack_c2;
        for c in 0..valid_c {
            let c1_idx = c / c2;
            let lane = c % c2;
            let block_base = c1_idx * jr.ows * c2 + lane;
            for r in 0..j.m {
                let src_base = base_bytes + block_base + r * out_w * c2;
                let dst_base = (cj.c0 + c) * plane + (j.oy0 + r) * out_w;
                let dst = &mut result[dst_base..dst_base + out_w];
                if hw_out_fp16 {
                    for x in 0..out_w {
                        dst[x] += half::to_f32(w16_all[src_base + x * c2]);
                    }
                } else {
                    for x in 0..out_w {
                        dst[x] += f32::from_bits(w32_all[src_base + x * c2]);
                    }
                }
            }
        }
    }
    Ok(result)
}

/// Shape of the sub-convolution for one row tile of a channel block.
fn tile_sub_shape(s: &Conv2dShape, cj: &ChanJob, oy0: usize, m: usize) -> Conv2dShape {
    let iy_min = oy0 as isize * s.stride_h as isize - s.pad_top as isize;
    let iy_max = (oy0 + m - 1) as isize * s.stride_h as isize + s.kh as isize - 1
        - s.pad_top as isize;
    let rs = iy_min.max(0) as usize;
    let re = ((iy_max + 1).max(0) as usize).min(s.in_h);
    let h_sub = re - rs;
    let pad_sub_top =
        (s.pad_top as isize - oy0 as isize * s.stride_h as isize + rs as isize) as usize;
    let needed_bottom = (m as isize - 1) * s.stride_h as isize + s.kh as isize
        - pad_sub_top as isize - h_sub as isize;
    let pad_sub_bottom = needed_bottom.max(0) as usize;
    Conv2dShape {
        in_h: h_sub,
        pad_top: pad_sub_top,
        pad_bottom: pad_sub_bottom,
        ..cj.sub
    }
}

/// Pack the input slice for one tile: channel block `cj` rows [oy0, oy0+m),
/// directly into the NPU input layout (no intermediate padded buffers).
fn pack_tile_input(
    s: &Conv2dShape,
    input: &[u16],
    cj: &ChanJob,
    oy0: usize,
    m: usize,
) -> Vec<u16> {
    let sub = tile_sub_shape(s, cj, oy0, m);
    let p = conv_params(&sub);
    let ih_p = sub.padded_in_h();
    let iw_p = sub.padded_in_w();
    let dw = s.is_depthwise();
    let valid_dw_c = s.out_c.saturating_sub(cj.c0).min(32);
    let valid_c = if dw { valid_dw_c } else { sub.in_c };
    let src_c0 = if dw { cj.c0 } else { cj.ic0 };
    let y_base = oy0 as isize * s.stride_h as isize - s.pad_top as isize;
    let src_plane = s.in_h * s.in_w;
    if p.use_nhwc {
        let mut out = vec![0u16; ih_p * p.width_stride * sub.in_c];
        for h in 0..ih_p {
            let oy = y_base + h as isize;
            if oy < 0 || oy >= s.in_h as isize {
                continue;
            }
            for w in 0..iw_p.min(p.width_stride) {
                let ox = w as isize - s.pad_left as isize;
                if ox < 0 || ox >= s.in_w as isize {
                    continue;
                }
                let row = ((oy as usize) * s.in_w) + ox as usize;
                let dst = (h * p.width_stride + w) * sub.in_c;
                for c in 0..valid_c {
                    out[dst + c] = input[(src_c0 + c) * src_plane + row];
                }
            }
        }
        out
    } else {
        let aligned_c = align_up(sub.in_c, p.align_c);
        let c2 = p.input_pack_c2;
        let c1 = div_ceil(aligned_c, c2);
        let mut out = vec![0u16; c1 * ih_p * p.width_stride * c2];
        for c1i in 0..c1 {
            let cbase = c1i * c2;
            if cbase >= valid_c {
                break;
            }
            let lanes = (valid_c - cbase).min(c2);
            for h in 0..ih_p {
                let oy = y_base + h as isize;
                if oy < 0 || oy >= s.in_h as isize {
                    continue;
                }
                for w in 0..iw_p.min(p.width_stride) {
                    let ox = w as isize - s.pad_left as isize;
                    if ox < 0 || ox >= s.in_w as isize {
                        continue;
                    }
                    let row = ((oy as usize) * s.in_w) + ox as usize;
                    let dst_base = ((c1i * ih_p + h) * p.width_stride + w) * c2;
                    for l in 0..lanes {
                        out[dst_base + l] =
                            input[(src_c0 + cbase + l) * src_plane + row];
                    }
                }
            }
        }
        out
    }
}

/// Register program for one tile job.
fn make_tile_regs(
    s: &Conv2dShape,
    cj: &ChanJob,
    oy0: usize,
    m: usize,
    in_dma: u64,
    wt_dma: u64,
    out_dma: u64,
    hw_out_fp16: bool,
) -> Vec<u64> {
    let sub = tile_sub_shape(s, cj, oy0, m);
    make_conv2d_regs(&sub, in_dma, wt_dma, out_dma, hw_out_fp16)
}
/// Raw NPU output surface of a conv2d call (before channel/atom unpacking).
fn tile_out_rows(s: &Conv2dShape) -> usize {
    tile_out_rows_for(s, None)
}

fn tile_out_rows_for(s: &Conv2dShape, oc_tile_override: Option<usize>) -> usize {
    let p = conv_params(s);
    let out_h = p.out_h;
    let out_w = p.out_w;
    // Depthwise tasks process at most 32 channels at a time, so the CBUF row
    // budget is based on 32 channels (not the full in_c).
    let aligned = if s.is_depthwise() {
        32
    } else {
        align_up(s.in_c, p.align_c)
    };
    let row_bytes = p.width_stride * aligned * FP16_BYTES;
    // Account for the weight stream banks for one oc-tile (16 channels dense,
    // all channels depthwise) before sizing the feature row budget.
    let oc_tile = if s.is_depthwise() {
        s.out_c
    } else {
        oc_tile_override.unwrap_or_else(|| 16.min(s.out_c.max(1)))
    };
    let in_per_oc = if s.is_depthwise() { s.kh * s.kw } else { s.in_c * s.kh * s.kw };
    let weight_banks = div_ceil(oc_tile * in_per_oc * FP16_BYTES, CBUF_BANK_SIZE);
    let avail_banks = 11usize.saturating_sub(weight_banks).max(1);
    // CBUF: at most 11 banks total for features + weights; padded input tile
    // height = (rows-1)*stride + kh.
    let mut max_in_h = (avail_banks * CBUF_BANK_SIZE / row_bytes.max(1)).max(s.kh);
    // CNA_CBUF_CON1 DATA_ENTRIES is a 14-bit field: for the small-channel
    // (align < 16) feature layout the entry count scales with the tile height.
    if aligned < 16 {
        let row_entries = 1.max(div_ceil(p.width_stride * aligned, 2 * FP16_ATOM_ELEMENTS));
        let in_h_cap = 16383 / (4 * row_entries).max(1);
        max_in_h = max_in_h.min(in_h_cap.max(s.kh));
    }
    let mut max_rows = ((max_in_h.saturating_sub(s.kh)) / s.stride_h.max(1) + 1).max(1);
    if p.use_nhwc {
        // NHWC spatial path: FEATURE_GRAINS = input tile height, bounded by
        // the 11 data banks (same budget RKNN's compiler uses).
        let grain_budget = match s.in_c {
            // 3-channel NHWC tiles hang above 8 output rows (empirical)
            3 => 17,
            _ => (11 * CBUF_BANK_SIZE / row_bytes.max(1)).min(49).max(s.kh),
        };
        let r = ((grain_budget.saturating_sub(s.kh)) / s.stride_h.max(1) + 1).max(1);
        max_rows = max_rows.min(r);
    }
    if p.is_depthwise {
        // dw feature_grains = h_sub + kh (data_bank fixed 11 banks); keep the
        // whole window within 11 data banks.
        let limit = (11 * CBUF_BANK_SIZE / row_bytes.max(1)).max(s.kh * 2);
        let dw_cap = (limit.saturating_sub(2 * s.kh)) / s.stride_h.max(1) + 1;
        max_rows = max_rows.min(dw_cap.max(1));
    }
    // bound the output surface atoms per task (64 rows / 8192 atoms)
    max_rows = max_rows.min((8192 / out_w.max(1)).max(1));
    if let Ok(v) = std::env::var("RSRCNN_MAX_ROWS")
        && let Ok(v) = v.parse::<usize>() {
            max_rows = v.max(1);
        }
    max_rows = max_rows.clamp(1, 64);
    if out_h <= max_rows {
        out_h
    } else {
        max_rows
    }
}

pub static FILL_LOOP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FILL_SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SUBMIT_SYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FILL_NCHW_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn reset_conv_stats() {
    FILL_LOOP_NS.store(0, std::sync::atomic::Ordering::Relaxed);
    FILL_SYNC_NS.store(0, std::sync::atomic::Ordering::Relaxed);
    SUBMIT_SYNC_NS.store(0, std::sync::atomic::Ordering::Relaxed);
    FILL_NCHW_NS.store(0, std::sync::atomic::Ordering::Relaxed);
}
pub fn conv_stats() -> (u64, u64, u64, u64) {
    (FILL_LOOP_NS.load(std::sync::atomic::Ordering::Relaxed),
     FILL_SYNC_NS.load(std::sync::atomic::Ordering::Relaxed),
     SUBMIT_SYNC_NS.load(std::sync::atomic::Ordering::Relaxed),
     FILL_NCHW_NS.load(std::sync::atomic::Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// Prepared convolution: persistent buffers + prepacked weights + prebuilt
// PC-chained register program, used by the fast graph executor.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SliceGeom {
    pub off: usize,
    pub len: usize,
    pub src_c0: usize,
    pub ih_p: usize,
    pub width_stride: usize,
    pub c2: usize,
    pub c1: usize,
    pub use_nhwc: bool,
    pub y_base: isize,
    pub pad_left: isize,
    pub in_w: usize,
}

/// A conv layer prepared for repeated execution with persistent buffers.
pub struct ConvModel {
    pub shape: Conv2dShape,
    pub hw_out_fp16: bool,
    pub out_c2: usize,
    pub out_c1: usize,
    pub out_ws: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub out_c: usize,
    pub in_c: usize,
    pub in_h: usize,
    pub in_w: usize,
    slices: Vec<SliceGeom>,
    in_buf: Buffer,
    out_buf: Buffer,
    weight_buf: Buffer,
    regcmd: Buffer,
    tasks: Buffer,
    task_regs: Vec<Vec<u64>>,
    task_c0: Vec<usize>,
    pc_enable: u32,
    bias_buf: Option<Buffer>,
    n_tasks: usize,
    multicore: bool,
    segs: [(usize, usize); 3],
    cacheable: bool,
}

fn clamp_f16(v: u16, clamp: Option<(f32, f32)>) -> u16 {
    match clamp {
        None => v,
        Some((lo, hi)) => {
            let x = half::to_f32(v);
            let y = if x < lo {
                lo
            } else if x > hi {
                hi
            } else {
                x
            };
            half::from_f32(y)
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn epilogue_u16_8h(
    src: *const u16,
    dst: *mut u16,
    b_lo: [f32; 4],
    b_hi: [f32; 4],
    lo: f32,
    hi: f32,
    am1: f32,
) {
    unsafe {

    use std::arch::aarch64::{float32x4_t, uint64x2_t};
    let raw = std::ptr::read_unaligned(src as *const uint64x2_t);
    let blo: float32x4_t = std::mem::transmute(b_lo);
    let bhi: float32x4_t = std::mem::transmute(b_hi);
    let vlo: float32x4_t = std::mem::transmute([lo; 4]);
    let vhi: float32x4_t = std::mem::transmute([hi; 4]);
    let vzero: float32x4_t = std::mem::transmute([0.0f32; 4]);
    let vam1: float32x4_t = std::mem::transmute([am1; 4]);
    let out: uint64x2_t;
    std::arch::asm!(
        "fcvtl {x0:v}.4s, {r:v}.4h",
        "fcvtl2 {x1:v}.4s, {r:v}.8h",
        "fadd {x0:v}.4s, {x0:v}.4s, {blo:v}.4s",
        "fadd {x1:v}.4s, {x1:v}.4s, {bhi:v}.4s",
        "fmax {x0:v}.4s, {x0:v}.4s, {vlo:v}.4s",
        "fmin {x0:v}.4s, {x0:v}.4s, {vhi:v}.4s",
        "fmax {x1:v}.4s, {x1:v}.4s, {vlo:v}.4s",
        "fmin {x1:v}.4s, {x1:v}.4s, {vhi:v}.4s",
        "fmin {m0:v}.4s, {x0:v}.4s, {vzero:v}.4s",
        "fmin {m1:v}.4s, {x1:v}.4s, {vzero:v}.4s",
        "fmla {x0:v}.4s, {m0:v}.4s, {vam1:v}.4s",
        "fmla {x1:v}.4s, {m1:v}.4s, {vam1:v}.4s",
        "fcvtn {o:v}.4h, {x0:v}.4s",
        "fcvtn2 {o:v}.8h, {x1:v}.4s",
        r = in(vreg) raw,
        blo = in(vreg) blo,
        bhi = in(vreg) bhi,
        vlo = in(vreg) vlo,
        vhi = in(vreg) vhi,
        vzero = in(vreg) vzero,
        vam1 = in(vreg) vam1,
        x0 = out(vreg) _,
        x1 = out(vreg) _,
        m0 = out(vreg) _,
        m1 = out(vreg) _,
        o = out(vreg) out,
    );
    std::ptr::write_unaligned(dst as *mut uint64x2_t, out);
    }
}

/// Apply `x = max(x,0) + min(x,0)*alpha` in fp16 to `rows` strided rows of
/// 8-lane atoms. Processes 32 lanes per iteration (four independent vector
/// chains) so the fp16 ALU latency is hidden on large native-chain copies.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn epilogue_u16_leaky_rows(
    src: *const u16,
    dst: *mut u16,
    rows: usize,
    words: usize,
    src_stride: usize,
    dst_stride: usize,
    alpha: f32,
) {
    unsafe {
        use std::arch::aarch64::uint64x2_t;
        let ah = half::from_f32(alpha);
        let av: uint64x2_t = std::mem::transmute([ah; 8]);
        let zv: uint64x2_t = std::mem::transmute([0u16; 8]);
        for r in 0..rows {
            let sp = src.add(r * src_stride);
            let dp = dst.add(r * dst_stride);
            let mut i = 0usize;
            while i + 32 <= words {
                let x0 = std::ptr::read_unaligned(sp.add(i) as *const uint64x2_t);
                let x1 = std::ptr::read_unaligned(sp.add(i + 8) as *const uint64x2_t);
                let x2 = std::ptr::read_unaligned(sp.add(i + 16) as *const uint64x2_t);
                let x3 = std::ptr::read_unaligned(sp.add(i + 24) as *const uint64x2_t);
                let o0: uint64x2_t;
                let o1: uint64x2_t;
                let o2: uint64x2_t;
                let o3: uint64x2_t;
                std::arch::asm!(
                    ".arch_extension fp16",
                    "fmax {p0:v}.8h, {x0:v}.8h, {z:v}.8h",
                    "fmin {m0:v}.8h, {x0:v}.8h, {z:v}.8h",
                    "fmul {m0:v}.8h, {m0:v}.8h, {a:v}.8h",
                    "fadd {x0:v}.8h, {p0:v}.8h, {m0:v}.8h",
                    "fmax {p1:v}.8h, {x1:v}.8h, {z:v}.8h",
                    "fmin {m1:v}.8h, {x1:v}.8h, {z:v}.8h",
                    "fmul {m1:v}.8h, {m1:v}.8h, {a:v}.8h",
                    "fadd {x1:v}.8h, {p1:v}.8h, {m1:v}.8h",
                    "fmax {p2:v}.8h, {x2:v}.8h, {z:v}.8h",
                    "fmin {m2:v}.8h, {x2:v}.8h, {z:v}.8h",
                    "fmul {m2:v}.8h, {m2:v}.8h, {a:v}.8h",
                    "fadd {x2:v}.8h, {p2:v}.8h, {m2:v}.8h",
                    "fmax {p3:v}.8h, {x3:v}.8h, {z:v}.8h",
                    "fmin {m3:v}.8h, {x3:v}.8h, {z:v}.8h",
                    "fmul {m3:v}.8h, {m3:v}.8h, {a:v}.8h",
                    "fadd {x3:v}.8h, {p3:v}.8h, {m3:v}.8h",
                    x0 = inout(vreg) x0 => o0,
                    x1 = inout(vreg) x1 => o1,
                    x2 = inout(vreg) x2 => o2,
                    x3 = inout(vreg) x3 => o3,
                    a = in(vreg) av,
                    z = in(vreg) zv,
                    p0 = out(vreg) _,
                    m0 = out(vreg) _,
                    p1 = out(vreg) _,
                    m1 = out(vreg) _,
                    p2 = out(vreg) _,
                    m2 = out(vreg) _,
                    p3 = out(vreg) _,
                    m3 = out(vreg) _,
                );
                std::ptr::write_unaligned(dp.add(i) as *mut uint64x2_t, o0);
                std::ptr::write_unaligned(dp.add(i + 8) as *mut uint64x2_t, o1);
                std::ptr::write_unaligned(dp.add(i + 16) as *mut uint64x2_t, o2);
                std::ptr::write_unaligned(dp.add(i + 24) as *mut uint64x2_t, o3);
                i += 32;
            }
            while i + 8 <= words {
                let x = std::ptr::read_unaligned(sp.add(i) as *const uint64x2_t);
                let o: uint64x2_t;
                std::arch::asm!(
                    ".arch_extension fp16",
                    "fmax {p:v}.8h, {x:v}.8h, {z:v}.8h",
                    "fmin {m:v}.8h, {x:v}.8h, {z:v}.8h",
                    "fmul {m:v}.8h, {m:v}.8h, {a:v}.8h",
                    "fadd {x:v}.8h, {p:v}.8h, {m:v}.8h",
                    x = inout(vreg) x => o,
                    a = in(vreg) av,
                    z = in(vreg) zv,
                    p = out(vreg) _,
                    m = out(vreg) _,
                );
                std::ptr::write_unaligned(dp.add(i) as *mut uint64x2_t, o);
                i += 8;
            }
            while i < words {
                let v = half::to_f32(*sp.add(i));
                *dp.add(i) = half::from_f32(if v < 0.0 { v * alpha } else { v });
                i += 1;
            }
        }
    }
}

/// Apply `f16(bias) + clamp` to `rows` strided rows of 8-lane atoms in fp16
/// vector arithmetic (4x unrolled).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn epilogue_u16_clamp_rows(
    src: *const u16,
    dst: *mut u16,
    rows: usize,
    words: usize,
    src_stride: usize,
    dst_stride: usize,
    bias_h: [u16; 8],
    lo_h: u16,
    hi_h: u16,
) {
    unsafe {
        use std::arch::aarch64::uint64x2_t;
        let bv: uint64x2_t = std::mem::transmute(bias_h);
        let lv: uint64x2_t = std::mem::transmute([lo_h; 8]);
        let hv: uint64x2_t = std::mem::transmute([hi_h; 8]);
        for r in 0..rows {
            let sp = src.add(r * src_stride);
            let dp = dst.add(r * dst_stride);
            let mut i = 0usize;
            while i + 32 <= words {
                let x0 = std::ptr::read_unaligned(sp.add(i) as *const uint64x2_t);
                let x1 = std::ptr::read_unaligned(sp.add(i + 8) as *const uint64x2_t);
                let x2 = std::ptr::read_unaligned(sp.add(i + 16) as *const uint64x2_t);
                let x3 = std::ptr::read_unaligned(sp.add(i + 24) as *const uint64x2_t);
                let o0: uint64x2_t;
                let o1: uint64x2_t;
                let o2: uint64x2_t;
                let o3: uint64x2_t;
                std::arch::asm!(
                    ".arch_extension fp16",
                    "fadd {x0:v}.8h, {x0:v}.8h, {b:v}.8h",
                    "fmax {x0:v}.8h, {x0:v}.8h, {lo:v}.8h",
                    "fmin {x0:v}.8h, {x0:v}.8h, {hi:v}.8h",
                    "fadd {x1:v}.8h, {x1:v}.8h, {b:v}.8h",
                    "fmax {x1:v}.8h, {x1:v}.8h, {lo:v}.8h",
                    "fmin {x1:v}.8h, {x1:v}.8h, {hi:v}.8h",
                    "fadd {x2:v}.8h, {x2:v}.8h, {b:v}.8h",
                    "fmax {x2:v}.8h, {x2:v}.8h, {lo:v}.8h",
                    "fmin {x2:v}.8h, {x2:v}.8h, {hi:v}.8h",
                    "fadd {x3:v}.8h, {x3:v}.8h, {b:v}.8h",
                    "fmax {x3:v}.8h, {x3:v}.8h, {lo:v}.8h",
                    "fmin {x3:v}.8h, {x3:v}.8h, {hi:v}.8h",
                    x0 = inout(vreg) x0 => o0,
                    x1 = inout(vreg) x1 => o1,
                    x2 = inout(vreg) x2 => o2,
                    x3 = inout(vreg) x3 => o3,
                    b = in(vreg) bv,
                    lo = in(vreg) lv,
                    hi = in(vreg) hv,
                );
                std::ptr::write_unaligned(dp.add(i) as *mut uint64x2_t, o0);
                std::ptr::write_unaligned(dp.add(i + 8) as *mut uint64x2_t, o1);
                std::ptr::write_unaligned(dp.add(i + 16) as *mut uint64x2_t, o2);
                std::ptr::write_unaligned(dp.add(i + 24) as *mut uint64x2_t, o3);
                i += 32;
            }
            while i + 8 <= words {
                let x = std::ptr::read_unaligned(sp.add(i) as *const uint64x2_t);
                let o: uint64x2_t;
                std::arch::asm!(
                    ".arch_extension fp16",
                    "fadd {x:v}.8h, {x:v}.8h, {b:v}.8h",
                    "fmax {x:v}.8h, {x:v}.8h, {lo:v}.8h",
                    "fmin {x:v}.8h, {x:v}.8h, {hi:v}.8h",
                    x = inout(vreg) x => o,
                    b = in(vreg) bv,
                    lo = in(vreg) lv,
                    hi = in(vreg) hv,
                );
                std::ptr::write_unaligned(dp.add(i) as *mut uint64x2_t, o);
                i += 8;
            }
            let lo_f = half::to_f32(lo_h);
            let hi_f = half::to_f32(hi_h);
            while i < words {
                let lane = i & 7;
                let v = half::to_f32(*sp.add(i)) + half::to_f32(bias_h[lane]);
                *dp.add(i) = half::from_f32(v.clamp(lo_f, hi_f));
                i += 1;
            }
        }
    }
}

fn epilogue_u16_slice(
    src: &[u16],
    dst: &mut [u16],
    base_c: usize,
    bias: Option<&[f32]>,
    clamp: Option<(f32, f32)>,
    leaky: Option<f32>,
) {
    let n = src.len();
    if bias.is_none() && clamp.is_none()
        && let Some(alpha) = leaky {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                epilogue_u16_leaky_rows(
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    1,
                    n,
                    n,
                    n,
                    alpha,
                );
                return;
            }
        }
    let lo = clamp.map(|c| c.0).unwrap_or(f32::NEG_INFINITY);
    let hi = clamp.map(|c| c.1).unwrap_or(f32::INFINITY);
    let am1 = leaky.map(|a| a - 1.0).unwrap_or(0.0);
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        let mut b_lo = [0f32; 4];
        let mut b_hi = [0f32; 4];
        if let Some(b) = bias {
            for l in 0..4 {
                if base_c + l < b.len() {
                    b_lo[l] = b[base_c + l];
                }
                if base_c + 4 + l < b.len() {
                    b_hi[l] = b[base_c + 4 + l];
                }
            }
        }
        while i + 8 <= n {
            unsafe {
                epilogue_u16_8h(
                    src.as_ptr().add(i),
                    dst.as_mut_ptr().add(i),
                    b_lo,
                    b_hi,
                    lo,
                    hi,
                    am1,
                );
            }
            i += 8;
        }
    }
    while i < n {
        let lane = i & 7;
        let mut v = half::to_f32(src[i]);
        if let Some(b) = bias {
            let c = base_c + lane;
            if c < b.len() {
                v += b[c];
            }
        }
        if v < 0.0 {
            v += (am1) * v;
        }
        v = v.max(lo).min(hi);
        dst[i] = half::from_f32(v);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
/// f16 vector epilogue: add per-lane fp16 bias, clamp to [lo, hi] (fp16 bits).
unsafe fn epilogue_u16_row_h(src: &[u16], dst: &mut [u16], bias_h: [u16; 8], lo_h: u16, hi_h: u16) {
    unsafe {
    use std::arch::aarch64::uint64x2_t;
    let bvec: uint64x2_t = std::mem::transmute(bias_h);
    let lvec: uint64x2_t = std::mem::transmute([lo_h; 8]);
    let hvec: uint64x2_t = std::mem::transmute([hi_h; 8]);
    let n = src.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let raw = std::ptr::read_unaligned(src.as_ptr().add(i) as *const uint64x2_t);
        let out: uint64x2_t;
        std::arch::asm!(
            ".arch_extension fp16",
            "fadd {x:v}.8h, {x:v}.8h, {b:v}.8h",
            "fmax {x:v}.8h, {x:v}.8h, {lo:v}.8h",
            "fmin {x:v}.8h, {x:v}.8h, {hi:v}.8h",
            x = inout(vreg) raw => out,
            b = in(vreg) bvec,
            lo = in(vreg) lvec,
            hi = in(vreg) hvec,
        );
        std::ptr::write_unaligned(dst.as_mut_ptr().add(i) as *mut uint64x2_t, out);
        i += 8;
    }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_f32_row_f16(dst: *mut u16, src: *const f32, w: usize) {
    unsafe {
        use std::arch::aarch64::*;
        let mut x = 0usize;
        while x + 8 <= w {
            let v0 = vld1q_f32(src.add(x));
            let v1 = vld1q_f32(src.add(x + 4));
            let h = vcvt_high_f16_f32(vcvt_f16_f32(v0), v1);
            vst1q_u16(dst.add(x), vreinterpretq_u16_f16(h));
            x += 8;
        }
        while x + 4 <= w {
            let v0 = vld1q_f32(src.add(x));
            let h = vcvt_f16_f32(v0);
            vst1_u16(dst.add(x), vreinterpret_u16_f16(h));
            x += 4;
        }
        while x < w {
            *dst.add(x) = half::from_f32(*src.add(x));
            x += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_f32x2_row_f16(
    dst: *mut u16,
    c0: *const f32,
    c1: *const f32,
    w: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let mut x = 0usize;
        while x + 4 <= w {
            let a = vld1q_f32(c0.add(x));
            let b = vld1q_f32(c1.add(x));
            let lo = vzip1q_f32(a, b);
            let hi = vzip2q_f32(a, b);
            vst1_u16(
                dst.add(2 * x),
                vreinterpret_u16_f16(vcvt_f16_f32(lo)),
            );
            vst1_u16(
                dst.add(2 * x + 4),
                vreinterpret_u16_f16(vcvt_f16_f32(hi)),
            );
            x += 4;
        }
        while x < w {
            *dst.add(2 * x) = half::from_f32(*c0.add(x));
            *dst.add(2 * x + 1) = half::from_f32(*c1.add(x));
            x += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_f32x4_row_f16(
    dst: *mut u16,
    c0: *const f32,
    c1: *const f32,
    c2: *const f32,
    c3: *const f32,
    w: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let mut x = 0usize;
        while x + 4 <= w {
            let v0 = vld1q_f32(c0.add(x));
            let v1 = vld1q_f32(c1.add(x));
            let v2 = vld1q_f32(c2.add(x));
            let v3 = vld1q_f32(c3.add(x));
            let (p0, p1, p2, p3) = transpose4x4_conv(v0, v1, v2, v3);
            let d = dst.add(4 * x);
            vst1_u16(d, vreinterpret_u16_f16(vcvt_f16_f32(p0)));
            vst1_u16(d.add(4), vreinterpret_u16_f16(vcvt_f16_f32(p1)));
            vst1_u16(d.add(8), vreinterpret_u16_f16(vcvt_f16_f32(p2)));
            vst1_u16(d.add(12), vreinterpret_u16_f16(vcvt_f16_f32(p3)));
            x += 4;
        }
        while x < w {
            let d = dst.add(4 * x);
            *d = half::from_f32(*c0.add(x));
            *d.add(1) = half::from_f32(*c1.add(x));
            *d.add(2) = half::from_f32(*c2.add(x));
            *d.add(3) = half::from_f32(*c3.add(x));
            x += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
/// Convert one row of NCHW fp32 RGB (3 planes) into interleaved fp16 pixels.
unsafe fn store_rgb_f16_row(dst: *mut u16, r: *const f32, g: *const f32, b: *const f32, w: usize) {
    unsafe {
    use std::arch::aarch64::float32x4_t;
    let mut x = 0usize;
    while x + 8 <= w {
        let r0 = std::ptr::read_unaligned(r.add(x) as *const float32x4_t);
        let r1 = std::ptr::read_unaligned(r.add(x + 4) as *const float32x4_t);
        let g0 = std::ptr::read_unaligned(g.add(x) as *const float32x4_t);
        let g1 = std::ptr::read_unaligned(g.add(x + 4) as *const float32x4_t);
        let b0 = std::ptr::read_unaligned(b.add(x) as *const float32x4_t);
        let b1 = std::ptr::read_unaligned(b.add(x + 4) as *const float32x4_t);
        std::arch::asm!(
            ".arch_extension fp16",
            "fcvtn v0.4h, {r0:v}.4s",
            "fcvtn2 v0.8h, {r1:v}.4s",
            "fcvtn v1.4h, {g0:v}.4s",
            "fcvtn2 v1.8h, {g1:v}.4s",
            "fcvtn v2.4h, {b0:v}.4s",
            "fcvtn2 v2.8h, {b1:v}.4s",
            "st3 {{v0.8h, v1.8h, v2.8h}}, [{d}]",
            r0 = in(vreg) r0,
            r1 = in(vreg) r1,
            g0 = in(vreg) g0,
            g1 = in(vreg) g1,
            b0 = in(vreg) b0,
            b1 = in(vreg) b1,
            d = in(reg) dst.add(x * 3),
            out("v0") _,
            out("v1") _,
            out("v2") _,
        );
        x += 8;
    }
    while x + 4 <= w {
        let rv = std::ptr::read_unaligned(r.add(x) as *const float32x4_t);
        let gv = std::ptr::read_unaligned(g.add(x) as *const float32x4_t);
        let bv = std::ptr::read_unaligned(b.add(x) as *const float32x4_t);
        std::arch::asm!(
            ".arch_extension fp16",
            "fcvtn v0.4h, {r:v}.4s",
            "fcvtn v1.4h, {g:v}.4s",
            "fcvtn v2.4h, {b:v}.4s",
            "st3 {{v0.4h, v1.4h, v2.4h}}, [{d}]",
            r = in(vreg) rv,
            g = in(vreg) gv,
            b = in(vreg) bv,
            d = in(reg) dst.add(x * 3),
            out("v0") _,
            out("v1") _,
            out("v2") _,
        );
        x += 4;
    }
    while x < w {
        let d = dst.add(x * 3);
        *d = half::from_f32(*r.add(x));
        *d.add(1) = half::from_f32(*g.add(x));
        *d.add(2) = half::from_f32(*b.add(x));
        x += 1;
    }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose4x4_conv(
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
unsafe fn load_f16x8_as_f32x2(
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f32x8_to_f16x8(src: *const f32, dst: *mut u16) {
    unsafe {
        std::arch::asm!(
            ".arch_extension fp16",
            "ldr q1, [{s}]",
            "ldr q2, [{s}, #16]",
            "fcvtn v0.4h, v1.4s",
            "fcvtn2 v0.8h, v2.4s",
            "str q0, [{d}]",
            s = in(reg) src,
            d = in(reg) dst,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16x8_to_f32x8(src: *const u16, dst: *mut f32) {
    unsafe {
        std::arch::asm!(
            ".arch_extension fp16",
            "ldr q0, [{s}]",
            "fcvtl v1.4s, v0.4h",
            "fcvtl2 v2.4s, v0.8h",
            "str q1, [{d}]",
            "str q2, [{d}, #16]",
            s = in(reg) src,
            d = in(reg) dst,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            options(nostack),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_f32x8_as_f16x8(src: *const f32, dst: *mut u16) {
    unsafe {
        use std::arch::aarch64::*;
        let v0 = vld1q_f32(src);
        let v1 = vld1q_f32(src.add(4));
        let h = vcvt_high_f16_f32(vcvt_f16_f32(v0), v1);
        vst1q_u16(dst, vreinterpretq_u16_f16(h));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose4_atoms_f16(
    base: *const u16,
) -> (
    [std::arch::aarch64::float32x4_t; 4],
    [std::arch::aarch64::float32x4_t; 4],
) {
    unsafe {
        let (l0, h0) = load_f16x8_as_f32x2(base);
        let (l1, h1) = load_f16x8_as_f32x2(base.add(8));
        let (l2, h2) = load_f16x8_as_f32x2(base.add(16));
        let (l3, h3) = load_f16x8_as_f32x2(base.add(24));
        let (a0, a1, a2, a3) = transpose4x4_conv(l0, l1, l2, l3);
        let (b0, b1, b2, b3) = transpose4x4_conv(h0, h1, h2, h3);
        ([a0, a1, a2, a3], [b0, b1, b2, b3])
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn shuffle2x2_tail_fp16(
    rawp: *const u16,
    out_ptr: *mut f32,
    out_c: usize,
    y: usize,
    x0: usize,
    out_w: usize,
    out_w2: usize,
    plane: usize,
    out_ws: usize,
) {
    unsafe {
        for x in x0..out_w {
            for tap in 0..4usize {
                let dy = tap >> 1;
                let dx = tap & 1;
                for oc in 0..out_c {
                    let v = tap * out_c + oc;
                    let c1 = v / 8;
                    let lane = v & 7;
                    let atom = (c1 * out_ws + y * out_w + x) * 8 + lane;
                    let val = half::to_f32(*rawp.add(atom));
                    *out_ptr.add(oc * plane + (2 * y + dy) * out_w2 + 2 * x + dx) = val;
                }
            }
        }
    }
}

/// Vectorized 2x2 pixel-shuffle readout for the common output-channel counts.
#[cfg(target_arch = "aarch64")]
unsafe fn shuffle2x2_fast_fp16(
    rawp: *const u16,
    out_ptr: *mut f32,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    out_ws: usize,
) -> bool {
    unsafe {
        use std::arch::aarch64::*;
        let out_w2 = out_w * 2;
        let plane = out_h * 2 * out_w2;
        if out_c > 0 && out_c % 8 == 0 {
            let tb = out_c / 8;
            for dy in 0..2usize {
                for j in 0..tb {
                    let be = (2 * dy) * tb + j;
                    let bo = (2 * dy + 1) * tb + j;
                    for y in 0..out_h {
                        let row_e = rawp.add((be * out_ws + y * out_w) * 8);
                        let row_o = rawp.add((bo * out_ws + y * out_w) * 8);
                        let ybase = (2 * y + dy) * out_w2;
                        let mut x = 0usize;
                        while x + 4 <= out_w {
                            let (el, eh) = transpose4_atoms_f16(row_e.add(x * 8));
                            let (ol, oh) = transpose4_atoms_f16(row_o.add(x * 8));
                            let ev = [el[0], el[1], el[2], el[3], eh[0], eh[1], eh[2], eh[3]];
                            let ov = [ol[0], ol[1], ol[2], ol[3], oh[0], oh[1], oh[2], oh[3]];
                            for l in 0..8usize {
                                let dst = out_ptr.add((j * 8 + l) * plane + ybase + 2 * x);
                                vst1q_f32(dst, vzip1q_f32(ev[l], ov[l]));
                                vst1q_f32(dst.add(4), vzip2q_f32(ev[l], ov[l]));
                            }
                            x += 4;
                        }
                        if x < out_w {
                            shuffle2x2_tail_fp16(
                                rawp, out_ptr, out_c, y, x, out_w, out_w2, plane, out_ws,
                            );
                        }
                    }
                }
            }
            return true;
        }
        if out_c == 4 {
            for dy in 0..2usize {
                let blk = dy;
                for y in 0..out_h {
                    let rowp = rawp.add((blk * out_ws + y * out_w) * 8);
                    let ybase = (2 * y + dy) * out_w2;
                    let mut x = 0usize;
                    while x + 4 <= out_w {
                        let (lo, hi) = transpose4_atoms_f16(rowp.add(x * 8));
                        for l in 0..4usize {
                            let dst = out_ptr.add(l * plane + ybase + 2 * x);
                            vst1q_f32(dst, vzip1q_f32(lo[l], hi[l]));
                            vst1q_f32(dst.add(4), vzip2q_f32(lo[l], hi[l]));
                        }
                        x += 4;
                    }
                    if x < out_w {
                        shuffle2x2_tail_fp16(
                            rawp, out_ptr, out_c, y, x, out_w, out_w2, plane, out_ws,
                        );
                    }
                }
            }
            return true;
        }
        if out_c == 1 {
            for y in 0..out_h {
                let rowp = rawp.add(y * out_w * 8);
                let mut x = 0usize;
                while x + 4 <= out_w {
                    let (lo, _hi) = transpose4_atoms_f16(rowp.add(x * 8));
                    let row0 = out_ptr.add((2 * y) * out_w2 + 2 * x);
                    let row1 = out_ptr.add((2 * y + 1) * out_w2 + 2 * x);
                    vst1q_f32(row0, vzip1q_f32(lo[0], lo[1]));
                    vst1q_f32(row0.add(4), vzip2q_f32(lo[0], lo[1]));
                    vst1q_f32(row1, vzip1q_f32(lo[2], lo[3]));
                    vst1q_f32(row1.add(4), vzip2q_f32(lo[2], lo[3]));
                    x += 4;
                }
                if x < out_w {
                    shuffle2x2_tail_fp16(
                        rawp, out_ptr, out_c, y, x, out_w, out_w2, plane, out_ws,
                    );
                }
            }
            return true;
        }
        if out_c == 2 {
            for y in 0..out_h {
                let rowp = rawp.add(y * out_w * 8);
                let mut x = 0usize;
                while x + 4 <= out_w {
                    let (lo, hi) = transpose4_atoms_f16(rowp.add(x * 8));
                    for oc in 0..2usize {
                        let dst0 = out_ptr.add(oc * plane + (2 * y) * out_w2 + 2 * x);
                        vst1q_f32(dst0, vzip1q_f32(lo[oc], lo[2 + oc]));
                        vst1q_f32(dst0.add(4), vzip2q_f32(lo[oc], lo[2 + oc]));
                        let dst1 = out_ptr.add(oc * plane + (2 * y + 1) * out_w2 + 2 * x);
                        vst1q_f32(dst1, vzip1q_f32(hi[oc], hi[2 + oc]));
                        vst1q_f32(dst1.add(4), vzip2q_f32(hi[oc], hi[2 + oc]));
                    }
                    x += 4;
                }
                if x < out_w {
                    shuffle2x2_tail_fp16(
                        rawp, out_ptr, out_c, y, x, out_w, out_w2, plane, out_ws,
                    );
                }
            }
            return true;
        }
        false
    }
}

impl ConvModel {
    /// Build the model: pack weights, allocate persistent buffers, build the
    /// register program and task descriptors.
    pub fn new(dev: &Device, s: Conv2dShape, weight: &[u16]) -> io::Result<ConvModel> {
        Self::new_fused(dev, s, weight, None, None)
    }

    /// Build a ConvModel whose DPU applies `bias` (f32, external BS ALU
    /// operand) and optionally a ReLU + RELUX clamp to `[0, relux_max]` in
    /// hardware. `bias` must have one value per output channel.
    pub fn new_fused(
        dev: &Device,
        s: Conv2dShape,
        weight: &[u16],
        bias: Option<&[f32]>,
        relux_max: Option<f32>,
    ) -> io::Result<ConvModel> {
        Self::new_fused_direct(dev, s, weight, bias, relux_max, None)
    }

    /// Like [`ConvModel::new_fused`], optionally reading the input directly
    /// from a producer conv's output buffer (no input copy).
    pub fn new_fused_direct(
        dev: &Device,
        s: Conv2dShape,
        weight: &[u16],
        bias: Option<&[f32]>,
        relux_max: Option<f32>,
        direct: Option<DirectInput>,
    ) -> io::Result<ConvModel> {
        Self::new_fused_direct_add(dev, s, weight, bias, relux_max, direct, None)
    }

    /// Like [`ConvModel::new_fused_direct`], optionally fusing a residual fp16
    /// add into the DPU EW stage (`add` points at the residual tensor's first
    /// output tile atom; see [`DpuAdd`]).
    pub fn new_fused_direct_add(
        dev: &Device,
        s: Conv2dShape,
        weight: &[u16],
        bias: Option<&[f32]>,
        relux_max: Option<f32>,
        direct: Option<DirectInput>,
        add: Option<DpuAdd>,
    ) -> io::Result<ConvModel> {
        if dev.is_rk356x() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "ConvModel: RK3588 persistent plan is unsupported on RK356x (use conv2d_f16)",
            ));
        }
        assert_eq!(weight.len(), s.weight_len());
        if s.stride_h > 7 || s.stride_w > 7 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "ConvModel: stride {}x{} exceeds CNA 3-bit stride field (max 7); use conv2d_f16 CPU fallback",
                    s.stride_h, s.stride_w
                ),
            ));
        }
        let pg = conv_params(&s);
        // Hardware padding (CNA_PAD_CON0) is used for direct-input spatial
        // convs: the input stays in the producer's unpadded layout.
        let hw_pad = direct.is_some()
            && (s.kh != 1
                || s.kw != 1
                || s.stride_h != 1
                || s.stride_w != 1
                || s.pad_top != 0
                || s.pad_left != 0
                || s.pad_bottom != 0
                || s.pad_right != 0);
        // Fast path always writes fp16 native output ([c1][ws][8]).
        let hw_out_fp16 = true;
        let out_c2 = if hw_out_fp16 {
            FP16_ATOM_ELEMENTS / FP16_BYTES
        } else {
            FP16_ATOM_ELEMENTS / FP32_BYTES
        };
        let elem_bytes = if hw_out_fp16 { FP16_BYTES } else { FP32_BYTES };
        let out_c1 = div_ceil(pg.out_channel_field + 1, out_c2);
        let out_ws = pg.out_width_stride;
        let out_h = pg.out_h;
        let out_w = pg.out_w;

        // Row tiles (balanced, no 1-row remainder).
        let max_rows = tile_out_rows(&s);
        let n_tiles = div_ceil(out_h, max_rows.max(1)).max(1);
        let base_m = out_h / n_tiles;
        let rem = out_h % n_tiles;
        let mut row_tiles: Vec<(usize, usize)> = Vec::new();
        let mut oy0 = 0usize;
        for ti in 0..n_tiles {
            let m = base_m + if ti < rem { 1 } else { 0 };
            if m == 0 {
                continue;
            }
            row_tiles.push((oy0, m));
            oy0 += m;
        }

        // Channel blocks and their packed weights.
        struct ChanBlock {
            sub: Conv2dShape,
            packed_weight: Vec<u16>,
            c0: usize,
        }
        let mut chans: Vec<ChanBlock> = Vec::new();
        let mut chosen_dense_rows: Option<usize> = None;
        if s.is_depthwise() {
            let w_per_oc = s.kh * s.kw;
            let mut c0 = 0usize;
            while c0 < s.out_c {
                let blk = 32.min(s.out_c - c0);
                let hw = blk.max(32);
                let sub = Conv2dShape {
                    in_c: hw,
                    out_c: hw,
                    groups: hw,
                    ..s
                };
                let mut sub_w = vec![0u16; hw * w_per_oc];
                for i in 0..blk {
                    let src = (c0 + i) * w_per_oc;
                    sub_w[i * w_per_oc..(i + 1) * w_per_oc]
                        .copy_from_slice(&weight[src..src + w_per_oc]);
                }
                let sp = conv_params(&sub);
                let packed = pack_weights(&sub, &sp, &sub_w);
                chans.push(ChanBlock {
                    sub,
                    packed_weight: packed,
                    c0,
                });
                c0 += blk;
            }
        } else {
            let w_per_oc = s.in_c * s.kh * s.kw;
            // 32 output channels per task when the weight stream fits the
            // free CBUF banks; the packed weight stream is already
            // 16-oc-block major. For NC1HWC2 inputs, evaluate feature banks
            // at the actual row-tiled window height instead of the full
            // input height (the old heuristic rejected 32-channel tasks for
            // most large spatial layers even though row tiling frees most
            // feature banks). NHWC keeps the original budget rule.
            let aligned_in_c = align_up(s.in_c, pg.align_c);
            let block32 = 32.min(s.out_c);
            let w32_bytes = block32 * s.kh * s.kw * aligned_in_c * FP16_BYTES;
            let weight_budget =
                (RK_CBUF_BANKS - est_data_bank(&s) as usize) * CBUF_BANK_SIZE;
            // Flat 1xW MatMul-shaped 1x1 convs benefit from much larger
            // output-channel blocks: every task re-reads the whole input
            // feature map from memory, so a wider weight block that still
            // fits the remaining CBUF banks cuts input traffic and task
            // count sharply.
            let flat_1x1 = s.groups == 1 && s.kh == 1 && s.kw == 1 && s.in_h == 1;
            let mut oc_block = if flat_1x1 {
                let per_oc_bytes = aligned_in_c * FP16_BYTES * s.kh * s.kw;
                let fit = (weight_budget / per_oc_bytes.max(1) / 16) * 16;
                let want: usize = std::env::var("RSRCNN_CONV_OC_BLOCK")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .filter(|&v: &usize| v >= 16)
                    .unwrap_or(256);
                want.min(fit.max(16)).max(16)
            } else if s.out_c > 16 && w32_bytes <= weight_budget {
                32
            } else {
                16
            };
            if !pg.use_nhwc && s.out_c > 16 && !flat_1x1 {
                let eval_candidate = |ocb: usize| -> Option<(usize, usize)> {
                    let tile_oc = ocb.min(s.out_c);
                    let taps = s.kh * s.kw;
                    let weight_banks =
                        div_ceil(tile_oc * s.in_c * taps * FP16_BYTES, CBUF_BANK_SIZE);
                    if weight_banks > 11 {
                        return None;
                    }
                    let mr = tile_out_rows_for(&s, Some(tile_oc)).min(out_h.max(1));
                    let window_h = (mr.saturating_sub(1)) * s.stride_h + s.kh;
                    let feature_banks = data_bank(
                        pg.width_stride,
                        window_h as u32,
                        aligned_in_c,
                        false,
                        pg.is_spatial,
                        false,
                    ) as usize;
                    if weight_banks + feature_banks > 11 {
                        return None;
                    }
                    let n_tiles = div_ceil(out_h, mr.max(1)).max(1);
                    let n_chunks = div_ceil(s.out_c, ocb);
                    Some((mr, n_tiles * n_chunks))
                };
                let e16 = eval_candidate(16);
                let e32 = eval_candidate(32);
                match (e16, e32) {
                    (Some((mr16, t16)), Some((mr32, t32))) => {
                        if t32 <= t16 {
                            oc_block = 32;
                            chosen_dense_rows = Some(mr32);
                        } else {
                            oc_block = 16;
                            chosen_dense_rows = Some(mr16);
                        }
                    }
                    (_, Some((mr32, _))) => {
                        oc_block = 32;
                        chosen_dense_rows = Some(mr32);
                    }
                    _ => {}
                }
            }
            let mut oc0 = 0usize;
            while oc0 < s.out_c {
                let oc_tile = oc_block.min(s.out_c - oc0);
                let sub = Conv2dShape {
                    out_c: oc_tile,
                    ..s
                };
                let sp = conv_params(&sub);
                let packed = pack_weights(
                    &sub,
                    &sp,
                    &weight[oc0 * w_per_oc..(oc0 + oc_tile) * w_per_oc],
                );
                chans.push(ChanBlock {
                    sub,
                    packed_weight: packed,
                    c0: oc0,
                });
                oc0 += oc_tile;
            }
        }

        if let Some(mr) = chosen_dense_rows {
            let n = div_ceil(out_h, mr.max(1)).max(1);
            row_tiles.clear();
            let base = out_h / n;
            let rem = out_h % n;
            let mut oy = 0usize;
            for ti in 0..n {
                let m = base + if ti < rem { 1 } else { 0 };
                if m == 0 {
                    continue;
                }
                row_tiles.push((oy, m));
                oy += m;
            }
        }

        // Use all 3 NPU cores for small dense convs that would otherwise have
        // only 1-2 tasks: split output rows so the task count reaches 3
        // (e.g. 96x56x56->24, 144x28x28->32, 384x14x14->64).
        if !s.is_depthwise() {
            let need = div_ceil(3, chans.len().max(1));
            // Keep >= 4 rows per tile: the CNA input layout groups rows in
            // 4-row stripes (dma_strides), which misbehaves for shorter tiles.
            if row_tiles.len() < need && need <= out_h / 4 {
                let n_tiles = need;
                row_tiles.clear();
                let base_m = out_h / n_tiles;
                let rem = out_h % n_tiles;
                let mut oy0 = 0usize;
                for ti in 0..n_tiles {
                    let m = base_m + if ti < rem { 1 } else { 0 };
                    row_tiles.push((oy0, m));
                    oy0 += m;
                }
            }
        }

        // Input slices. Non-NHWC, non-direct inputs use one full padded-grid
        // slice per channel group (shared across row tiles and dense output
        // blocks), so halo rows are packed once instead of duplicated for
        // every row tile; tasks point into their row window and override the
        // surface stride to the full plane height. NHWC inputs keep per-tile
        // slices because their row bytes are not 16-byte aligned (CNA
        // FEATURE_DATA_ADDR requires 16-byte alignment); direct inputs keep
        // per-row-tile slices with the producer-plane offset baked in.
        let per_tile_slices = direct.is_some() || pg.use_nhwc;
        let mut slices: Vec<SliceGeom> = Vec::new();
        let mut in_total = 0usize;
        if per_tile_slices {
            let mut push_tile = |ci: usize, oy0: usize, m: usize| {
                let cj = ChanJob {
                    sub: chans[ci].sub,
                    weight: Vec::new(),
                    c0: chans[ci].c0,
                    ic0: 0,
                };
                let sub = tile_sub_shape(&s, &cj, oy0, m);
                let sp = conv_params(&sub);
                let ih_p = sub.padded_in_h();
                let aligned = align_up(sub.in_c, sp.align_c);
                let c2 = sp.input_pack_c2;
                let c1 = div_ceil(aligned, c2);
                let len = if sp.use_nhwc {
                    ih_p * sp.width_stride * sub.in_c
                } else {
                    c1 * ih_p * sp.width_stride * c2
                };
                let src_c0 = if s.is_depthwise() { chans[ci].c0 } else { 0 };
                let off = match direct {
                    Some(d) => {
                        let iy_min = oy0 as isize * s.stride_h as isize
                            - s.pad_top as isize;
                        let rs = iy_min.max(0) as usize;
                        let c0_off = if s.is_depthwise() {
                            (chans[ci].c0 / 8) * d.plane_stride_atoms
                        } else {
                            0
                        };
                        (c0_off + rs * s.in_w) * 16
                    }
                    None => {
                        let o = in_total;
                        in_total += align_up(len * FP16_BYTES, 16);
                        o
                    }
                };
                slices.push(SliceGeom {
                    off,
                    len,
                    src_c0,
                    ih_p,
                    width_stride: sp.width_stride,
                    c2,
                    c1,
                    use_nhwc: sp.use_nhwc,
                    y_base: oy0 as isize * s.stride_h as isize - s.pad_top as isize,
                    pad_left: s.pad_left as isize,
                    in_w: s.in_w,
                });
            };
            if s.is_depthwise() {
                for ci in 0..chans.len() {
                    for &(oy0, m) in &row_tiles {
                        push_tile(ci, oy0, m);
                    }
                }
            } else {
                for &(oy0, m) in &row_tiles {
                    push_tile(0, oy0, m);
                }
            }
        } else {
            let n_slices = if s.is_depthwise() { chans.len() } else { 1 };
            for ci in 0..n_slices {
                let sub = chans[ci].sub;
                let sp = conv_params(&sub);
                let ih_p = sub.padded_in_h();
                let aligned = align_up(sub.in_c, sp.align_c);
                let c2 = sp.input_pack_c2;
                let c1 = div_ceil(aligned, c2);
                let len = c1 * ih_p * sp.width_stride * c2;
                slices.push(SliceGeom {
                    off: in_total,
                    len,
                    src_c0: if s.is_depthwise() { chans[ci].c0 } else { 0 },
                    ih_p,
                    width_stride: sp.width_stride,
                    c2,
                    c1,
                    use_nhwc: false,
                    y_base: -(s.pad_top as isize),
                    pad_left: s.pad_left as isize,
                    in_w: s.in_w,
                });
                in_total += align_up(len * FP16_BYTES, 16);
            }
        }

        // Build job list: (slice index, channel block index, oy0, m).
        #[derive(Clone, Copy)]
        struct JobDef {
            slice: usize,
            chan: usize,
            oy0: usize,
            m: usize,
        }
        let mut jobs: Vec<JobDef> = Vec::new();
        let n_rt = row_tiles.len();
        for ci in 0..chans.len() {
            for (ti, &(oy0, m)) in row_tiles.iter().enumerate() {
                let slice = if per_tile_slices {
                    if s.is_depthwise() {
                        ci * n_rt + ti
                    } else {
                        ti
                    }
                } else if s.is_depthwise() {
                    ci
                } else {
                    0
                };
                jobs.push(JobDef {
                    slice,
                    chan: ci,
                    oy0,
                    m,
                });
            }
        }
        let n_tasks = jobs.len();

        // Multi-core segmentation: assign tasks to the 3 cores by estimated
        // work (out_channels * rows) rather than by count, then reorder jobs
        // so each core's tasks are contiguous. Tasks within a conv are
        // independent (same input, disjoint outputs), so order is free.
        let multicore = n_tasks >= 3
            && std::env::var("RSRCNN_MULTICORE").as_deref() != Ok("0");
        let mut segs = [(0usize, 0usize); 3];
        if multicore {
            let work_of = |j: &JobDef| -> usize {
                let ci = j.chan;
                let ch = if s.is_depthwise() {
                    32.min(s.out_c - chans[ci].c0)
                } else {
                    chans[ci].sub.out_c
                };
                ch.max(1) * j.m.max(1)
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
            let old_jobs = jobs;
            let mut new_jobs = Vec::with_capacity(n_tasks);
            for c in 0..3 {
                let start = new_jobs.len();
                for (i, j) in old_jobs.iter().enumerate() {
                    if core_of[i] == c {
                        new_jobs.push(*j);
                    }
                }
                segs[c] = (start, new_jobs.len() - start);
            }
            jobs = new_jobs;
        } else {
            segs[0] = (0, n_tasks);
        }

        // Allocate persistent buffers.
        let cacheable = true;
        let data_flags = RKNPU_MEM_NON_CONTIGUOUS
            | if cacheable { RKNPU_MEM_CACHEABLE } else { 0 }
            | RKNPU_MEM_IOMMU;
        let task_flags = data_flags | RKNPU_MEM_KERNEL_MAPPING;
        let mut in_buf = dev.alloc(if direct.is_some() { 16 } else { in_total.max(16) }, data_flags)?;
        for b in in_buf.as_mut_slice().iter_mut() {
            *b = 0;
        }
        if cacheable {
            in_buf.sync_to_device()?;
        }

        // Two extra zeroed planes so a consumer needing 32-channel input
        // alignment (e.g. a 144-channel depthwise conv wanting 160 aligned
        // channels = 20 planes from an 18-plane 16-aligned producer) can read
        // the producer's buffer directly; weights for the pad channels are 0.
        let out_bytes = ((out_c1 + OUT_EXTRA_PLANES) * out_ws * out_c2 * elem_bytes).max(16);
        let mut out_buf = dev.alloc(out_bytes, data_flags)?;
        for b in out_buf.as_mut_slice().iter_mut() {
            *b = 0;
        }
        if cacheable {
            out_buf.sync_to_device()?;
        }

        let mut w_total = 0usize;
        let mut w_offs = Vec::with_capacity(chans.len());
        for cb in &chans {
            w_offs.push(w_total);
            w_total += align_up(cb.packed_weight.len() * FP16_BYTES, 16);
        }
        // Guard tail: CNA weight DMA can over-read past the requested weight
        // span (same issue that hung split GemmModel tasks at buffer end).
        const WEIGHT_GUARD_BYTES: usize = 65536;
        let mut weight_buf = dev.alloc(w_total.max(16) + WEIGHT_GUARD_BYTES, data_flags)?;
        for b in weight_buf.as_mut_slice().iter_mut() {
            *b = 0;
        }
        for (ci, cb) in chans.iter().enumerate() {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    cb.packed_weight.as_ptr() as *const u8,
                    cb.packed_weight.len() * FP16_BYTES,
                )
            };
            let dst = &mut weight_buf.as_mut_slice()[w_offs[ci]..w_offs[ci] + bytes.len()];
            dst.copy_from_slice(bytes);
        }
        if cacheable {
            weight_buf.sync_to_device()?;
        }

        // Optional DPU epilogue: bias buffer read by the DPU RDMA BRDMA.
        let mut bias_buf: Option<Buffer> = None;
        if let Some(b) = bias {
            let n_ch = pg.out_channel_field + 1;
            let mut buf = dev.alloc(n_ch * 4 + 4096, data_flags)?;
            for x in buf.as_mut_slice().iter_mut() {
                *x = 0;
            }
            {
                let raw = buf.as_mut_slice();
                for (i, v) in b.iter().enumerate().take(n_ch) {
                    raw[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            if cacheable {
                buf.sync_to_device()?;
            }
            bias_buf = Some(buf);
        }
        let epilogue = if bias.is_some() || relux_max.is_some() || add.is_some() {
            Some(DpuEpilogue {
                bias_dma: bias_buf.as_ref().map(|bb| bb.dma_addr()),
                relux_max,
                add,
            })
        } else {
            None
        };

        // Register programs and task descriptors.
        let mut regs_per_job: Vec<Vec<u64>> = Vec::with_capacity(n_tasks);
        let mut task_c0: Vec<usize> = Vec::with_capacity(n_tasks);
        for jd in &jobs {
            let cb = &chans[jd.chan];
            let cj = ChanJob {
                sub: cb.sub,
                weight: Vec::new(),
                c0: cb.c0,
                ic0: 0,
            };
            let sub = tile_sub_shape(&s, &cj, jd.oy0, jd.m);
            let sl = &slices[jd.slice];
            let c1_start = cb.c0 / out_c2;
            let out_dma = out_buf.dma_addr()
                + (c1_start * out_ws * out_c2 * elem_bytes) as u64
                + (jd.oy0 * out_w * out_c2 * elem_bytes) as u64;
            let job_epilogue = epilogue.map(|mut e| {
                if let Some(d) = e.bias_dma.as_mut() {
                    *d += (cb.c0 as u64) * 4;
                }
                if let Some(a) = e.add.as_mut() {
                    let plane = a.plane_stride_atoms as u64;
                    a.dma += ((cb.c0 / 8) as u64) * plane * 16
                        + (jd.oy0 as u64) * (out_w as u64) * 16;
                }
                e
            });
            let in_dma = match direct {
                Some(d) => d.dma + sl.off as u64,
                None if per_tile_slices => in_buf.dma_addr() + sl.off as u64,
                None => {
                    let row0 = jd.oy0 * s.stride_h;
                    in_buf.dma_addr()
                        + sl.off as u64
                        + (row0 * sl.width_stride * sl.c2 * FP16_BYTES) as u64
                }
            };
            let surf_override = match direct {
                Some(d) => Some(direct_surface_stride(d.plane_stride_atoms, s.in_w)),
                None if sl.use_nhwc => None,
                None => Some(packed_surface_stride(sl.ih_p, sl.width_stride, false)),
            };
            let regs = make_conv2d_regs_fused(
                &sub,
                in_dma,
                weight_buf.dma_addr() + w_offs[jd.chan] as u64,
                out_dma,
                hw_out_fp16,
                Some(out_ws),
                job_epilogue,
                surf_override,
                hw_pad,
            );
            regs_per_job.push(regs);
            task_c0.push(cb.c0);
        }
        let mut bases = Vec::with_capacity(n_tasks);
        let mut regcmd_words = 0usize;
        for regs in &regs_per_job {
            bases.push(regcmd_words);
            regcmd_words += align_up(regs.len() + PC_CHAIN_TAIL_QWORDS, 2);
        }
        // Each core's PC chain terminates at its segment end.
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
        // PC enable: 0x1d adds the DPU RDMA unit (needed for the bias operand);
        // clamp-only fusion keeps the normal 0x0d mask.
        let pc_enable = if bias.is_some() || add.is_some() { 0x1d } else { 0x0d };
        let enable = e(T_PC, PC_OPERATION_ENABLE, pc_enable);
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
                std::slice::from_raw_parts((&task as *const RknpuTask) as *const u8, tsize)
            };
            tasks.as_mut_slice()[ji * tsize..ji * tsize + bytes.len()].copy_from_slice(bytes);
        }
        write_u64_slice(&mut regcmd, &words);
        if cacheable {
            regcmd.sync_to_device()?;
            tasks.sync_to_device()?;
        }

        Ok(ConvModel {
            shape: s,
            hw_out_fp16,
            out_c2,
            out_c1,
            out_ws,
            out_h,
            out_w,
            out_c: s.out_c,
            in_c: s.in_c,
            in_h: s.in_h,
            in_w: s.in_w,
            slices,
            in_buf,
            out_buf,
            weight_buf,
            regcmd,
            tasks,
            task_regs: regs_per_job,
            task_c0,
            pc_enable,
            bias_buf,
            n_tasks,
            multicore,
            segs,
            cacheable,
        })
    }

    /// Submit the prebuilt job (after the input buffer is filled).
    pub fn submit(&self, dev: &Device) -> io::Result<()> {
        self.submit_with_sync(dev, true)
    }

    /// Submit this conv. `sync_out` controls whether the output buffer is
    /// cache-invalidated for CPU reads afterwards (skippable when the next
    /// consumer is another NPU task reading the buffer directly).
    /// Build a submit descriptor for this model (for normal and batched
    /// multi-phase submissions).
    pub fn make_submit(&self, block: bool) -> RknpuSubmit {
        let mut subcore = [
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
            RknpuSubcoreTask::default(),
        ];
        let core_mask = if self.multicore {
            // 3-core vendor ABI: subcore_task[2..5] for cores 0..2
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
        let mut flags = RKNPU_JOB_PC | RKNPU_JOB_BLOCK;
        if !block {
            flags = RKNPU_JOB_PC | RKNPU_JOB_NONBLOCK;
        }
        RknpuSubmit {
            flags,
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

    /// Invalidate CPU cache for the populated part of the output surface.
    pub fn sync_out_range(&self) -> io::Result<()> {
        if self.cacheable {
            let bytes = self.out_c1
                * self.out_ws
                * self.out_c2
                * if self.hw_out_fp16 { FP16_BYTES } else { FP32_BYTES };
            self.out_buf.sync_from_device_range(0, bytes)?;
        }
        Ok(())
    }

    /// Submit this conv. `sync_out` controls whether the output buffer is
    /// cache-invalidated for CPU reads afterwards (skippable when the next
    /// consumer is another NPU task reading the buffer directly).
    pub fn submit_with_sync(&self, dev: &Device, sync_out: bool) -> io::Result<()> {
        super::ensure_family(dev, super::FAMILY_CNA)?;
        let mut submit = self.make_submit(true);
        dev.submit(&mut submit)?;
        if sync_out && self.cacheable {
            let ts0 = std::time::Instant::now();
            self.sync_out_range()?;
            SUBMIT_SYNC_NS.fetch_add(
                ts0.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        Ok(())
    }

    /// Fill the input buffer from a full NCHW fp32 tensor (e.g. graph input).
    pub fn fill_from_nchw_f32(
        &mut self,
        src: &[f32],
        h: usize,
        w: usize,
        clamp: Option<(f32, f32)>,
    ) -> io::Result<()> {
        let t0 = std::time::Instant::now();
        let all = self.in_buf.as_mut_slice();
        let words: &mut [u16] =
            unsafe { std::slice::from_raw_parts_mut(all.as_mut_ptr() as *mut u16, all.len() / 2) };
        let plane = h * w;
        for sl in &self.slices {
            let dst = &mut words[sl.off / 2..sl.off / 2 + sl.len];
            let hh_start = (-sl.y_base).max(0) as usize;
            let hh_end = (h as isize - sl.y_base).clamp(0, sl.ih_p as isize) as usize;
            if hh_start >= hh_end {
                continue;
            }
            if sl.use_nhwc {
                let nc = self.in_c;
                let pad_l = sl.pad_left.max(0) as usize;
                for hh in hh_start..hh_end {
                    let oy = (sl.y_base + hh as isize) as usize;
                    let dst_row = &mut dst[hh * sl.width_stride * nc..];
                    if clamp.is_none() {
                        match nc {
                            3 => {
                                let r = &src[oy * w..oy * w + w];
                                let g = &src[plane + oy * w..plane + oy * w + w];
                                let b = &src[2 * plane + oy * w..2 * plane + oy * w + w];
                                let drow = &mut dst_row[pad_l * 3..(pad_l + w) * 3];
                                #[cfg(target_arch = "aarch64")]
                                unsafe {
                                    store_rgb_f16_row(
                                        drow.as_mut_ptr(),
                                        r.as_ptr(),
                                        g.as_ptr(),
                                        b.as_ptr(),
                                        w,
                                    );
                                }
                                #[cfg(not(target_arch = "aarch64"))]
                                for ox in 0..w {
                                    let d = ox * 3;
                                    drow[d] = half::from_f32(r[ox]);
                                    drow[d + 1] = half::from_f32(g[ox]);
                                    drow[d + 2] = half::from_f32(b[ox]);
                                }
                            }
                            1 => {
                                let drow = &mut dst_row[pad_l..pad_l + w];
                                #[cfg(target_arch = "aarch64")]
                                unsafe {
                                    store_f32_row_f16(
                                        drow.as_mut_ptr(),
                                        src.as_ptr().add(oy * w),
                                        w,
                                    );
                                }
                                #[cfg(not(target_arch = "aarch64"))]
                                for ox in 0..w {
                                    drow[ox] = half::from_f32(src[oy * w + ox]);
                                }
                            }
                            2 => {
                                let drow = &mut dst_row[pad_l * 2..(pad_l + w) * 2];
                                let c0 = &src[oy * w..oy * w + w];
                                let c1 = &src[plane + oy * w..plane + oy * w + w];
                                #[cfg(target_arch = "aarch64")]
                                unsafe {
                                    store_f32x2_row_f16(
                                        drow.as_mut_ptr(),
                                        c0.as_ptr(),
                                        c1.as_ptr(),
                                        w,
                                    );
                                }
                                #[cfg(not(target_arch = "aarch64"))]
                                for ox in 0..w {
                                    drow[ox * 2] = half::from_f32(c0[ox]);
                                    drow[ox * 2 + 1] = half::from_f32(c1[ox]);
                                }
                            }
                            4 => {
                                let drow = &mut dst_row[pad_l * 4..(pad_l + w) * 4];
                                let c0 = &src[oy * w..oy * w + w];
                                let c1 = &src[plane + oy * w..plane + oy * w + w];
                                let c2 = &src[2 * plane + oy * w..2 * plane + oy * w + w];
                                let c3 = &src[3 * plane + oy * w..3 * plane + oy * w + w];
                                #[cfg(target_arch = "aarch64")]
                                unsafe {
                                    store_f32x4_row_f16(
                                        drow.as_mut_ptr(),
                                        c0.as_ptr(),
                                        c1.as_ptr(),
                                        c2.as_ptr(),
                                        c3.as_ptr(),
                                        w,
                                    );
                                }
                                #[cfg(not(target_arch = "aarch64"))]
                                for ox in 0..w {
                                    let d = ox * 4;
                                    drow[d] = half::from_f32(c0[ox]);
                                    drow[d + 1] = half::from_f32(c1[ox]);
                                    drow[d + 2] = half::from_f32(c2[ox]);
                                    drow[d + 3] = half::from_f32(c3[ox]);
                                }
                            }
                            _ => {
                                for ox in 0..w {
                                    let d = (ox + pad_l) * nc;
                                    for c in 0..nc {
                                        dst_row[d + c] =
                                            half::from_f32(src[c * plane + oy * w + ox]);
                                    }
                                }
                            }
                        }
                    } else {
                        let (lo, hi) = clamp.unwrap();
                        for ox in 0..w {
                            let d = (ox + pad_l) * nc;
                            for c in 0..nc {
                                let v = src[c * plane + oy * w + ox].clamp(lo, hi);
                                dst_row[d + c] = half::from_f32(v);
                            }
                        }
                    }
                }
            } else {
                let c2 = sl.c2;
                let local_c_max = (self.in_c - sl.src_c0).min(sl.c1 * c2);
                let c1_local = local_c_max.div_ceil(c2.max(1));
                let pad_l = sl.pad_left.max(0) as usize;
                for c1i in 0..c1_local {
                    let cbase = c1i * c2;
                    let lanes = (local_c_max - cbase).min(c2);
                    let dst_c1 = sl.off / 2 + c1i * sl.ih_p * sl.width_stride * c2;
                    for hh in hh_start..hh_end {
                        let oy = (sl.y_base + hh as isize) as usize;
                        let mut ox = 0usize;
                        #[cfg(target_arch = "aarch64")]
                        if lanes == 8 && c2 == 8 && clamp.is_none() {
                            unsafe {
                                use std::arch::aarch64::*;
                                let row_src_base =
                                    (sl.src_c0 + cbase) * plane + oy * w;
                                // 8 pixels per iteration: halves loop overhead
                                // and gives the loads/conversions more latency
                                // hiding on large feature maps.
                                while ox + 8 <= w
                                    && ox + pad_l + 8 <= sl.width_stride
                                {
                                    let sp = src.as_ptr().add(row_src_base + ox);
                                    let c0 = vld1q_f32(sp);
                                    let c1v = vld1q_f32(sp.add(plane));
                                    let c2v = vld1q_f32(sp.add(2 * plane));
                                    let c3v = vld1q_f32(sp.add(3 * plane));
                                    let c4v = vld1q_f32(sp.add(4 * plane));
                                    let c5v = vld1q_f32(sp.add(5 * plane));
                                    let c6v = vld1q_f32(sp.add(6 * plane));
                                    let c7v = vld1q_f32(sp.add(7 * plane));
                                    let (l0, l1, l2, l3) =
                                        transpose4x4_conv(c0, c1v, c2v, c3v);
                                    let (h0, h1, h2, h3) =
                                        transpose4x4_conv(c4v, c5v, c6v, c7v);
                                    let ww = ox + pad_l;
                                    let dbase = dst_c1 + (hh * sl.width_stride + ww) * c2;
                                    let d = words.as_mut_ptr().add(dbase);
                                    vst1q_u16(
                                        d,
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l0),
                                            h0,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(8),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l1),
                                            h1,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(16),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l2),
                                            h2,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(24),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l3),
                                            h3,
                                        )),
                                    );
                                    let q = src.as_ptr().add(row_src_base + ox + 4);
                                    let d0 = vld1q_f32(q);
                                    let d1 = vld1q_f32(q.add(plane));
                                    let d2 = vld1q_f32(q.add(2 * plane));
                                    let d3 = vld1q_f32(q.add(3 * plane));
                                    let d4 = vld1q_f32(q.add(4 * plane));
                                    let d5 = vld1q_f32(q.add(5 * plane));
                                    let d6 = vld1q_f32(q.add(6 * plane));
                                    let d7 = vld1q_f32(q.add(7 * plane));
                                    let (l0, l1, l2, l3) =
                                        transpose4x4_conv(d0, d1, d2, d3);
                                    let (h0, h1, h2, h3) =
                                        transpose4x4_conv(d4, d5, d6, d7);
                                    vst1q_u16(
                                        d.add(32),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l0),
                                            h0,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(40),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l1),
                                            h1,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(48),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l2),
                                            h2,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(56),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l3),
                                            h3,
                                        )),
                                    );
                                    ox += 8;
                                }
                                while ox + 4 <= w && ox + pad_l + 4 <= sl.width_stride {
                                    let sp = src.as_ptr().add(row_src_base + ox);
                                    let c0 = vld1q_f32(sp);
                                    let c1v = vld1q_f32(sp.add(plane));
                                    let c2v = vld1q_f32(sp.add(2 * plane));
                                    let c3v = vld1q_f32(sp.add(3 * plane));
                                    let c4v = vld1q_f32(sp.add(4 * plane));
                                    let c5v = vld1q_f32(sp.add(5 * plane));
                                    let c6v = vld1q_f32(sp.add(6 * plane));
                                    let c7v = vld1q_f32(sp.add(7 * plane));
                                    let (l0, l1, l2, l3) =
                                        transpose4x4_conv(c0, c1v, c2v, c3v);
                                    let (h0, h1, h2, h3) =
                                        transpose4x4_conv(c4v, c5v, c6v, c7v);
                                    let ww = ox + pad_l;
                                    let dbase = dst_c1 + (hh * sl.width_stride + ww) * c2;
                                    let d = words.as_mut_ptr().add(dbase);
                                    vst1q_u16(
                                        d,
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l0),
                                            h0,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(8),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l1),
                                            h1,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(16),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l2),
                                            h2,
                                        )),
                                    );
                                    vst1q_u16(
                                        d.add(24),
                                        vreinterpretq_u16_f16(vcvt_high_f16_f32(
                                            vcvt_f16_f32(l3),
                                            h3,
                                        )),
                                    );
                                    ox += 4;
                                }
                            }
                        }
                        #[cfg(target_arch = "aarch64")]
                        if lanes == 4 && c2 == 8 && clamp.is_none() {
                            unsafe {
                                use std::arch::aarch64::*;
                                let row_src_base =
                                    (sl.src_c0 + cbase) * plane + oy * w;
                                while ox + 4 <= w
                                    && ox + pad_l + 4 <= sl.width_stride
                                {
                                    let sp = src.as_ptr().add(row_src_base + ox);
                                    let c0 = vld1q_f32(sp);
                                    let c1v = vld1q_f32(sp.add(plane));
                                    let c2v = vld1q_f32(sp.add(2 * plane));
                                    let c3v = vld1q_f32(sp.add(3 * plane));
                                    let (p0, p1, p2, p3) =
                                        transpose4x4_conv(c0, c1v, c2v, c3v);
                                    let ww = ox + pad_l;
                                    let d = words
                                        .as_mut_ptr()
                                        .add(dst_c1 + (hh * sl.width_stride + ww) * c2);
                                    vst1_u16(d, vreinterpret_u16_f16(vcvt_f16_f32(p0)));
                                    vst1_u16(
                                        d.add(8),
                                        vreinterpret_u16_f16(vcvt_f16_f32(p1)),
                                    );
                                    vst1_u16(
                                        d.add(16),
                                        vreinterpret_u16_f16(vcvt_f16_f32(p2)),
                                    );
                                    vst1_u16(
                                        d.add(24),
                                        vreinterpret_u16_f16(vcvt_f16_f32(p3)),
                                    );
                                    ox += 4;
                                }
                            }
                        }
                        while ox < w {
                            let ww = ox + pad_l;
                            if ww >= sl.width_stride {
                                ox += 1;
                                continue;
                            }
                            let didx = dst_c1 + (hh * sl.width_stride + ww) * c2;
                            for l in 0..lanes {
                                let mut v =
                                    src[(sl.src_c0 + cbase + l) * plane + oy * w + ox];
                                if let Some((lo, hi)) = clamp {
                                    v = v.clamp(lo, hi);
                                }
                                words[didx + l] = half::from_f32(v);
                            }
                            ox += 1;
                        }
                    }
                }
            }
        }
        if self.cacheable {
            self.in_buf.sync_to_device()?;
        }
        FILL_NCHW_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// Native fp16 atom-major output buffer of this conv (u16 view).
    pub fn out_native(&self) -> &[u16] {
        if !self.hw_out_fp16 {
            return &[];
        }
        let raw = self.out_buf.as_slice();
        unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2) }
    }

    /// Fill the input buffer from a previous conv's native fp16 output
    /// (layout `[c1][src_ws][8]`, rows at `y * src_w`). Optional per-channel
    /// bias (source channels), clamp, and LeakyReLU slope are applied while
    /// copying.
    pub fn fill_from_native(
        &mut self,
        src: &[u16],
        src_h: usize,
        src_w: usize,
        src_ws: usize,
        bias: Option<&[f32]>,
        clamp: Option<(f32, f32)>,
        leaky: Option<f32>,
    ) -> io::Result<()> {
        self.fill_from_native_core(src, src_h, src_w, src_ws, bias, clamp, leaky, None)
    }

    /// Like [`fill_from_native`](Self::fill_from_native), applying a fused
    /// affine HardSwish epilogue to each copied fp16 value.
    pub fn fill_from_native_hswish(
        &mut self,
        src: &[u16],
        src_h: usize,
        src_w: usize,
        src_ws: usize,
        p: HSwishAct,
    ) -> io::Result<()> {
        self.fill_from_native_core(src, src_h, src_w, src_ws, None, None, None, Some(p))
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_from_native_core(
        &mut self,
        src: &[u16],
        src_h: usize,
        src_w: usize,
        src_ws: usize,
        bias: Option<&[f32]>,
        clamp: Option<(f32, f32)>,
        leaky: Option<f32>,
        hswish: Option<HSwishAct>,
    ) -> io::Result<()> {
        let apply_hswish = |s: &[u16], d: &mut [u16], p: HSwishAct| {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                hswish_u16_slice(s, d, p);
            }
            #[cfg(not(target_arch = "aarch64"))]
            hswish_u16_slice(s, d, p);
        };
        if src_w != self.in_w || src_h != self.in_h {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "fill_from_native: source {}x{} != conv input {}x{}",
                    src_h, src_w, self.in_h, self.in_w
                ),
            ));
        }
        let tl0 = std::time::Instant::now();
        let actual_ws = src.len() / (src_ws.max(1) * 8).max(1);
        let src_c1 = if src_ws > 0 {
            src.len() / (src_ws * 8)
        } else {
            0
        };
        let _ = actual_ws;
        let all = self.in_buf.as_mut_slice();
        let words: &mut [u16] =
            unsafe { std::slice::from_raw_parts_mut(all.as_mut_ptr() as *mut u16, all.len() / 2) };
        for sl in &self.slices {
            if sl.use_nhwc || sl.c2 != 8 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "fill_from_native: unsupported input layout (nhwc / c2 != 8)",
                ));
            }
            let dst = &mut words[sl.off / 2..sl.off / 2 + sl.len];
            let src_block0 = sl.src_c0 / 8;
            let plain = bias.is_none() && clamp.is_none() && leaky.is_none() && hswish.is_none();
            // Valid row range of this slice in the source tensor.
            let hh_start = (-sl.y_base).max(0) as usize;
            let hh_end = (src_h as isize - sl.y_base).clamp(0, sl.ih_p as isize) as usize;
            if hh_start >= hh_end {
                continue;
            }
            let rows = hh_end - hh_start;
            let oy0 = (sl.y_base + hh_start as isize) as usize;
            let pad_l = sl.pad_left.max(0) as usize;
            let colpad = sl.pad_left != 0 || sl.width_stride != src_w;
            let valid_w = src_w.min(sl.width_stride.saturating_sub(pad_l));
            if valid_w == 0 {
                continue;
            }
            // Block-major traversal: blocks own disjoint C1 planes, so each
            // block's source/destination row streams stay contiguous instead
            // of jumping across all channel planes on every row.
            for bb in 0..sl.c1 {
                let sb = src_block0 + bb;
                if sb >= src_c1 {
                    continue;
                }
                let base_c = sl.src_c0 + bb * 8;
                if !colpad {
                    let src_off = (sb * src_ws + oy0 * src_w) * 8;
                    let dst_off = ((bb * sl.ih_p + hh_start) * sl.width_stride) * 8;
                    let n = rows * src_w * 8;
                    if src_off + n > src.len() || dst_off + n > dst.len() {
                        continue;
                    }
                    let srow = &src[src_off..src_off + n];
                    let drow = &mut dst[dst_off..dst_off + n];
                    if plain {
                        drow.copy_from_slice(srow);
                    } else if let Some(p) = hswish {
                        apply_hswish(srow, drow, p);
                    } else if leaky.is_some() {
                        if bias.is_none() && clamp.is_none() {
                            #[cfg(target_arch = "aarch64")]
                            unsafe {
                                epilogue_u16_leaky_rows(
                                    srow.as_ptr(),
                                    drow.as_mut_ptr(),
                                    1,
                                    n,
                                    n,
                                    n,
                                    leaky.unwrap(),
                                );
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            epilogue_u16_slice(srow, drow, base_c, bias, clamp, leaky);
                        } else {
                            epilogue_u16_slice(srow, drow, base_c, bias, clamp, leaky);
                        }
                    } else {
                        #[cfg(target_arch = "aarch64")]
                        {
                            let mut b8 = [0u16; 8];
                            if let Some(b) = bias {
                                for l in 0..8 {
                                    let c = base_c + l;
                                    if c < b.len() {
                                        b8[l] = half::from_f32(b[c]);
                                    }
                                }
                            }
                            let (lo_h, hi_h) = match clamp {
                                Some((lo, hi)) => (half::from_f32(lo), half::from_f32(hi)),
                                None => (0xfc00u16, 0x7c00u16),
                            };
                            unsafe {
                                epilogue_u16_clamp_rows(
                                    srow.as_ptr(),
                                    drow.as_mut_ptr(),
                                    1,
                                    n,
                                    n,
                                    n,
                                    b8,
                                    lo_h,
                                    hi_h,
                                );
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            epilogue_u16_slice(srow, drow, base_c, bias, clamp, leaky);
                        }
                    }
                    continue;
                }
                let src_off0 = (sb * src_ws + oy0 * src_w) * 8;
                let dst_off0 =
                    ((bb * sl.ih_p + hh_start) * sl.width_stride + pad_l) * 8;
                let nrow = valid_w * 8;
                let src_stride = src_w * 8;
                let dst_stride = sl.width_stride * 8;
                let src_last = src_off0 + (rows - 1) * src_stride + nrow;
                let dst_last = dst_off0 + (rows - 1) * dst_stride + nrow;
                if src_last > src.len() || dst_last > dst.len() {
                    // Rare malformed slice: preserve per-row bounds checks.
                    for rr in 0..rows {
                        let so = src_off0 + rr * src_stride;
                        let doff = dst_off0 + rr * dst_stride;
                        if so + nrow > src.len() || doff + nrow > dst.len() {
                            continue;
                        }
                        let srow = &src[so..so + nrow];
                        let drow = &mut dst[doff..doff + nrow];
                        if plain {
                            drow.copy_from_slice(srow);
                        } else if let Some(p) = hswish {
                            apply_hswish(srow, drow, p);
                        } else {
                            epilogue_u16_slice(srow, drow, base_c, bias, clamp, leaky);
                        }
                    }
                    continue;
                }
                if plain {
                    for rr in 0..rows {
                        let so = src_off0 + rr * src_stride;
                        let doff = dst_off0 + rr * dst_stride;
                        dst[doff..doff + nrow].copy_from_slice(&src[so..so + nrow]);
                    }
                } else if let Some(p) = hswish {
                    for rr in 0..rows {
                        let so = src_off0 + rr * src_stride;
                        let doff = dst_off0 + rr * dst_stride;
                        apply_hswish(
                            &src[so..so + nrow],
                            &mut dst[doff..doff + nrow],
                            p,
                        );
                    }
                } else if leaky.is_some() && bias.is_none() && clamp.is_none() {
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        epilogue_u16_leaky_rows(
                            src.as_ptr().add(src_off0),
                            dst.as_mut_ptr().add(dst_off0),
                            rows,
                            nrow,
                            src_stride,
                            dst_stride,
                            leaky.unwrap(),
                        );
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for rr in 0..rows {
                        let so = src_off0 + rr * src_stride;
                        let doff = dst_off0 + rr * dst_stride;
                        epilogue_u16_slice(
                            &src[so..so + nrow],
                            &mut dst[doff..doff + nrow],
                            base_c,
                            bias,
                            clamp,
                            leaky,
                        );
                    }
                } else if leaky.is_some() {
                    for rr in 0..rows {
                        let so = src_off0 + rr * src_stride;
                        let doff = dst_off0 + rr * dst_stride;
                        epilogue_u16_slice(
                            &src[so..so + nrow],
                            &mut dst[doff..doff + nrow],
                            base_c,
                            bias,
                            clamp,
                            leaky,
                        );
                    }
                } else {
                    #[cfg(target_arch = "aarch64")]
                    {
                        let mut b8 = [0u16; 8];
                        if let Some(b) = bias {
                            for l in 0..8 {
                                let c = base_c + l;
                                if c < b.len() {
                                    b8[l] = half::from_f32(b[c]);
                                }
                            }
                        }
                        let (lo_h, hi_h) = match clamp {
                            Some((lo, hi)) => (half::from_f32(lo), half::from_f32(hi)),
                            None => (0xfc00u16, 0x7c00u16),
                        };
                        unsafe {
                            epilogue_u16_clamp_rows(
                                src.as_ptr().add(src_off0),
                                dst.as_mut_ptr().add(dst_off0),
                                rows,
                                nrow,
                                src_stride,
                                dst_stride,
                                b8,
                                lo_h,
                                hi_h,
                            );
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for rr in 0..rows {
                        let so = src_off0 + rr * src_stride;
                        let doff = dst_off0 + rr * dst_stride;
                        epilogue_u16_slice(
                            &src[so..so + nrow],
                            &mut dst[doff..doff + nrow],
                            base_c,
                            bias,
                            clamp,
                            leaky,
                        );
                    }
                }
            }
        }
        let tl1 = std::time::Instant::now();
        if self.cacheable {
            self.in_buf.sync_to_device()?;
        }
        if self.cacheable {
            FILL_LOOP_NS.fetch_add((tl1 - tl0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            FILL_SYNC_NS.fetch_add(tl1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }


    /// Read the output as fp16 native words (only for fp16 outputs).
    pub fn out_u16(&self) -> &[u16] {
        let raw = self.out_buf.as_slice();
        unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u16, raw.len() / 2) }
    }

    /// Unpack the output surface into `[out_c][out_h][out_w]` f32.
    /// Device address of the native fp16 output buffer.
    pub fn out_dma(&self) -> u64 {
        self.out_buf.dma_addr()
    }

    /// Number of 8-channel rows (C1) in the native output layout.
    pub fn out_c1(&self) -> usize {
        self.out_c1
    }

    /// Number of allocated output planes (including zeroed spare planes).
    pub fn out_c1_alloc(&self) -> usize {
        self.out_c1 + OUT_EXTRA_PLANES
    }

    /// Total number of NPU tasks (jobs) in this conv.
    pub fn n_tasks(&self) -> usize {
        self.n_tasks
    }

    /// Per-task register programs (used to build merged multi-layer submits).
    pub fn task_regs(&self) -> &[Vec<u64>] {
        &self.task_regs
    }

    /// Output-channel block start (c0) for each task, same order as task_regs.
    pub fn task_c0(&self) -> &[usize] {
        &self.task_c0
    }

    /// PC_OPERATION_ENABLE value for this model's tasks (0x1d with DPU RDMA).
    pub fn pc_enable(&self) -> u32 {
        self.pc_enable
    }

    /// Invalidate CPU cache for the output buffer (for CPU-side consumers).
    pub fn sync_out_cache(&self) -> io::Result<()> {
        if self.cacheable {
            self.out_buf.sync_from_device()?;
        }
        Ok(())
    }

    /// Output plane stride in 8-channel atoms.
    pub fn out_ws(&self) -> usize {
        self.out_ws
    }

    /// Read a 1x1 4-tap conv output (`out_c*4` channels) directly into a
    /// stride-2 pixel-shuffled `[out_c][2h][2w]` f32 tensor.
    pub fn read_out_f32_shuffle2x2(&self, out_c: usize) -> Vec<f32> {
        let raw = self.out_buf.as_slice();
        let out_h = self.out_h * 2;
        let out_w = self.out_w * 2;
        let plane = out_h * out_w;
        let mut out = vec![0f32; out_c * plane];
        let out_ptr = out.as_mut_ptr();
        if self.hw_out_fp16 {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                if shuffle2x2_fast_fp16(
                    raw.as_ptr() as *const u16,
                    out_ptr,
                    out_c,
                    self.out_h,
                    self.out_w,
                    self.out_ws,
                ) {
                    return out;
                }
            }
        }
        let c2 = 8usize;
        let vtot = out_c * 4;
        let c1n = vtot.div_ceil(c2);
        let raw_u16 = raw.as_ptr() as *const u16;
        let raw_u32 = raw.as_ptr() as *const u32;
        for c1 in 0..c1n {
            let vbase = c1 * c2;
            let lanes = c2.min(vtot - vbase);
            let mut lane_off = [0usize; 8];
            let mut lane_ob = [0usize; 8];
            for l in 0..lanes {
                let v = vbase + l;
                let tap = v / out_c;
                let oc = v - tap * out_c;
                lane_off[l] = (tap >> 1) * out_w + (tap & 1);
                lane_ob[l] = oc * plane;
            }
            let cstate = c1 * self.out_ws * c2;
            for y in 0..self.out_h {
                let ybase = y * 2 * out_w;
                for x in 0..self.out_w {
                    let atom = cstate + y * self.out_w * c2 + x * c2;
                    let base = ybase + x * 2;
                    if self.hw_out_fp16 {
                        for l in 0..lanes {
                            let v = half::to_f32(unsafe { *raw_u16.add(atom + l) });
                            unsafe {
                                *out_ptr.add(lane_ob[l] + base + lane_off[l]) = v;
                            }
                        }
                    } else {
                        for l in 0..lanes {
                            let v = f32::from_bits(unsafe { *raw_u32.add(atom + l) });
                            unsafe {
                                *out_ptr.add(lane_ob[l] + base + lane_off[l]) = v;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Fill this 1x1 ConvModel from a row-major `[rows][k]` activation region
    /// (`src` holds `src_rows` rows starting at `row0`, each of width `k`).
    pub fn fill_from_rows_f32(
        &mut self,
        src: &[f32],
        src_rows: usize,
        k: usize,
        row0: usize,
        rows: usize,
    ) -> io::Result<()> {
        if self.shape.in_h != 1
            || self.shape.in_w != rows
            || self.shape.in_c != k
            || src_rows < row0 + rows
            || src.len() < src_rows * k
            || self.slices.len() != 1
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "fill_from_rows_f32: shape mismatch",
            ));
        }
        let sl = self.slices[0].clone();
        let all = self.in_buf.as_mut_slice();
        let words: &mut [u16] =
            unsafe { std::slice::from_raw_parts_mut(all.as_mut_ptr() as *mut u16, all.len() / 2) };
        let c2 = sl.c2;
        let c1_actual = k.div_ceil(c2);
        let srcp = src.as_ptr();
        for cbi in 0..c1_actual {
            let cbase = cbi * c2;
            let lanes = c2.min(k - cbase);
            let base_dst = sl.off / 2 + cbi * sl.ih_p * sl.width_stride * c2;
            let mut x = 0usize;
            if lanes == 8 && c2 == 8 {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    let dstp = words.as_mut_ptr();
                    while x + 4 <= rows {
                        for t in 0..4usize {
                            let sp = srcp.add((row0 + x + t) * k + cbase);
                            store_f32x8_as_f16x8(sp, dstp.add(base_dst + (x + t) * c2));
                        }
                        x += 4;
                    }
                    while x < rows {
                        let sp = srcp.add((row0 + x) * k + cbase);
                        store_f32x8_as_f16x8(sp, dstp.add(base_dst + x * c2));
                        x += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                while x < rows {
                    for l in 0..lanes {
                        words[base_dst + x * c2 + l] =
                            half::from_f32(src[(row0 + x) * k + cbase + l]);
                    }
                    x += 1;
                }
            } else {
                while x < rows {
                    for l in 0..lanes {
                        words[base_dst + x * c2 + l] =
                            half::from_f32(src[(row0 + x) * k + cbase + l]);
                    }
                    x += 1;
                }
            }
        }
        if self.cacheable {
            self.in_buf.sync_to_device()?;
        }
        Ok(())
    }

    /// Read this 1x1 ConvModel's fp16 output (`[out_c][1][rows]`) into a
    /// row-major `[rows][out_stride]` f32 matrix at column offset `col0`.
    pub fn read_out_rows_f32_into(
        &self,
        out: &mut [f32],
        out_stride: usize,
        col0: usize,
    ) -> io::Result<()> {
        let rows = self.out_w;
        let out_c = self.out_c;
        if self.out_h != 1 || out.len() < rows * out_stride || col0 + out_c > out_stride {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read_out_rows_f32_into: shape mismatch",
            ));
        }
        if !self.hw_out_fp16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read_out_rows_f32_into: expected fp16 output",
            ));
        }
        let raw = self.out_buf.as_slice();
        let rawp = raw.as_ptr() as *const u16;
        let out_ptr = out.as_mut_ptr();
        let c2 = self.out_c2;
        let c1n = out_c.div_ceil(c2);
        // Row-major output: each row is written as one contiguous stream
        // (best for the 200KB-strided MatMul output tensor), while the
        // source atoms for a row come from a small L1-resident set of C1
        // planes. Two full channel blocks are paired so each inner step
        // stores a full 64-byte cache line.
        for x in 0..rows {
            let dst_row = unsafe { out_ptr.add(x * out_stride + col0) };
            let mut cbi = 0usize;
            while cbi < c1n {
                let cbase = cbi * c2;
                let lanes = c2.min(out_c - cbase);
                if lanes == 8 && c2 == 8 && out_c >= cbase + 16 {
                    let atom0 = cbi * self.out_ws * c2 + x * c2;
                    let atom1 = atom0 + self.out_ws * c2;
                    let dst = unsafe { dst_row.add(cbase) };
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        let h0 = vreinterpretq_f16_u16(vld1q_u16(rawp.add(atom0)));
                        let h1 = vreinterpretq_f16_u16(vld1q_u16(rawp.add(atom1)));
                        vst1q_f32(dst, vcvt_f32_f16(vget_low_f16(h0)));
                        vst1q_f32(dst.add(4), vcvt_high_f32_f16(h0));
                        vst1q_f32(dst.add(8), vcvt_f32_f16(vget_low_f16(h1)));
                        vst1q_f32(dst.add(12), vcvt_high_f32_f16(h1));
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for l in 0..8 {
                        unsafe {
                            *dst.add(l) = half::to_f32(*rawp.add(atom0 + l));
                            *dst.add(8 + l) = half::to_f32(*rawp.add(atom1 + l));
                        }
                    }
                    cbi += 2;
                    continue;
                }
                let atom = cbi * self.out_ws * c2 + x * c2;
                let dst = unsafe { dst_row.add(cbase) };
                if lanes == 8 && c2 == 8 {
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        let h = vreinterpretq_f16_u16(vld1q_u16(rawp.add(atom)));
                        let lo = vcvt_f32_f16(vget_low_f16(h));
                        let hi = vcvt_high_f32_f16(h);
                        vst1q_f32(dst, lo);
                        vst1q_f32(dst.add(4), hi);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for l in 0..8 {
                        unsafe {
                            *dst.add(l) = half::to_f32(*rawp.add(atom + l));
                        }
                    }
                } else {
                    for l in 0..lanes {
                        unsafe {
                            *dst.add(l) = half::to_f32(*rawp.add(atom + l));
                        }
                    }
                }
                cbi += 1;
            }
        }
        Ok(())
    }

    /// Read a column slice `[src_col0, src_col0+cols)` of this 1x1 ConvModel
    /// fp16 output into rows starting at `dst_row0`, writing to
    /// `out[dst_row0 + x][dst_col + c]` with row stride `out_stride`.
    /// `src_col0` and `cols` must be multiples of the 8-channel atom width.
    #[allow(clippy::too_many_arguments)]
    pub fn read_out_col_slice_f32_into(
        &self,
        out: &mut [f32],
        out_stride: usize,
        dst_row0: usize,
        dst_col: usize,
        src_col0: usize,
        cols: usize,
    ) -> io::Result<()> {
        let rows = self.out_w;
        if self.out_h != 1
            || !self.hw_out_fp16
            || cols == 0
            || src_col0 + cols > self.out_c
            || self.out_c2 != 8
            || src_col0 % 8 != 0
            || cols % 8 != 0
            || dst_col + cols > out_stride
            || out.len() < (dst_row0 + rows) * out_stride
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read_out_col_slice_f32_into: shape mismatch",
            ));
        }
        let raw = self.out_buf.as_slice();
        let rawp = raw.as_ptr() as *const u16;
        let out_ptr = out.as_mut_ptr();
        let c2 = self.out_c2;
        let cbi0 = src_col0 / c2;
        let c1n = cols / c2;
        let out_base = dst_row0 * out_stride + dst_col;
        for x in 0..rows {
            for ci in 0..c1n {
                let cbi = cbi0 + ci;
                let atom = cbi * self.out_ws * c2 + x * c2;
                let dst = unsafe { out_ptr.add(out_base + x * out_stride + ci * c2) };
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let h = vreinterpretq_f16_u16(vld1q_u16(rawp.add(atom)));
                    let lo = vcvt_f32_f16(vget_low_f16(h));
                    let hi = vcvt_high_f32_f16(h);
                    vst1q_f32(dst, lo);
                    vst1q_f32(dst.add(4), hi);
                }
                #[cfg(not(target_arch = "aarch64"))]
                for l in 0..8 {
                    unsafe {
                        *dst.add(l) = half::to_f32(*rawp.add(atom + l));
                    }
                }
            }
        }
        Ok(())
    }

    /// Read a 1x1 ConvModel fp16 output tile into a head-major layout
    /// `[heads][m_total][head_dim]`. Source columns `[src_col0, src_col0+cols)`
    /// are interpreted as local channels `0..cols` split into `heads` groups of
    /// `head_dim` channels (`cols == heads * head_dim`).
    #[allow(clippy::too_many_arguments)]
    pub fn read_out_head_layout_f32_into(
        &self,
        out: &mut [f32],
        m_total: usize,
        dst_row0: usize,
        src_col0: usize,
        cols: usize,
        heads: usize,
        head_dim: usize,
    ) -> io::Result<()> {
        let rows = self.out_w;
        if self.out_h != 1
            || !self.hw_out_fp16
            || self.out_c2 != 8
            || head_dim % 8 != 0
            || heads == 0
            || cols != heads * head_dim
            || src_col0 % 8 != 0
            || src_col0 + cols > self.out_c
            || dst_row0 + rows > m_total
            || out.len() < heads * m_total * head_dim
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read_out_head_layout_f32_into: shape mismatch",
            ));
        }
        let raw = self.out_buf.as_slice();
        let rawp = raw.as_ptr() as *const u16;
        let out_ptr = out.as_mut_ptr();
        let cbi0 = src_col0 / 8;
        let blocks_per_head = head_dim / 8;
        for hh in 0..heads {
            let cbi_head = cbi0 + hh * blocks_per_head;
            let head_base = hh * m_total * head_dim;
            for x in 0..rows {
                let dst_row = unsafe {
                    out_ptr.add(head_base + (dst_row0 + x) * head_dim)
                };
                for bi in 0..blocks_per_head {
                    let cbi = cbi_head + bi;
                    let atom = cbi * self.out_ws * 8 + x * 8;
                    let dst = unsafe { dst_row.add(bi * 8) };
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        let h = vreinterpretq_f16_u16(vld1q_u16(rawp.add(atom)));
                        let lo = vcvt_f32_f16(vget_low_f16(h));
                        let hi = vcvt_high_f32_f16(h);
                        vst1q_f32(dst, lo);
                        vst1q_f32(dst.add(4), hi);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for l in 0..8 {
                        unsafe {
                            *dst.add(l) = half::to_f32(*rawp.add(atom + l));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn read_out_f32(&self) -> Vec<f32> {
        self.read_out_f32_act(None, None)
    }

    /// Like [`read_out_f32`](Self::read_out_f32) but applies an optional
    /// LeakyReLU slope or clamp while converting out of the native fp16
    /// surface, avoiding a second f32 pass over the tensor.
    pub fn read_out_f32_act(
        &self,
        leaky: Option<f32>,
        clamp: Option<(f32, f32)>,
    ) -> Vec<f32> {
        let raw = self.out_buf.as_slice();
        let plane = self.out_h * self.out_w;
        let c2 = self.out_c2;
        let c1n = self.out_c.div_ceil(c2);
        let mut out: Vec<f32> = Vec::with_capacity(self.out_c * plane);
        unsafe {
            out.set_len(self.out_c * plane);
        }
        let raw_ptr = raw.as_ptr();
        // Larger spatial chunks amortize the transpose/copy loop, but the
        // 8-row temporary must stay cache-resident: scale it with the output
        // size (larger outputs amortize a wider streaming chunk, small ones
        // keep the temp inside L1).
        let out_bytes = self.out_c * plane * 4;
        let tile = if out_bytes >= 12 << 20 {
            16384
        } else if plane >= 32768 || out_bytes >= 6 << 20 {
            4096
        } else {
            2048
        };
        let tile = tile.min(plane.max(4));
        let str_ = tile + 8;
        let mut tmp = vec![0f32; 8 * str_];
        for c1 in 0..c1n {
            let lanes = c2.min(self.out_c - c1 * c2);
            let cbase = c1 * c2;
            let cstate = c1 * self.out_ws * c2;
            let mut p0 = 0usize;
            while p0 < plane {
                let cnt = (plane - p0).min(tile);
                let mut lp = 0usize;
                if self.hw_out_fp16 {
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use std::arch::aarch64::*;
                        let vz = vdupq_n_f32(0.0);
                        let va = leaky.map(|a| vdupq_n_f32(a));
                        let vlo = clamp.map(|c| vdupq_n_f32(c.0));
                        let vhi = clamp.map(|c| vdupq_n_f32(c.1));
                        macro_rules! post {
                            ($v:ident) => {{
                                if let Some(av) = va {
                                    $v = vbslq_f32(
                                        vcltq_f32($v, vz),
                                        vmulq_f32($v, av),
                                        $v,
                                    );
                                }
                                if let Some(lv) = vlo {
                                    $v = vmaxq_f32($v, lv);
                                }
                                if let Some(hv) = vhi {
                                    $v = vminq_f32($v, hv);
                                }
                            }};
                        }
                        while lp + 4 <= cnt {
                            let row = (raw_ptr as *const u16)
                                .add(cstate + (p0 + lp) * 8);
                            let (mut l0, mut h0) = load_f16x8_as_f32x2(row);
                            let (mut l1, mut h1) = load_f16x8_as_f32x2(row.add(8));
                            let (mut l2, mut h2) = load_f16x8_as_f32x2(row.add(16));
                            let (mut l3, mut h3) = load_f16x8_as_f32x2(row.add(24));
                            post!(l0); post!(h0); post!(l1); post!(h1);
                            post!(l2); post!(h2); post!(l3); post!(h3);
                            let (c0, c1v, c2v, c3v) =
                                transpose4x4_conv(l0, l1, l2, l3);
                            let (c4, c5, c6, c7) =
                                transpose4x4_conv(h0, h1, h2, h3);
                            let tp = tmp.as_mut_ptr();
                            vst1q_f32(tp.add(lp), c0);
                            vst1q_f32(tp.add(str_ + lp), c1v);
                            vst1q_f32(tp.add(2 * str_ + lp), c2v);
                            vst1q_f32(tp.add(3 * str_ + lp), c3v);
                            vst1q_f32(tp.add(4 * str_ + lp), c4);
                            vst1q_f32(tp.add(5 * str_ + lp), c5);
                            vst1q_f32(tp.add(6 * str_ + lp), c6);
                            vst1q_f32(tp.add(7 * str_ + lp), c7);
                            lp += 4;
                        }
                    }
                }
                if lp < cnt {
                    for local in lp..cnt {
                        let atom = cstate + (p0 + local) * c2;
                        if self.hw_out_fp16 {
                            let src = unsafe { (raw_ptr as *const u16).add(atom) };
                            for l in 0..lanes {
                                let mut v = half::to_f32(unsafe { *src.add(l) });
                                if let Some(a) = leaky {
                                    if v < 0.0 {
                                        v *= a;
                                    }
                                }
                                if let Some((lo, hi)) = clamp {
                                    v = v.clamp(lo, hi);
                                }
                                tmp[l * str_ + local] = v;
                            }
                        } else {
                            let src = unsafe { (raw_ptr as *const u32).add(atom) };
                            for l in 0..lanes {
                                let mut v = f32::from_bits(unsafe { *src.add(l) });
                                if let Some(a) = leaky {
                                    if v < 0.0 {
                                        v *= a;
                                    }
                                }
                                if let Some((lo, hi)) = clamp {
                                    v = v.clamp(lo, hi);
                                }
                                tmp[l * str_ + local] = v;
                            }
                        }
                    }
                }
                for l in 0..lanes {
                    out[(cbase + l) * plane + p0..(cbase + l) * plane + p0 + cnt]
                        .copy_from_slice(&tmp[l * str_..l * str_ + cnt]);
                }
                p0 += cnt;
            }
        }
        out
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod epilogue_bench {
    use super::*;

    #[test]
    fn bench_epilogue_u16_row() {
        let n = 4 << 20; // 4M u16 = 8MB
        let src = vec![0x3c00u16; n];
        let mut dst = vec![0u16; n];
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            unsafe {
                epilogue_u16_row_h(&src, &mut dst, [0x3c00; 8], 0x0000, 0x4600);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        eprintln!("epilogue_u16_row_h: {n} words ({} MB r+w) in {ms:.2} ms -> {:.1} GB/s", n * 4 / 1_000_000, (n as f64 * 4.0) / 1e6 / (ms / 1e3) / 1000.0);
        // plain copy reference
        let t0 = std::time::Instant::now();
        for _ in 0..10 {
            dst.copy_from_slice(&src);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
        eprintln!("memcpy: {ms:.2} ms -> {:.1} GB/s", (n as f64 * 4.0) / 1e6 / (ms / 1e3) / 1000.0);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod conv_epilogue_tests {
    use super::*;

    #[test]
    fn leaky_rows_match_scalar() {
        let vals = [-4.0f32, -1.0, -0.25, 0.0, 0.5, 1.5, 3.0, -2.0];
        let src_vals: Vec<u16> = (0..5 * 40)
            .map(|i| half::from_f32(vals[i % vals.len()]))
            .collect();
        let mut dst = vec![0u16; 5 * 48];
        unsafe {
            epilogue_u16_leaky_rows(
                src_vals.as_ptr(),
                dst.as_mut_ptr(),
                5,
                37,
                40,
                48,
                0.25,
            );
        }
        for r in 0..5 {
            for i in 0..37 {
                let v = half::to_f32(src_vals[r * 40 + i]);
                let want = half::from_f32(if v < 0.0 { v * 0.25 } else { v });
                assert_eq!(dst[r * 48 + i], want, "r={r} i={i}");
            }
        }
    }

    #[test]
    fn surface_stride_helpers_match_dma_strides() {
        for rows in 1..10usize {
            for w in 1..10usize {
                let full = packed_surface_stride(rows, w, false);
                assert_eq!(full, dma_strides(rows, w, false).1, "rows={rows} w={w}");
                assert_eq!(
                    direct_surface_stride(rows * w, w),
                    full,
                    "direct stride rows={rows} w={w}"
                );
            }
        }
    }

    #[test]
    fn shuffle2x2_fast_matches_scalar() {
        for &(out_c, out_h, out_w) in &[
            (1usize, 3usize, 5usize),
            (1, 2, 12),
            (2, 3, 7),
            (4, 5, 5),
            (4, 2, 16),
            (8, 3, 9),
            (16, 2, 13),
            (3, 2, 6),
        ] {
            let out_ws = (out_h * out_w + 3) & !3;
            let vtot = out_c * 4;
            let c1n = vtot.div_ceil(8);
            let mut raw = vec![0u16; c1n * out_ws * 8];
            for (i, v) in raw.iter_mut().enumerate() {
                *v = half::from_f32(((i * 37) % 41) as f32 * 0.125 - 2.0);
            }
            let mut got = vec![0f32; out_c * (2 * out_h) * (2 * out_w)];
            let handled = unsafe {
                shuffle2x2_fast_fp16(
                    raw.as_ptr(),
                    got.as_mut_ptr(),
                    out_c,
                    out_h,
                    out_w,
                    out_ws,
                )
            };
            if out_c == 3 {
                assert!(!handled);
                continue;
            }
            assert!(handled, "out_c={out_c} should be handled");
            let plane = 4 * out_h * out_w;
            for y in 0..out_h {
                for x in 0..out_w {
                    for tap in 0..4usize {
                        for oc in 0..out_c {
                            let v = tap * out_c + oc;
                            let c1 = v / 8;
                            let lane = v % 8;
                            let atom = (c1 * out_ws + y * out_w + x) * 8 + lane;
                            let want = half::to_f32(raw[atom]);
                            let idx = oc * plane + (2 * y + (tap >> 1)) * (2 * out_w)
                                + 2 * x
                                + (tap & 1);
                            assert_eq!(
                                got[idx], want,
                                "out_c={out_c} h={out_h} w={out_w} y={y} x={x} tap={tap} oc={oc}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn clamp_rows_match_scalar() {
        let vals = [-4.0f32, -1.0, -0.25, 0.0, 0.5, 1.5, 3.0, 2.0];
        let src_vals: Vec<u16> = (0..4 * 41)
            .map(|i| half::from_f32(vals[i % vals.len()]))
            .collect();
        let mut dst = vec![0u16; 4 * 48];
        let bias_h = [
            half::from_f32(-0.5),
            half::from_f32(0.0),
            half::from_f32(0.25),
            half::from_f32(-0.25),
            half::from_f32(1.0),
            half::from_f32(-1.0),
            half::from_f32(0.0),
            half::from_f32(0.5),
        ];
        let lo_h = half::from_f32(-1.0);
        let hi_h = half::from_f32(2.0);
        unsafe {
            epilogue_u16_clamp_rows(
                src_vals.as_ptr(),
                dst.as_mut_ptr(),
                4,
                35,
                41,
                48,
                bias_h,
                lo_h,
                hi_h,
            );
        }
        for r in 0..4 {
            for i in 0..35 {
                let lane = i & 7;
                let v = half::to_f32(src_vals[r * 41 + i]) + half::to_f32(bias_h[lane]);
                let want = half::from_f32(v.clamp(-1.0, 2.0));
                assert_eq!(dst[r * 48 + i], want, "r={r} i={i}");
            }
        }
    }
}
