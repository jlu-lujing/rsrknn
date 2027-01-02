//! FP16 GEMM for the RK3566/RK3568 single-core NPU (RKNPU1).
//!
//! The RK356x CNA/CMAC/ACCU register encoding differs from the RK3588 CORE
//! block:
//!   * separate CMAC (`0x0401`, `0x2xxx`) and ACCU (`0x0801`, `0x3xxx`) streams,
//!   * 2-bit precision fields at different bit positions,
//!   * 8 CBUF banks of 32 KiB each,
//!   * `PC_REGISTER_AMOUNTS` counts single 64-bit words (scale 1),
//!   * 8-output-channel weight atoms with 16-input-channel groups:
//!     `[N/8][K/16][8][16]`.
//!
//! The FP16 -> FP32 matmul program follows the vendor `librknnrt` RK3566
//! capture (M/K/N tiled to 64/256/256 so A fits one CBUF data bank and B fits
//! the seven weight banks).

use std::io;

use crate::buffer::Buffer;
use crate::device::Device;
use crate::ioctl::*;

const FP16_BYTES: usize = 2;
const FP32_BYTES: usize = 4;
const MIN_N: usize = 8;
const MIN_K: usize = 16;
const MAX_TILE_M: usize = 64;
const MAX_TILE_N: usize = 256;
const MAX_TILE_K: usize = 256;
const PC_TAIL_WORDS: usize = 4;

// Register-command stream targets on RK356x.
const T_CMAC: u64 = 0x0401;
const T_ACCU: u64 = 0x0801;
const T_CNA: u64 = 0x0201;
const T_DPU: u64 = 0x1001;
const T_PC: u64 = 0x0081;
const T_PC_REG: u64 = 0x0101;
const T_VERSION: u64 = 0x0041;
const T_NOP: u64 = 0x0001;

const ENABLE_UNITS: u32 = 0x0f; // CNA | CMAC | ACCU | DPU

#[inline]
fn e(target: u64, addr: u64, value: u32) -> u64 {
    (target << 48) | (((value as u64) & 0xffff_ffff) << 16) | (addr & 0xffff)
}

fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

fn write_bytes(buf: &mut Buffer, bytes: &[u8]) {
    buf.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
}

fn u16_slice_bytes(data: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2) }
}

fn u64_slice_bytes(data: &[u64]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) }
}

fn task_slice_bytes(data: &[RknpuTask]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(
            data.as_ptr() as *const u8,
            std::mem::size_of_val(data),
        )
    }
}

/// Register body for one RK356x FP16 -> FP32 matmul tile.
///
/// `m_tile` must be a multiple of 16 (rows of A, zero padded), `n_tile` a
/// multiple of 8, and `k_tile` a multiple of 16.  The result tile is written
/// to `c_dma` in the vendor FP32 layout (see `gemm_f16_rk356x`).
pub fn encode_gemm_body(
    m_tile: usize,
    n_tile: usize,
    k_tile: usize,
    a_dma: u32,
    b_dma: u32,
    c_dma: u32,
) -> Vec<u64> {
    assert!(m_tile >= 16 && m_tile.is_multiple_of(16));
    assert!(n_tile >= 8 && n_tile.is_multiple_of(8));
    assert!(k_tile >= 16 && k_tile.is_multiple_of(16));
    let m = m_tile as u32;
    let n = n_tile as u32;
    let k = k_tile as u32;
    let grains = m.min(18);
    let mut b = Vec::with_capacity(113);
    let mut r = |target: u64, addr: u64, val: u32| b.push(e(target, addr, val));

    // Sub-unit wake-up / PC mode.
    r(T_CNA, 0x1004, 0x0000_000e);
    r(T_CMAC, 0x2004, 0x0000_000e);
    r(T_ACCU, 0x3004, 0x0000_000e);
    r(T_CNA, 0x1040, 0x0000_0071); // 7 weight banks, 1 data bank
    r(T_DPU, 0x4004, 0x0000_000e);

    // CNA: FP16 input/precision, A geometry, B weights.
    r(T_CNA, 0x100c, 0x0000_0220);
    r(T_CNA, 0x1010, grains << 4);
    r(T_CNA, 0x1014, 0x0000_0009);
    r(T_CNA, 0x1018, 0);
    r(T_CNA, 0x1020, (1 << 16) | m);
    r(T_CNA, 0x1024, ((k - 1) << 16) | k);
    r(T_CNA, 0x1028, 1);
    r(T_CNA, 0x102c, m);
    r(T_CNA, 0x1030, k * n * 2);
    r(T_CNA, 0x1034, k * 2);
    r(T_CNA, 0x1038, 0x0101_0000 | n);
    r(T_CNA, 0x1040, 0x0000_0071);
    r(T_CNA, 0x1044, 0x0001_0000 | (k / 16));
    r(T_CNA, 0x104c, 0x0000_000a);
    r(T_CNA, 0x1050, 0x0001_0000);
    r(T_CNA, 0x1054, 0x0001_0000);
    r(T_CNA, 0x1058, 0x0001_0000);
    r(T_CNA, 0x105c, 0x0001_0000);
    r(T_CNA, 0x1060, 0);
    r(T_CNA, 0x1064, 0);
    r(T_CNA, 0x1068, 0);
    r(T_CNA, 0x1070, a_dma);
    r(T_CNA, 0x1074, 0);
    r(T_CNA, 0x1078, 0x0017_1c07);
    r(T_CNA, 0x107c, k / 4);
    r(T_CNA, 0x1080, 1);
    r(T_CNA, 0x1084, (1 << 16) | m);
    r(T_CNA, 0x1088, k);
    r(T_CNA, 0x1100, 0);
    r(T_CNA, 0x1104, 0);
    r(T_CNA, 0x1110, b_dma);
    for off in (0x1114..=0x114c).step_by(4) {
        r(T_CNA, off, 0);
    }
    r(T_CNA, 0x1210, 0);
    for off in (0x1214..=0x1230).step_by(4) {
        r(T_CNA, off, 0);
    }

    // CMAC / ACCU: FP16 multiply / accumulate.
    r(T_CMAC, 0x200c, 0x0000_2001);
    r(T_ACCU, 0x300c, 0x0000_2000);
    r(T_ACCU, 0x3010, (m - 1) << 16);
    r(T_ACCU, 0x3014, n - 1);
    r(T_ACCU, 0x302c, 0);

    // DPU: FP16 input, FP32 output to the publish surface.
    r(T_DPU, 0x400c, 0x0000_0108);
    r(T_DPU, 0x4010, 0xa800_0002);
    r(T_DPU, 0x4014, 0);
    r(T_DPU, 0x4020, c_dma);
    r(T_DPU, 0x4024, 0x0000_0010);
    r(T_DPU, 0x4030, 0);
    r(T_DPU, 0x4034, m - 1);
    r(T_DPU, 0x4038, ((n / 2 - 1) << 16) | (n / 2 - 1));
    r(T_DPU, 0x403c, ((n - 1) << 16) | (n - 1));
    r(T_DPU, 0x4040, 0x0000_0053);
    r(T_DPU, 0x4044, 0);
    r(T_DPU, 0x4048, 0);
    r(T_DPU, 0x404c, 0);
    r(T_DPU, 0x4050, 0x0000_0126);
    r(T_DPU, 0x4054, 0);
    r(T_DPU, 0x4060, 0x0000_0053);
    r(T_DPU, 0x4064, 0);
    r(T_DPU, 0x4068, 0);
    r(T_DPU, 0x406c, 0);
    r(T_DPU, 0x4070, 0x0000_0383);
    r(T_DPU, 0x4074, 0);
    r(T_DPU, 0x4078, 1);
    r(T_DPU, 0x407c, 0);
    r(T_DPU, 0x4080, 0);
    r(T_DPU, 0x4084, 1);
    r(T_DPU, 0x4088, 0);
    for off in (0x4090..=0x40ac).step_by(4) {
        r(T_DPU, off, 0);
    }
    r(T_DPU, 0x40c0, 0x0000_0020);
    r(T_DPU, 0x40c4, 0);
    for off in (0x4100..=0x412c).step_by(4) {
        r(T_DPU, off, 0);
    }
    b
}

/// Serialize bodies + PC tails for RK356x (`scale == 1`) or RK3588 (`scale == 2`).
pub fn write_chain_words(
    bodies: &[Vec<u64>],
    regcmd_dma: u64,
    scale: u32,
    tasks: &mut [RknpuTask],
) -> Vec<u64> {
    assert_eq!(bodies.len(), tasks.len());
    let mut bases = Vec::with_capacity(bodies.len());
    let mut total = 0usize;
    for body in bodies {
        bases.push(total);
        total += align_up(body.len() + PC_TAIL_WORDS, 2);
    }
    let mut words = vec![0u64; total];
    let enable_units = e(T_PC, 0x0008, ENABLE_UNITS);
    for (idx, body) in bodies.iter().enumerate() {
        let base = bases[idx];
        words[base..base + body.len()].copy_from_slice(body);
        let tail = if idx + 1 < bodies.len() {
            let next_addr = regcmd_dma + (bases[idx + 1] * 8) as u64;
            let next_len = bodies[idx + 1].len();
            let amount = (next_len + PC_TAIL_WORDS).div_ceil(scale as usize) - 1;
            [
                e(T_PC_REG, 0x0010, (next_addr & 0xffff_fff0) as u32),
                e(T_PC_REG, 0x0014, amount as u32),
                e(T_VERSION, 0, 0),
                enable_units,
            ]
        } else {
            [
                e(T_NOP, 0, 0),
                e(T_PC_REG, 0x0014, 0),
                e(T_VERSION, 0, 0),
                enable_units,
            ]
        };
        words[base + body.len()..base + body.len() + PC_TAIL_WORDS].copy_from_slice(&tail);
        let task = &mut tasks[idx];
        task.regcmd_addr = regcmd_dma + (base * 8) as u64;
        task.regcfg_amount = body.len() as u32;
        task.op_idx = 0;
        task.enable_mask = ENABLE_UNITS;
        task.int_mask = (1 << 8) | (1 << 9);
        task.int_clear = 0x1ffff;
    }
    words
}

/// Pack a `[k_valid, n_valid]` tile of row-major B into the RK356x native
/// layout `[n_pad/8][k_pad/16][8][16]`, zero padding K/N tails.
fn pack_b_tile(
    b: &[u16],
    n_stride: usize,
    k0: usize,
    col0: usize,
    k_valid: usize,
    n_valid: usize,
    k_pad: usize,
    n_pad: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; k_pad * n_pad];
    for kk in 0..k_valid {
        for nn in 0..n_valid {
            let idx = (nn / 8) * (k_pad / 16) * 8 * 16
                + (kk / 16) * 8 * 16
                + (nn % 8) * 16
                + (kk % 16);
            out[idx] = b[(k0 + kk) * n_stride + col0 + nn];
        }
    }
    out
}

/// FP16 A (m×k) × FP16 B (k×n) → FP32 C (m×n).
pub fn gemm_f16_rk356x(
    dev: &Device,
    m: usize,
    n: usize,
    k: usize,
    a: &[u16],
    b: &[u16],
) -> io::Result<Vec<f32>> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    if m == 0 || n == 0 || k == 0 {
        return Ok(vec![0f32; m * n]);
    }
    let n_pad_total = align_up(n, MIN_N);
    let k_pad_total = align_up(k, MIN_K);
    let tile_m = align_up(m.max(16), 16).min(MAX_TILE_M);
    let tile_n_max = MAX_TILE_N.min(n_pad_total);
    let tile_k_max = MAX_TILE_K.min(k_pad_total);

    let data_flags = dev.data_alloc_flags();
    let task_flags = dev.task_alloc_flags();

    let mut result = vec![0f32; m * n];
    let m_chunks = ceil_div(m, tile_m);
    let n_tiles = ceil_div(n_pad_total, tile_n_max);
    let k_tiles = ceil_div(k_pad_total, tile_k_max);

    for ci in 0..m_chunks {
        let row0 = ci * tile_m;
        let rows_valid = tile_m.min(m - row0);
        for nt in 0..n_tiles {
            let col0 = nt * tile_n_max;
            let n_valid = tile_n_max.min(n - col0);
            let n_pad = align_up(n_valid, MIN_N);
            let mut accum = vec![0f32; tile_m * n_pad];
            for kt in 0..k_tiles {
                let k0 = kt * tile_k_max;
                let k_valid = tile_k_max.min(k - k0);
                let k_pad = align_up(k_valid, MIN_K);

                let a_bytes = tile_m * k_pad * FP16_BYTES;
                let b_bytes = n_pad * k_pad * FP16_BYTES;
                let c_bytes = tile_m * (n_pad + 2) * FP32_BYTES;

                let mut a_buf = dev.alloc(a_bytes.max(256), data_flags)?;
                let mut b_buf = dev.alloc(b_bytes.max(256), data_flags)?;
                let mut c_buf = dev.alloc(c_bytes.max(256) + 4096, data_flags)?;

                let mut packed_a = vec![0u16; tile_m * k_pad];
                for r in 0..rows_valid {
                    let src = &a[(row0 + r) * k + k0..(row0 + r) * k + k0 + k_valid];
                    packed_a[r * k_pad..r * k_pad + k_valid].copy_from_slice(src);
                }
                let packed_b = pack_b_tile(b, n, k0, col0, k_valid, n_valid, k_pad, n_pad);

                // Zero every allocation before use: the driver may recycle
                // pages and the NPU/CPU can observe stale cache lines or
                // padding bytes otherwise.
                for x in a_buf.as_mut_slice().iter_mut() {
                    *x = 0;
                }
                for x in b_buf.as_mut_slice().iter_mut() {
                    *x = 0;
                }
                for x in c_buf.as_mut_slice().iter_mut() {
                    *x = 0;
                }
                write_bytes(&mut a_buf, u16_slice_bytes(&packed_a));
                write_bytes(&mut b_buf, u16_slice_bytes(&packed_b));
                a_buf.sync_to_device()?;
                b_buf.sync_to_device()?;
                c_buf.sync_to_device()?;

                let body = encode_gemm_body(
                    tile_m,
                    n_pad,
                    k_pad,
                    a_buf.dma_addr() as u32,
                    b_buf.dma_addr() as u32,
                    c_buf.dma_addr() as u32,
                );
                let regcmd_bytes = align_up(body.len() + PC_TAIL_WORDS, 2) * 8;
                let mut regcmd = dev.alloc(regcmd_bytes.max(256), data_flags)?;
                let mut tasks_buf =
                    dev.alloc(std::mem::size_of::<RknpuTask>().max(64), task_flags)?;
                for x in regcmd.as_mut_slice().iter_mut() {
                    *x = 0;
                }
                for x in tasks_buf.as_mut_slice().iter_mut() {
                    *x = 0;
                }
                let mut tasks = [RknpuTask::default(); 1];
                let words = write_chain_words(
                    &[body],
                    regcmd.dma_addr(),
                    dev.pc_data_amount_scale(),
                    &mut tasks,
                );
                write_bytes(&mut regcmd, u64_slice_bytes(&words));
                write_bytes(&mut tasks_buf, task_slice_bytes(&tasks));
                regcmd.sync_to_device()?;
                tasks_buf.sync_to_device()?;

                crate::ops::ensure_family(dev, crate::ops::FAMILY_CNA)?;
                let task_count = tasks.len() as u32;
                let mut submit = RknpuSubmit {
                    flags: RKNPU_JOB_PC | RKNPU_JOB_BLOCK | RKNPU_JOB_PINGPONG,
                    timeout: 6000,
                    task_start: 0,
                    task_number: task_count,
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
                        let mut s = [RknpuSubcoreTask::default(); 5];
                        s[0] = RknpuSubcoreTask {
                            task_start: 0,
                            task_number: task_count,
                        };
                        s
                    },
                };
                dev.submit(&mut submit)?;

                c_buf.sync_from_device()?;
                let raw = c_buf.as_slice();
                let words32 = unsafe {
                    std::slice::from_raw_parts(raw.as_ptr() as *const u32, raw.len() / 4)
                };
                // Vendor FP32 output: each row occupies n_pad + 2 floats.
                let stride = n_pad + 2;
                for r in 0..tile_m {
                    for c in 0..n_pad {
                        let idx = r * stride + c;
                        if idx < words32.len() {
                            accum[r * n_pad + c] += f32::from_bits(words32[idx]);
                        }
                    }
                }
            }
            for r in 0..rows_valid {
                for c in 0..n_valid {
                    result[(row0 + r) * n + col0 + c] = accum[r * n_pad + c];
                }
            }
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
    fn gemm_body_layout() {
        let body = encode_gemm_body(16, 32, 64, 0x1000, 0x2000, 0x3000);
        assert_eq!(body.len(), 113);
        assert_eq!(get(&body, T_CNA, 0x100c), Some(0x220));
        assert_eq!(get(&body, T_CNA, 0x1038), Some(0x0101_0000 | 32));
        assert_eq!(get(&body, T_CNA, 0x1110), Some(0x2000));
        assert_eq!(get(&body, T_CMAC, 0x200c), Some(0x2001));
        assert_eq!(get(&body, T_ACCU, 0x300c), Some(0x2000));
        assert_eq!(get(&body, T_ACCU, 0x3010), Some(15 << 16));
        assert_eq!(get(&body, T_ACCU, 0x3014), Some(31));
        assert_eq!(get(&body, T_DPU, 0x4010), Some(0xa800_0002));
        assert_eq!(get(&body, T_DPU, 0x4024), Some(0x10));
        assert_eq!(get(&body, T_DPU, 0x4038), Some(15 << 16 | 15));
        assert_eq!(get(&body, T_DPU, 0x403c), Some(31 << 16 | 31));
    }

    #[test]
    fn chain_amount_uses_soc_scale() {
        let a = vec![e(T_CNA, 0x1004, 0xe); 10];
        let b = vec![e(T_CNA, 0x1004, 0xe); 20];
        let mut tasks = [RknpuTask::default(); 2];
        let words1 = write_chain_words(&[a.clone(), b.clone()], 0x10000, 1, &mut tasks);
        // RK356x counts single 64-bit entries: next body 20 + 4 tail - 1.
        assert_eq!(words1[10 + 1] & 0xffff, 0x14);
        assert_eq!(get(&[(words1[10 + 1])], T_PC_REG, 0x14), Some(23));
        assert_eq!(tasks[0].regcfg_amount, 10);
        assert_eq!(tasks[1].regcmd_addr, 0x10000u64 + (((10usize + 4).div_ceil(2) * 2 * 8) as u64));
        let words2 = write_chain_words(&[a, b], 0x10000, 2, &mut tasks);
        // RK3588 counts pairs: ceil((20 + 4) / 2) - 1 = 11.
        assert_eq!(get(&[words2[10 + 1]], T_PC_REG, 0x14), Some(11));
    }

    #[test]
    fn b_weight_packing() {
        let mut b = vec![0u16; 16 * 8];
        for k in 0..16 {
            for n in 0..8 {
                b[k * 8 + n] = (k * 100 + n) as u16;
            }
        }
        let p = pack_b_tile(&b, 8, 0, 0, 16, 8, 16, 8);
        // [N/8][K/16][8][16]: (n%8)*16 + (k%16)
        assert_eq!(p[0], 0);
        assert_eq!(p[1], 100);
        assert_eq!(p[16], 1);
    }
}
