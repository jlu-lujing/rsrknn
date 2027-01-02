//! `rsrknn-run` — run an ONNX model on the RK3588 NPU.
//!
//! Usage:
//!   rsrknn-run model.onnx [-i input.f32] [-o output.f32] [-n repeats]
//!
//! Input file is raw little-endian fp32 in the graph input layout; output is
//! written the same way. Without `-i` a deterministic pseudo-random input is
//! generated so the model can be smoke-tested.

use std::path::PathBuf;

use rsrknn::onnx;
use rsrknn::program::{compile_with_input_values, Tensor};

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, Ordering};

const POOL_SLOTS: usize = 256;
const POOL_MIN: usize = 32 * 1024;
const POOL_MAX_TOTAL: usize = 512 * 1024 * 1024;

struct RawPool {
    ptrs: [*mut u8; POOL_SLOTS],
    sizes: [usize; POOL_SLOTS],
    aligns: [usize; POOL_SLOTS],
}

static mut RAW_POOL: RawPool = RawPool {
    ptrs: [std::ptr::null_mut(); POOL_SLOTS],
    sizes: [0; POOL_SLOTS],
    aligns: [0; POOL_SLOTS],
};
static POOL_LOCK: AtomicBool = AtomicBool::new(false);
static mut POOL_TOTAL: usize = 0;

struct CachingAlloc;

impl CachingAlloc {
    #[inline]
    fn lock() {
        while POOL_LOCK
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }
    #[inline]
    fn unlock() {
        POOL_LOCK.store(false, Ordering::Release);
    }
}

unsafe impl GlobalAlloc for CachingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= POOL_MIN {
            Self::lock();
            let pool = unsafe { &mut *std::ptr::addr_of_mut!(RAW_POOL) };
            let mut found = None;
            for i in 0..POOL_SLOTS {
                if !pool.ptrs[i].is_null()
                    && pool.sizes[i] == layout.size()
                    && pool.aligns[i] == layout.align()
                {
                    found = Some((i, pool.ptrs[i], pool.sizes[i]));
                    pool.ptrs[i] = std::ptr::null_mut();
                    break;
                }
            }
            if let Some((_, p, sz)) = found {
                unsafe {
                    let tot = &mut *std::ptr::addr_of_mut!(POOL_TOTAL);
                    *tot = tot.saturating_sub(sz);
                }
                Self::unlock();
                return p;
            }
            Self::unlock();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() >= POOL_MIN {
            Self::lock();
            let pool = unsafe { &mut *std::ptr::addr_of_mut!(RAW_POOL) };
            let tot = unsafe { &mut *std::ptr::addr_of_mut!(POOL_TOTAL) };
            if *tot + layout.size() <= POOL_MAX_TOTAL {
                let mut slot = None;
                for i in 0..POOL_SLOTS {
                    if pool.ptrs[i].is_null() {
                        slot = Some(i);
                        break;
                    }
                }
                if let Some(i) = slot {
                    pool.ptrs[i] = ptr;
                    pool.sizes[i] = layout.size();
                    pool.aligns[i] = layout.align();
                    *tot += layout.size();
                    Self::unlock();
                    return;
                }
            }
            Self::unlock();
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CachingAlloc = CachingAlloc;

use rsrknn::Device;

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rsrknn-run: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_path: Option<PathBuf> = None;
    let mut input_path: Option<PathBuf> = None;
    let mut named_inputs: Vec<(String, PathBuf)> = Vec::new();
    let mut output_path: Option<PathBuf> = None;
    let mut repeats: usize = 1;
    let mut bench = false;
    let mut packed = false;
    let mut input_dims: std::collections::HashMap<String, Vec<usize>> =
        std::collections::HashMap::new();
    let mut const_inputs: std::collections::HashMap<String, Vec<f32>> =
        std::collections::HashMap::new();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--input" => {
                i += 1;
                let a = &args[i];
                if let Some((name, path)) = a.split_once('=') {
                    named_inputs.push((name.to_string(), PathBuf::from(path)));
                } else {
                    input_path = Some(PathBuf::from(a));
                }
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(&args[i]));
            }
            "-n" | "--repeats" => {
                i += 1;
                repeats = args[i].parse().map_err(|_| "bad -n")?;
            }
            "--input-dims" | "--shape" => {
                i += 1;
                let a = args.get(i).ok_or("missing --input-dims value")?;
                let (name, dims_s) = a
                    .split_once('=')
                    .ok_or("--input-dims expects name=d0,d1,...")?;
                let dims: Result<Vec<usize>, _> = dims_s
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(|x| x.parse::<usize>())
                    .collect();
                let dims = dims.map_err(|_| "bad --input-dims shape")?;
                input_dims.insert(name.to_string(), dims);
            }
            "--const-input" | "--input-values" => {
                i += 1;
                let a = args.get(i).ok_or("missing --const-input value")?;
                let (name, vals_s) = a
                    .split_once('=')
                    .ok_or("--const-input expects name=v0,v1,...")?;
                let vals: Result<Vec<f32>, _> = vals_s
                    .split(',')
                    .filter(|x| !x.is_empty())
                    .map(|x| x.parse::<f32>())
                    .collect();
                let vals = vals.map_err(|_| "bad --const-input values")?;
                const_inputs.insert(name.to_string(), vals);
            }
            "--bench" => bench = true,
            "--packed" => packed = true,
            other => {
                if model_path.is_none() {
                    model_path = Some(PathBuf::from(other));
                }
            }
        }
        i += 1;
    }
    let model_path = model_path.ok_or(
        "usage: rsrknn-run model.onnx [-i [name=]in.f32] [-o out.f32] [-n N] [--bench] [--packed] [--input-dims name=d0,d1,...] [--const-input name=v0,v1,...]",
    )?;

    let data = std::fs::read(&model_path).map_err(|e| format!("read {}: {e}", model_path.display()))?;
    let model = onnx::parse_model(&data).map_err(|e| format!("parse {}: {e}", model_path.display()))?;
    let prog = compile_with_input_values(&model, &input_dims, &const_inputs)
        .map_err(|e| e.to_string())?;
    println!(
        "model: {} layers, input {:?}, outputs {:?}",
        prog.layers.len(),
        prog.input_dims,
        prog.outputs
    );

    let read_f32 = |p: &PathBuf| -> Result<Vec<f32>, String> {
        let bytes = std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };

    let mut input_map: std::collections::HashMap<String, Tensor> = std::collections::HashMap::new();
    for (name, dims) in &prog.inputs {
        let data = if let Some((_n, p)) = named_inputs.iter().find(|(n, _)| n == name) {
            read_f32(p)?
        } else if let Some(p) = &input_path {
            if name == &prog.input_name {
                read_f32(p)?
            } else {
                vec![0.0; dims.iter().product()]
            }
        } else if name == &prog.input_name {
            let n: usize = dims.iter().product();
            let mut s: u64 = 0x1234_5678_9abc_def0;
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s % 2001) as f32 - 1000.0) / 1000.0
                })
                .collect()
        } else {
            vec![0.0; dims.iter().product()]
        };
        input_map.insert(
            name.clone(),
            Tensor {
                dims: dims.clone(),
                data,
            },
        );
    }

    let dev = Device::open_default().map_err(|e| format!("open npu: {e}"))?;

    let mut out: Option<Vec<Tensor>> = None;
    let mut packed = packed;
    if packed && prog.outputs.len() != 1 {
        return Err("--packed requires a single-output model".to_string());
    }
    if packed {
        // one untimed run to build the int8 plan and produce packed input
        let _ = prog.run_map(&dev, &input_map).map_err(|e| format!("run: {e}"))?;
        let pb = prog
            .int8_input_snapshot()
            .ok_or_else(|| "packed input unavailable (plan is not ARGB int8)".to_string())?;
        prog.prepare_packed_argb_input(&pb)
            .map_err(|e| format!("prepare packed: {e}"))?;
    } else if repeats > 1 {
        // one untimed warm-up run (lazy plan build, caches)
        let _ = prog.run_map(&dev, &input_map).map_err(|e| format!("run: {e}"))?;
    }
    if packed && repeats == 0 {
        packed = false;
    }
    let mut prealloc: Vec<Tensor> = if packed {
        Vec::new()
    } else {
        prog.outputs
            .iter()
            .map(|(_, d)| Tensor {
                dims: d.clone(),
                data: vec![0.0; d.iter().product()],
            })
            .collect()
    };
    let t0 = std::time::Instant::now();
    if packed {
        for _ in 0..repeats {
            out = Some(vec![
                prog.run_prefilled(&dev)
                    .map_err(|e| format!("run prefilled: {e}"))?
            ]);
        }
    } else {
        for _ in 0..repeats {
            prog.run_map_multi_into(&dev, &input_map, &mut prealloc)
                .map_err(|e| format!("run: {e}"))?;
        }
        out = Some(prealloc);
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let outs = out.unwrap();
    if outs.len() == 1 {
        let out = &outs[0];
        println!(
            "{}: {:.1} ms ({} run(s)), output {:?}, first values {:?}",
            if bench { "bench" } else { "run" },
            ms / repeats as f64,
            repeats,
            out.dims,
            &out.data[..out.data.len().min(8)]
        );
    } else {
        println!(
            "{}: {:.1} ms ({} run(s)), {} outputs {:?}",
            if bench { "bench" } else { "run" },
            ms / repeats as f64,
            repeats,
            outs.len(),
            outs.iter().map(|o| o.dims.clone()).collect::<Vec<_>>()
        );
        for (i, out) in outs.iter().enumerate() {
            println!(
                "  out {i}: dims {:?}, first values {:?}",
                out.dims,
                &out.data[..out.data.len().min(8)]
            );
        }
    }

    if let Some(p) = &output_path {
        for (i, out) in outs.iter().enumerate() {
            let path = if outs.len() == 1 {
                p.clone()
            } else {
                PathBuf::from(format!("{}.{i}", p.display()))
            };
            let mut bytes = Vec::with_capacity(out.data.len() * 4);
            for v in &out.data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(&path, &bytes)
                .map_err(|e| format!("write {}: {e}", path.display()))?;
            println!("wrote {} ({} bytes)", path.display(), bytes.len());
        }
    }
    Ok(())
}
