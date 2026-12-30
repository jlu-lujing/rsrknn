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
use rsrknn::program::{compile, Tensor};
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
    let mut output_path: Option<PathBuf> = None;
    let mut repeats: usize = 1;
    let mut bench = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-i" | "--input" => {
                i += 1;
                input_path = Some(PathBuf::from(&args[i]));
            }
            "-o" | "--output" => {
                i += 1;
                output_path = Some(PathBuf::from(&args[i]));
            }
            "-n" | "--repeats" => {
                i += 1;
                repeats = args[i].parse().map_err(|_| "bad -n")?;
            }
            "--bench" => bench = true,
            other => {
                if model_path.is_none() {
                    model_path = Some(PathBuf::from(other));
                }
            }
        }
        i += 1;
    }
    let model_path = model_path.ok_or("usage: rsrknn-run model.onnx [-i in.f32] [-o out.f32] [-n N] [--bench]")?;

    let data = std::fs::read(&model_path).map_err(|e| format!("read {}: {e}", model_path.display()))?;
    let model = onnx::parse_model(&data).map_err(|e| format!("parse {}: {e}", model_path.display()))?;
    let prog = compile(&model).map_err(|e| e.to_string())?;
    println!(
        "model: {} layers, input {:?}, output {:?}",
        prog.layers.len(),
        prog.input_dims,
        prog.output_dims
    );

    let input: Vec<f32> = match &input_path {
        Some(p) => {
            let bytes = std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
            bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        }
        None => {
            let n: usize = prog.input_dims.iter().product();
            let mut s: u64 = 0x1234_5678_9abc_def0;
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s % 2001) as f32 - 1000.0) / 1000.0
                })
                .collect()
        }
    };

    let dev = Device::open_default().map_err(|e| format!("open npu: {e}"))?;
    let tensor = Tensor {
        dims: prog.input_dims.clone(),
        data: input,
    };

    let mut out = None;
    let t0 = std::time::Instant::now();
    for _ in 0..repeats {
        out = Some(prog.run(&dev, &tensor).map_err(|e| format!("run: {e}"))?);
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let out = out.unwrap();
    println!(
        "{}: {:.1} ms ({} run(s)), output {:?}, first values {:?}",
        if bench { "bench" } else { "run" },
        ms / repeats as f64,
        repeats,
        out.dims,
        &out.data[..out.data.len().min(8)]
    );

    if let Some(p) = &output_path {
        let mut bytes = Vec::with_capacity(out.data.len() * 4);
        for v in &out.data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(p, &bytes).map_err(|e| format!("write {}: {e}", p.display()))?;
        println!("wrote {} ({} bytes)", p.display(), bytes.len());
    }
    Ok(())
}
