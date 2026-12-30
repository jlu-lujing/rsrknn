use rsrknn::onnx;
use rsrknn::program::{compile, LayerOp, Tensor};
use rsrknn::Device;

use std::path::PathBuf;

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn find_model_pub() -> Option<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(p) = std::env::var("MOBILENET_ONNX") {
        cands.push(PathBuf::from(p));
    }
    cands.push(PathBuf::from("../../../rknn-test/models/mobilenetv2-12.onnx"));
    cands.push(PathBuf::from("/home/pi/projects/rknn-test/models/mobilenetv2-12.onnx"));
    cands.into_iter().find(|p| p.exists())
}

fn demo_input() -> Vec<f32> {
    let n = 3 * 224 * 224;
    let mut s: u64 = 0x1234_5678_9abc_def0;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push(((s % 2001) as f32 - 1000.0) / 1000.0);
    }
    out
}

#[test]
fn compare_layers() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = find_model_pub().expect("model");
    let data = std::fs::read(&path).unwrap();
    let model = onnx::parse_model(&data).unwrap();
    let prog = compile(&model).unwrap();
    let dev = Device::open_default().unwrap();
    let input = Tensor {
        dims: vec![1, 3, 224, 224],
        data: demo_input(),
    };
    let mut first_bad = None;
    let mut times: Vec<(f64, usize, String)> = Vec::new();
    let mut last = std::time::Instant::now();
    let out = prog
        .run_observed(&dev, &input, |idx, layer, t| {
            let now = std::time::Instant::now();
            times.push((last.elapsed().as_secs_f64() * 1e3, idx, layer.output.clone()));
            last = now;
            let ref_path = format!("/tmp/mn_ref/{}.bin", layer.output);
            let Ok(bytes) = std::fs::read(&ref_path) else { return };
            let reference: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            if reference.len() != t.data.len() {
                println!("layer {idx} {}: len mismatch {} vs {}", layer.output, t.data.len(), reference.len());
                return;
            }
            let (mut dot, mut na, mut nb, mut maxd) = (0f64, 0f64, 0f64, 0f32);
            for (a, b) in t.data.iter().zip(reference.iter()) {
                dot += (*a as f64) * (*b as f64);
                na += (*a as f64) * (*a as f64);
                nb += (*b as f64) * (*b as f64);
                maxd = maxd.max((a - b).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            let opname = match &layer.op {
                LayerOp::Conv { .. } => "conv",
                LayerOp::Clip { .. } => "clip",
                LayerOp::Eltwise { .. } => "eltwise",
                LayerOp::MaxPool { .. } => "maxpool",
                LayerOp::Concat { .. } => "concat",
                LayerOp::Cpu { .. } => "cpu",
                LayerOp::GlobalAveragePool => "gap",
                LayerOp::Gemm { .. } => "gemm",
                LayerOp::Reshape { .. } => "reshape",
            };
            if cos < 0.999 || maxd > 0.05 {
                println!("layer {idx} {} {opname}: cos={cos:.5} max_diff={maxd:.4} dims={:?}", layer.output, t.dims);
                if first_bad.is_none() {
                    first_bad = Some(idx);
                }
            } else if idx < 12 {
                println!("layer {idx} {} {opname}: ok cos={cos:.6} max_diff={maxd:.5}", layer.output);
            }
        })
        .expect("run");
    times.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("slowest layers (ms, idx, out):");
    for (ms, idx, name) in times.iter().take(12) {
        println!("  {ms:8.1} ms  layer {idx} {name}");
    }
    let total: f64 = times.iter().map(|t| t.0).sum();
    println!("total layer time: {total:.0} ms over {} layers", times.len());
    println!("done: {} logits, first_bad={first_bad:?}", out.data.len());
}
