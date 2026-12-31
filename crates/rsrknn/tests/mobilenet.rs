use rsrknn::onnx;
use rsrknn::program::{compile, Program, Tensor};
use rsrknn::Device;
use std::path::PathBuf;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn find_model() -> Option<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(p) = std::env::var("MOBILENET_ONNX") {
        cands.push(PathBuf::from(p));
    }
    cands.push(PathBuf::from("../../../rknn-test/models/mobilenetv2-12.onnx"));
    cands.push(PathBuf::from("/home/pi/projects/rknn-test/models/mobilenetv2-12.onnx"));
    cands.into_iter().find(|p| p.exists())
}

pub fn find_model_pub() -> Option<PathBuf> {
    find_model()
}

pub fn demo_input() -> Vec<f32> {
    // Deterministic pseudo-random input in [-1, 1], 1x3x224x224.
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
fn mobilenetv2_compile() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = find_model() else {
        eprintln!("mobilenetv2-12.onnx not found, skipping");
        return;
    };
    let data = std::fs::read(&path).expect("read model");
    let model = onnx::parse_model(&data).expect("parse onnx");
    println!(
        "graph: {} nodes, {} initializers, inputs {:?}",
        model.graph.nodes.len(),
        model.graph.initializers.len(),
        model.graph.inputs.iter().map(|i| (&i.name, &i.dims)).collect::<Vec<_>>()
    );
    let prog: Program = compile(&model).expect("compile");
    println!(
        "program: {} layers, input {} {:?}, output {} {:?}",
        prog.layers.len(),
        prog.input_name,
        prog.input_dims,
        prog.output_name,
        prog.output_dims
    );
    assert_eq!(prog.input_dims, vec![1, 3, 224, 224]);
    assert_eq!(prog.output_dims, vec![1, 1000]);
    let mut counts = std::collections::BTreeMap::new();
    for l in &prog.layers {
        let name = match &l.op {
            rsrknn::program::LayerOp::Conv { shape, .. } => {
                if shape.is_depthwise() {
                    "depthwise_conv"
                } else {
                    "conv"
                }
            }
            rsrknn::program::LayerOp::Clip { .. } => "clip",
            rsrknn::program::LayerOp::Eltwise { .. } => "eltwise",
            rsrknn::program::LayerOp::MaxPool { .. } => "maxpool",
            rsrknn::program::LayerOp::Concat { .. } => "concat",
            rsrknn::program::LayerOp::Cpu { .. } => "cpu",
            rsrknn::program::LayerOp::GlobalAveragePool => "gap",
            rsrknn::program::LayerOp::Gemm { .. } => "gemm",
            rsrknn::program::LayerOp::Reshape { .. } => "reshape",
        };
        *counts.entry(name).or_insert(0usize) += 1;
    }
    println!("layer counts: {counts:?}");
}

#[test]
fn mobilenetv2_run() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(path) = find_model() else {
        eprintln!("mobilenetv2-12.onnx not found, skipping");
        return;
    };
    let data = std::fs::read(&path).expect("read model");
    let model = onnx::parse_model(&data).expect("parse onnx");
    let prog = compile(&model).expect("compile");

    let dev = Device::open_default().expect("open npu");
    let input = Tensor {
        dims: vec![1, 3, 224, 224],
        data: demo_input(),
    };
    let t0 = std::time::Instant::now();
    let out = prog.run(&dev, &input).expect("run");
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    println!("mobilenet run: {:.1} ms, dims {:?}", ms, out.dims);
    assert_eq!(out.dims, vec![1, 1000]);
    if let Some(packed) = prog.int8_input_snapshot() {
        let out_p = prog
            .run_packed_argb(&dev, &packed)
            .expect("packed argb run");
        assert_eq!(out_p.data, out.data, "packed input path must match f32 path");
        prog.prepare_packed_argb_input(&packed)
            .expect("prepare packed");
        let out_q = prog.run_prefilled(&dev).expect("prefilled run");
        assert_eq!(out_q.data, out.data, "prefilled input path must match");
    }
    // top-5
    let mut idx: Vec<usize> = (0..1000).collect();
    idx.sort_by(|&a, &b| out.data[b].partial_cmp(&out.data[a]).unwrap());
    println!(
        "top5: {:?}",
        &idx[..5]
            .iter()
            .map(|&i| (i, (out.data[i] * 1000.0).round() / 1000.0))
            .collect::<Vec<_>>()
    );
    assert!(out.data.iter().all(|v| v.is_finite()), "non-finite output");

    // Optional reference logits produced by ONNX Runtime for the same input.
    let ref_path = std::path::Path::new("/tmp/mobilenet_ref.bin");
    if let Ok(bytes) = std::fs::read(ref_path) {
        let reference: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(reference.len(), 1000);
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        let mut max_diff = 0f32;
        let mut max_ref = 0f32;
        for (a, b) in out.data.iter().zip(reference.iter()) {
            dot += (*a as f64) * (*b as f64);
            na += (*a as f64) * (*a as f64);
            nb += (*b as f64) * (*b as f64);
            max_diff = max_diff.max((a - b).abs());
            max_ref = max_ref.max(b.abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let top_ours = idx[0];
        let top_ref = reference
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        println!(
            "vs onnxruntime: cosine={cos:.5} max_diff={max_diff:.3} max_ref={max_ref:.3} top1 ours={top_ours} ref={top_ref}"
        );
        assert!(cos > 0.99, "cosine similarity too low: {cos}");
    } else {
        println!("no /tmp/mobilenet_ref.bin reference, skipping accuracy check");
    }
}
