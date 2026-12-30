use rsrknn::onnx;
use rsrknn::program::{compile, LayerOp, Tensor};
use rsrknn::Device;

#[test]
fn bench_model_layers() {
    let path = std::env::var("MOBILENET_ONNX")
        .unwrap_or_else(|_| "/home/pi/projects/rknn-test/models/mobilenetv2-12.onnx".into());
    let data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(_) => return,
    };
    let model = onnx::parse_model(&data).unwrap();
    let prog = compile(&model).unwrap();
    let dev = Device::open_default().unwrap();
    let n: usize = prog.input_dims.iter().product();
    let input = Tensor {
        dims: prog.input_dims.clone(),
        data: (0..n).map(|i| ((i % 2001) as f32 - 1000.0) / 1000.0).collect(),
    };
    let names = |op: &LayerOp| match op {
        LayerOp::Conv { .. } => "conv",
        LayerOp::Clip { .. } => "clip",
        LayerOp::Eltwise { .. } => "eltwise",
        LayerOp::GlobalAveragePool => "gap",
        LayerOp::MaxPool { .. } => "maxpool",
        LayerOp::Concat { .. } => "concat",
        LayerOp::Gemm { .. } => "gemm",
        LayerOp::Reshape { .. } => "reshape",
        LayerOp::Cpu { .. } => "cpu",
    };
    for round in 0..2 {
        let mut times: Vec<(f64, usize, String, String)> = Vec::new();
        let mut last = std::time::Instant::now();
        let t0 = std::time::Instant::now();
        prog.run_observed(&dev, &input, |idx, layer, _t| {
            let ms = last.elapsed().as_secs_f64() * 1e3;
            times.push((ms, idx, layer.output.clone(), names(&layer.op).to_string()));
            last = std::time::Instant::now();
        })
        .unwrap();
        let total = t0.elapsed().as_secs_f64() * 1e3;
        if round == 1 {
            let mut bykind = std::collections::BTreeMap::<String, f64>::new();
            for (ms, _, _, k) in &times {
                *bykind.entry(k.clone()).or_default() += ms;
            }
            println!("total {total:.1} ms");
            for (k, v) in &bykind {
                println!("  {k}: {v:.1} ms");
            }
            times.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            for (ms, idx, name, kind) in times.iter().take(14) {
                println!("  {ms:7.2} ms layer {idx} {kind} {name}");
            }
        }
    }
}
