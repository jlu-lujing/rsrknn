use rsrknn::onnx;
use rsrknn::program::{compile, Tensor};
use rsrknn::Device;
use std::collections::HashMap;

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn load_refs(path: &str) -> HashMap<String, Vec<f32>> {
    let bytes = std::fs::read(path).expect("read ref bin");
    let mut off = 0usize;
    let rd_u32 = |off: &mut usize| -> u32 {
        let v = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
        *off += 4;
        v
    };
    let n = rd_u32(&mut off) as usize;
    let mut map = HashMap::new();
    for _ in 0..n {
        let klen = rd_u32(&mut off) as usize;
        let key = String::from_utf8(bytes[off..off + klen].to_vec()).unwrap();
        off += klen;
        let numel = rd_u32(&mut off) as usize;
        let mut data = Vec::with_capacity(numel);
        for _ in 0..numel {
            data.push(f32::from_le_bytes(
                bytes[off..off + 4].try_into().unwrap(),
            ));
            off += 4;
        }
        map.insert(key, data);
    }
    map
}

fn gen_input() -> Vec<f32> {
    // Same RNG as the generator: np.random.default_rng(7).normal(0,1,(1,4,8,8))
    // reproduced with a PCG64-compatible stream is overkill; instead read the
    // reference's "x" entry which stores the input.
    let refs = load_refs("/tmp/rsrknn_ops_ref.bin");
    refs["x"].clone()
}

#[test]
fn onnx_ops_chain() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !std::path::Path::new("/tmp/rsrknn_ops.onnx").exists()
        || !std::path::Path::new("/tmp/rsrknn_ops_ref.bin").exists()
    {
        eprintln!("rsrknn_ops fixtures missing (run scripts/gen_fixtures.py), skipping");
        return;
    }
    let data = std::fs::read("/tmp/rsrknn_ops.onnx").expect("read model");
    let model = onnx::parse_model(&data).expect("parse");
    let prog = compile(&model).expect("compile");
    println!("layers: {}", prog.layers.len());
    for l in &prog.layers {
        println!("  {} -> {:?}", l.output, prog.shapes.get(&l.output));
    }
    let dev = Device::open_default().expect("open");
    let x = gen_input();
    let out = prog
        .run(
            &dev,
            &Tensor {
                dims: vec![1, 4, 8, 8],
                data: x.clone(),
            },
        )
        .expect("run");
    let refs = load_refs("/tmp/rsrknn_ops_ref.bin");
    let want = &refs["y"];
    assert_eq!(out.data.len(), want.len());
    let mut maxd = 0f32;
    for (a, b) in out.data.iter().zip(want.iter()) {
        maxd = maxd.max((a - b).abs());
    }
    println!("y: ours={:?} ref={:?} max_diff={maxd}", &out.data[..4], &want[..4]);
    assert!(maxd < 0.05, "y max_diff={maxd}");
}

#[test]
fn onnx_ops_intermediates() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !std::path::Path::new("/tmp/rsrknn_ops.onnx").exists()
        || !std::path::Path::new("/tmp/rsrknn_ops_ref.bin").exists()
    {
        eprintln!("rsrknn_ops fixtures missing (run scripts/gen_fixtures.py), skipping");
        return;
    }
    let data = std::fs::read("/tmp/rsrknn_ops.onnx").expect("read model");
    let model = onnx::parse_model(&data).expect("parse");
    let prog = compile(&model).expect("compile");
    let dev = Device::open_default().expect("open");
    let refs = load_refs("/tmp/rsrknn_ops_ref.bin");
    let x = refs["x"].clone();
    let mut got: HashMap<String, Vec<f32>> = HashMap::new();
    prog.run_observed(&dev, &Tensor { dims: vec![1, 4, 8, 8], data: x }, |_, layer, t| {
        got.insert(layer.output.clone(), t.data.clone());
    })
    .expect("run");
    let mut worst = (0f32, String::new());
    for (name, want) in &refs {
        if name == "x" || name == "y" {
            continue;
        }
        let Some(g) = got.get(name) else {
            println!("{name}: missing");
            continue;
        };
        if g.len() != want.len() {
            println!("{name}: len {} vs {}", g.len(), want.len());
            continue;
        }
        let mut maxd = 0f32;
        for (a, b) in g.iter().zip(want.iter()) {
            maxd = maxd.max((a - b).abs());
        }
        if maxd > worst.0 {
            worst = (maxd, name.to_string());
        }
        println!("{name}: max_diff={maxd:.5}");
    }
    println!("worst: {} = {:.5}", worst.1, worst.0);
    assert!(worst.0 < 0.05, "worst {} = {}", worst.1, worst.0);
}
