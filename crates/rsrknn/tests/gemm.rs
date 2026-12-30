use rsrknn::half::{from_f32, to_f32};
use rsrknn::ops::gemm::gemm_f16;
use rsrknn::Device;

/// Tests share one NPU device: serialize them (cargo runs tests in parallel).
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn h(x: f32) -> u16 {
    from_f32(x)
}

fn reference(m: usize, n: usize, k: usize, a: &[u16], b: &[u16]) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0f32;
            for t in 0..k {
                acc += to_f32(a[i * k + t]) * to_f32(b[t * n + j]);
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn check(dev: &Device, m: usize, n: usize, k: usize, a: &[u16], b: &[u16], atol: f32) {
    let got = gemm_f16(dev, m, n, k, a, b).expect("gemm_f16");
    let want = reference(m, n, k, a, b);
    let mut max_diff = 0f32;
    for (g, w) in got.iter().zip(want.iter()) {
        max_diff = max_diff.max((g - w).abs());
    }
    println!("gemm {m}x{n}x{k}: max_diff={max_diff}");
    assert!(
        max_diff <= atol,
        "gemm {m}x{n}x{k}: max_diff={max_diff} got[..8]={:?} want[..8]={:?}",
        &got[..got.len().min(8)],
        &want[..want.len().min(8)]
    );
}

#[test]
fn known_values() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    // A = [[1],[2]], B = [[4,5]] -> [[4,5],[8,10]]
    let a = [h(1.0), h(2.0)];
    let b = [h(4.0), h(5.0)];
    let r = gemm_f16(&dev, 2, 2, 1, &a, &b).unwrap();
    println!("2x2x1: {r:?}");
    assert!((r[0] - 4.0).abs() < 1e-3);
    assert!((r[1] - 5.0).abs() < 1e-3);
    assert!((r[2] - 8.0).abs() < 1e-3);
    assert!((r[3] - 10.0).abs() < 1e-3);

    // A = [[1,2],[3,4]], B = [[5,6],[7,8]] -> [[19,22],[43,50]]
    let a = [h(1.0), h(2.0), h(3.0), h(4.0)];
    let b = [h(5.0), h(6.0), h(7.0), h(8.0)];
    let r = gemm_f16(&dev, 2, 2, 2, &a, &b).unwrap();
    println!("2x2x2: {r:?}");
    assert!((r[0] - 19.0).abs() < 1e-3);
    assert!((r[1] - 22.0).abs() < 1e-3);
    assert!((r[2] - 43.0).abs() < 1e-3);
    assert!((r[3] - 50.0).abs() < 1e-3);
}

fn pseudo_random(len: usize, seed: u64) -> Vec<u16> {
    // small exactly-representable fp16 values
    const VALS: [f32; 7] = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0];
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push(h(VALS[(s % 7) as usize]));
    }
    out
}

#[test]
fn random_shapes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    for (m, n, k) in [
        (2, 2, 2),
        (3, 5, 2),
        (5, 7, 3),
        (16, 16, 16),
        (32, 32, 32),
        (64, 48, 96),
        (128, 64, 64),
    ] {
        let a = pseudo_random(m * k, 0x1234_5678 + m as u64 * 17 + k as u64);
        let b = pseudo_random(k * n, 0x9e37_79b9 + n as u64 * 31 + k as u64);
        check(&dev, m, n, k, &a, &b, 0.05);
    }
}
