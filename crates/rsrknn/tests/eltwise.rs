use rsrknn::half::{from_f32, to_f32};
use rsrknn::ops::eltwise::{add_f16, eltwise_f16, EltwiseOp};
use rsrknn::Device;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn h(x: f32) -> u16 {
    from_f32(x)
}

fn pseudo_random(len: usize, seed: u64) -> Vec<u16> {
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
fn add_small() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    let a: Vec<u16> = [1.0f32, 2.0, 3.0, -1.0, 0.5, 0.25, 0.0, -2.0].iter().map(|&x| h(x)).collect();
    let b: Vec<u16> = [4.0f32, 5.0, 6.0, 1.0, 0.5, 0.25, 0.0, 2.0].iter().map(|&x| h(x)).collect();
    let got = add_f16(&dev, &a, &b).unwrap();
    let want: Vec<u16> = [5.0f32, 7.0, 9.0, 0.0, 1.0, 0.5, 0.0, 0.0].iter().map(|&x| h(x)).collect();
    println!(
        "add_small got={:?}",
        got.iter().map(|&x| to_f32(x)).collect::<Vec<_>>()
    );
    assert_eq!(got, want);
}

#[test]
fn ops_random() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open");
    for n in [8usize, 64, 1000, 3136] {
        let a = pseudo_random(n, 0x1111 + n as u64);
        let b = pseudo_random(n, 0x2222 + n as u64);
        for op in [EltwiseOp::Add, EltwiseOp::Sub, EltwiseOp::Mul, EltwiseOp::Max] {
            let got = eltwise_f16(&dev, op, &a, &b).unwrap();
            let mut bad = 0;
            for i in 0..n {
                let (x, y) = (to_f32(a[i]), to_f32(b[i]));
                let want = match op {
                    EltwiseOp::Add => x + y,
                    EltwiseOp::Sub => x - y,
                    EltwiseOp::Mul => x * y,
                    EltwiseOp::Max => x.max(y),
                };
                if (to_f32(got[i]) - want).abs() > 1e-3 {
                    if bad < 4 {
                        println!("  op={op:?} n={n} i={i}: got={} want={}", to_f32(got[i]), want);
                    }
                    bad += 1;
                }
            }
            println!("op={op:?} n={n}: bad={bad}");
            assert_eq!(bad, 0, "op={op:?} n={n}");
        }
    }
}
