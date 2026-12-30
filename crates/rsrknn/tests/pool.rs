use rsrknn::half::{from_f32, to_f32};
use rsrknn::ops::pool::{pool_f16, PoolMethod, PoolShape};
use rsrknn::Device;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn h(x: f32) -> u16 {
    from_f32(x)
}

fn reference(shape: &PoolShape, method: PoolMethod, input: &[u16]) -> Vec<u16> {
    let (pt, _pr, _pb, pl) = shape.padding;
    let mut out = vec![h(0.0); shape.out_h * shape.out_w * 8];
    for oy in 0..shape.out_h {
        for ox in 0..shape.out_w {
            for c in 0..shape.channels {
                let mut acc = 0f32;
                let mut best = f32::NEG_INFINITY;
                let mut worst = f32::INFINITY;
                for ky in 0..shape.kernel_h {
                    for kx in 0..shape.kernel_w {
                        let iy = (oy * shape.stride_h + ky) as isize - pt as isize;
                        let ix = (ox * shape.stride_w + kx) as isize - pl as isize;
                        if iy < 0
                            || ix < 0
                            || iy >= shape.in_h as isize
                            || ix >= shape.in_w as isize
                        {
                            // avg counts padding as 0; max/min ignore it
                            continue;
                        }
                        let idx = ((iy as usize * shape.in_w + ix as usize) * 8) + c;
                        let v = to_f32(input[idx]);
                        acc += v;
                        if v > best {
                            best = v;
                        }
                        if v < worst {
                            worst = v;
                        }
                    }
                }
                let val = match method {
                    PoolMethod::Average => acc / (shape.kernel_h * shape.kernel_w) as f32,
                    PoolMethod::Max => best,
                    PoolMethod::Min => worst,
                };
                out[(oy * shape.out_w + ox) * 8 + c] = h(val);
            }
        }
    }
    out
}

fn run_case(name: &str, shape: PoolShape, method: PoolMethod, input: &[u16], atol: f32) {
    let dev = Device::open_default().expect("open");
    let got = pool_f16(&dev, shape, method, input).expect("pool_f16");
    let want = reference(&shape, method, input);
    let mut max_diff = 0f32;
    let mut bad = 0;
    for (g, w) in got.iter().zip(want.iter()) {
        let d = (to_f32(*g) - to_f32(*w)).abs();
        if d > max_diff {
            max_diff = d;
        }
        if d > atol {
            bad += 1;
        }
    }
    if bad > 0 {
        let mut shown = 0;
        for oy in 0..shape.out_h {
            for ox in 0..shape.out_w {
                for c in 0..shape.channels {
                    let i = (oy * shape.out_w + ox) * 8 + c;
                    let d = (to_f32(got[i]) - to_f32(want[i])).abs();
                    if d > atol && shown < 12 {
                        println!("  bad oy={oy} ox={ox} c={c} got={} want={}", to_f32(got[i]), to_f32(want[i]));
                        shown += 1;
                    }
                }
            }
        }
    }
    println!("{name}: bad={bad}/{} max_diff={max_diff}", got.len());
    assert_eq!(bad, 0, "{name}: max_diff={max_diff}");
}

#[test]
fn pool_basic() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let shape = PoolShape::valid(4, 4, 8, 2, 2, 1, 1);
    let mut input = vec![0u16; 4 * 4 * 8];
    for i in 0..input.len() {
        input[i] = h((i % 13) as f32 * 0.25 - 1.5);
    }
    run_case("avg 4x4 k2 s1", shape, PoolMethod::Average, &input, 0.0625);
    run_case("max 4x4 k2 s1", shape, PoolMethod::Max, &input, 0.0);
    run_case("min 4x4 k2 s1", shape, PoolMethod::Min, &input, 0.0);
}

#[test]
fn pool_global_and_pad() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // global average 3x5
    let shape = PoolShape::valid(3, 5, 8, 3, 5, 3, 5);
    let mut input = vec![0u16; 3 * 5 * 8];
    for i in 0..input.len() {
        input[i] = h((i % 17) as f32 * 0.125 - 1.0);
    }
    run_case("global avg 3x5", shape, PoolMethod::Average, &input, 0.0625);

    // max pool 16x16 k16 s16
    let shape = PoolShape::valid(16, 16, 8, 16, 16, 16, 16);
    let input: Vec<u16> = (0..16 * 16 * 8).map(|i| h((i % 1000) as f32)).collect();
    run_case("max 16x16 k16 s16", shape, PoolMethod::Max, &input, 0.0);

    // padding 7: 8x8 -> 15x15, k8 s1
    let mut shape = PoolShape::valid(8, 8, 8, 8, 8, 1, 1);
    shape.out_h = 15;
    shape.out_w = 15;
    shape.padding = (7, 7, 7, 7);
    let input: Vec<u16> = (0..8 * 8 * 8).map(|i| h(((i % 23) as f32) * 0.5 - 5.0)).collect();
    run_case("max pad7 8x8->15x15", shape, PoolMethod::Max, &input, 0.0);
}
