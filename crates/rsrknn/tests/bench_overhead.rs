use rsrknn::ops::conv::{conv2d_f16, Conv2dShape};
use rsrknn::Device;

static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn overhead() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().unwrap();

    let t0 = std::time::Instant::now();
    for _ in 0..100 {
        let b = dev.alloc(64 * 1024, rsrknn::ioctl::RKNPU_MEM_NON_CONTIGUOUS | rsrknn::ioctl::RKNPU_MEM_CACHEABLE | rsrknn::ioctl::RKNPU_MEM_IOMMU).unwrap();
        drop(b);
    }
    println!("100 allocs+frees: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        dev.reset().unwrap();
    }
    println!("20 resets: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // small conv, single tile
    let s = Conv2dShape::valid(32, 8, 8, 32, 3, 3);
    let input = vec![0u16; s.in_c * s.in_h * s.in_w];
    let weight = vec![0u16; s.weight_len()];
    let t0 = std::time::Instant::now();
    for _ in 0..10 {
        conv2d_f16(&dev, s, &input, &weight).unwrap();
    }
    println!("10 small convs (32ch 8x8 k3): {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);

    // depthwise block-like: 32 ch 7x7 k5
    let s = Conv2dShape {
        groups: 32,
        pad_top: 2, pad_right: 2, pad_bottom: 2, pad_left: 2,
        ..Conv2dShape::valid(32, 7, 7, 32, 5, 5)
    };
    let input = vec![0u16; s.in_c * s.in_h * s.in_w];
    let weight = vec![0u16; s.weight_len()];
    let t0 = std::time::Instant::now();
    for _ in 0..10 {
        conv2d_f16(&dev, s, &input, &weight).unwrap();
    }
    println!("10 dw convs (32ch 7x7 k5): {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
}
