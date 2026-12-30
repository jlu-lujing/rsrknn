use rsrknn::ioctl::*;
use rsrknn::Device;

/// Tests share one NPU device: serialize them (cargo runs tests in parallel).
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn detect_device() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open rknpu device");
    let info = dev.info().expect("device info");
    println!("{info:#?}");
    println!("driver_version_tuple = {:?}", info.driver_version_tuple());
    assert!(info.name.to_lowercase().contains("rknpu"), "name = {}", info.name);
    assert!(info.driver_version > 0);
}

#[test]
fn buffer_roundtrip() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open rknpu device");
    // Cacheable + IOMMU is the layout the vendor kernel driver syncs cleanly.
    let mut buf = dev
        .alloc(
            4096,
            RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU,
        )
        .expect("alloc buffer");
    println!(
        "handle={} obj_addr={:#x} dma_addr={:#x} size={}",
        buf.handle(),
        buf.obj_addr(),
        buf.dma_addr(),
        buf.size()
    );
    assert_ne!(buf.obj_addr(), 0);
    assert_ne!(buf.dma_addr(), 0);

    for (i, b) in buf.as_mut_slice().iter_mut().enumerate() {
        *b = (i % 251) as u8;
    }
    assert_eq!(buf.as_slice()[0], 0);
    assert_eq!(buf.as_slice()[250], 250);
    assert_eq!(buf.as_slice()[251], 0);

    // Exercise the cache-maintenance ioctl path too.
    buf.sync_to_device().expect("sync to device");
    buf.sync_from_device().expect("sync from device");
    assert_eq!(buf.as_slice()[123], 123);
}

#[test]
fn flags_matrix() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open rknpu device");
    let cases: &[(&str, u32)] = &[
        ("non_cacheable", RKNPU_MEM_NON_CACHEABLE),
        ("cacheable", RKNPU_MEM_CACHEABLE),
        ("cacheable|iommu", RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU),
        (
            "non_contig|cacheable|iommu",
            RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU,
        ),
        (
            "kernel_mapping|non_contig|cacheable|iommu",
            RKNPU_MEM_KERNEL_MAPPING
                | RKNPU_MEM_NON_CONTIGUOUS
                | RKNPU_MEM_CACHEABLE
                | RKNPU_MEM_IOMMU,
        ),
        ("kernel_mapping|non_cacheable", RKNPU_MEM_KERNEL_MAPPING),
    ];
    for (name, flags) in cases {
        let res = dev.alloc(4096, *flags);
        match res {
            Ok(mut b) => {
                b.as_mut_slice()[0] = 0x5a;
                let sync = b.sync_to_device();
                println!(
                    "{name}: flags={flags:#x} ok handle={} obj={:#x} dma={:#x} sync={:?}",
                    b.handle(),
                    b.obj_addr(),
                    b.dma_addr(),
                    sync
                );
            }
            Err(e) => println!("{name}: flags={flags:#x} FAILED: {e}"),
        }
    }
}

#[test]
fn actions() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::open_default().expect("open rknpu device");
    println!("driver_version = {}", dev.driver_version().unwrap());
    println!("hw_version = {:#x}", dev.hw_version().unwrap());
    println!("iommu_enabled = {:?}", dev.iommu_enabled());
    println!("freq = {:?}", dev.freq());
    println!("total_sram = {:?}", dev.total_sram_size());
    println!("free_sram = {:?}", dev.free_sram_size());
    println!("reset = {:?}", dev.reset());
}
