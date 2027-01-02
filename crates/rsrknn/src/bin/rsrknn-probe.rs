//! `rsrknn-probe` — inspect an rknpu DRM device, its memory paths and the
//! smallest kernels without depending on a model file.
//!
//! Usage:
//!   rsrknn-probe [--device /dev/dri/card1] [info] [mem] [gemm] [nodes]

use std::path::PathBuf;
use std::time::Instant;

use rsrknn::half::{from_f32, to_f32};
use rsrknn::ioctl::*;
use rsrknn::ops::conv::{conv2d_f16, Conv2dShape};
use rsrknn::ops::eltwise::{eltwise_f16, EltwiseOp};
use rsrknn::ops::gemm::gemm_f16;
use rsrknn::{Device, Soc};

fn h(x: f32) -> u16 {
    from_f32(x)
}

fn node_info(path: &PathBuf) -> Option<String> {
    match Device::open(path) {
        Ok(dev) => {
            let v = dev.drm_version().ok()?;
            let drv = dev.driver_version().ok();
            let hw = dev.hw_version().ok();
            Some(format!(
                "{}: name={:?} date={:?} version={}.{}.{} driver_version={:?} hw_version={:?} soc={}",
                path.display(),
                v.name,
                v.date,
                v.version_major,
                v.version_minor,
                v.version_patchlevel,
                drv,
                hw,
                dev.soc().name(),
            ))
        }
        Err(e) => Some(format!("{}: open failed: {e}", path.display())),
    }
}

fn cmd_nodes() {
    println!("device-tree compatible:");
    for path in [
        "/proc/device-tree/compatible",
        "/sys/firmware/devicetree/base/compatible",
    ] {
        if let Ok(bytes) = std::fs::read(path) {
            let parts: Vec<String> = bytes
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .collect();
            println!("  {path}: {}", parts.join(" "));
            break;
        }
    }
    println!("detected SoC: {}", Soc::detect().name());
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/dev/dri") {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with("card") || n.starts_with("renderD") {
                paths.push(e.path());
            }
        }
    }
    paths.sort();
    for p in paths {
        match node_info(&p) {
            Some(s) => println!("{s}"),
            None => println!("{}: DRM version query failed", p.display()),
        }
    }
}

fn cmd_info(dev: &Device) {
    println!("device path: {}", dev.path().display());
    println!("soc: {} cores={}", dev.soc().name(), dev.npu_cores());
    println!("pc_data_amount_scale: {}", dev.pc_data_amount_scale());
    println!("data_alloc_flags: {:#x}", dev.data_alloc_flags());
    println!("task_alloc_flags: {:#x}", dev.task_alloc_flags());
    match dev.info() {
        Ok(info) => println!("info: {info:#?}"),
        Err(e) => println!("info failed: {e}"),
    }
    println!("driver_version: {:?}", dev.driver_version());
    println!(
        "hw_version: {:?}",
        dev.hw_version().map(|v| format!("{v:#x}"))
    );
    println!("iommu_enabled: {:?}", dev.iommu_enabled());
    println!("freq: {:?}", dev.freq());
    println!("total_sram: {:?}", dev.total_sram_size());
    println!("free_sram: {:?}", dev.free_sram_size());
}

fn cmd_mem(dev: &Device) {
    let base = dev.data_alloc_flags();
    let cases: &[(&str, u32)] = &[
        ("NON_CACHEABLE", RKNPU_MEM_NON_CACHEABLE),
        ("CACHEABLE", RKNPU_MEM_CACHEABLE),
        ("cacheable|iommu", RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU),
        ("profile data flags", base),
        ("profile task flags", dev.task_alloc_flags()),
        (
            "non_contig|cacheable|iommu",
            RKNPU_MEM_NON_CONTIGUOUS | RKNPU_MEM_CACHEABLE | RKNPU_MEM_IOMMU,
        ),
    ];
    for (name, flags) in cases {
        let res = dev.alloc(4096, *flags);
        match res {
            Ok(mut b) => {
                let mut ok = true;
                let mut first_err = String::new();
                for (i, x) in b.as_mut_slice().iter_mut().enumerate() {
                    *x = (i % 251) as u8;
                }
                let s2 = b.sync_to_device();
                let s1 = b.sync_from_device();
                if let Err(e) = &s2 {
                    ok = false;
                    first_err = format!("to={e}");
                }
                if let Err(e) = &s1 {
                    ok = false;
                    first_err = format!("{first_err} from={e}");
                }
                let expect = [
                    (0usize, 0u8),
                    (123, 123),
                    (250, 250),
                    (251, 0),
                    (4095, (4095 % 251) as u8),
                ];
                for (idx, want) in expect {
                    if b.as_slice()[idx] != want {
                        ok = false;
                        first_err = format!(
                            "{first_err} readback[{idx}]={} want={want}",
                            b.as_slice()[idx]
                        );
                    }
                }
                println!(
                    "{name}: flags={flags:#x} OK handle={} obj={:#x} dma={:#x} size={} sync_ok={} {}",
                    b.handle(),
                    b.obj_addr(),
                    b.dma_addr(),
                    b.size(),
                    ok,
                    first_err
                );
                // A second write after sync should survive another roundtrip.
                b.as_mut_slice()[0] = 0x5a;
                if let Err(e) = b.sync_to_device() {
                    println!("  second sync_to_device failed: {e}");
                }
                if b.as_slice()[0] != 0x5a {
                    println!("  second roundtrip mismatch: {}", b.as_slice()[0]);
                }
            }
            Err(e) => println!("{name}: flags={flags:#x} FAILED: {e}"),
        }
    }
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

fn pseudo(len: usize, seed: u64) -> Vec<u16> {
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

fn cmd_gemm(dev: &Device, shapes_override: &[(usize, usize, usize)]) {
    let default_shapes = [
        (2, 2, 1),
        (4, 32, 64),
        (8, 32, 64),
        (6, 160, 80),
        (16, 64, 32),
        (64, 48, 96),
        (1, 32, 64),
        (3, 17, 33),
        (6, 80, 160),
        (100, 300, 300),
    ];
    let shapes: Vec<(usize, usize, usize)> = if shapes_override.is_empty() {
        default_shapes.to_vec()
    } else {
        shapes_override.to_vec()
    };
    for (m, n, k) in shapes {
        let a = pseudo(m * k, 0x1234_5678 + m as u64 * 17 + k as u64);
        let b = pseudo(k * n, 0x9e37_79b9 + n as u64 * 31 + k as u64);
        let want = reference(m, n, k, &a, &b);
        let t0 = Instant::now();
        match gemm_f16(dev, m, n, k, &a, &b) {
            Ok(got) => {
                let mut max_diff = 0f32;
                for (g, w) in got.iter().zip(want.iter()) {
                    max_diff = max_diff.max((g - w).abs());
                }
                let ok = max_diff <= 0.05;
                println!(
                    "gemm {m}x{n}x{k}: {} max_diff={max_diff:.6} elapsed={:?}",
                    if ok { "PASS" } else { "FAIL" },
                    t0.elapsed()
                );
                if !ok {
                    println!("  got[..min(16)]={:?}", &got[..got.len().min(16)]);
                    println!("  want[..min(16)]={:?}", &want[..want.len().min(16)]);
                }
            }
            Err(e) => println!("gemm {m}x{n}x{k}: ERROR {e}"),
        }
    }
}

fn cmd_eltwise(dev: &Device) {
    for n in [8usize, 64, 1000, 3136] {
        let a = pseudo(n, 0x1111 + n as u64);
        let b = pseudo(n, 0x2222 + n as u64);
        for op in [EltwiseOp::Add, EltwiseOp::Sub, EltwiseOp::Mul, EltwiseOp::Max] {
            let got = eltwise_f16(dev, op, &a, &b).expect("eltwise");
            let mut bad = 0usize;
            let mut max_diff = 0f32;
            for i in 0..n {
                let (x, y) = (to_f32(a[i]), to_f32(b[i]));
                let want = match op {
                    EltwiseOp::Add => x + y,
                    EltwiseOp::Sub => x - y,
                    EltwiseOp::Mul => x * y,
                    EltwiseOp::Max => x.max(y),
                };
                let d = (to_f32(got[i]) - want).abs();
                max_diff = max_diff.max(d);
                if d > 1e-3 {
                    bad += 1;
                }
            }
            println!("eltwise {op:?} n={n}: bad={bad} max_diff={max_diff:.6}");
        }
    }
}

fn conv_reference(s: &Conv2dShape, input: &[u16], weight: &[u16]) -> Vec<f32> {
    let out_h = s.out_h();
    let out_w = s.out_w();
    let in_per = s.in_c / s.groups;
    let out_per = s.out_c / s.groups;
    let mut out = vec![0f32; s.out_c * out_h * out_w];
    for oc in 0..s.out_c {
        let g = oc / out_per;
        for oy in 0..out_h {
            for ox in 0..out_w {
                let mut acc = 0f64;
                for ic in 0..in_per {
                    let ic_full = g * in_per + ic;
                    for ky in 0..s.kh {
                        let iy = oy * s.stride_h + ky;
                        if iy < s.pad_top || iy >= s.pad_top + s.in_h {
                            continue;
                        }
                        for kx in 0..s.kw {
                            let ix = ox * s.stride_w + kx;
                            if ix < s.pad_left || ix >= s.pad_left + s.in_w {
                                continue;
                            }
                            let iv = to_f32(
                                input[(ic_full * s.in_h + (iy - s.pad_top)) * s.in_w
                                    + (ix - s.pad_left)],
                            ) as f64;
                            let wv = to_f32(
                                weight[((oc * in_per + ic) * s.kh + ky) * s.kw + kx],
                            ) as f64;
                            acc += iv * wv;
                        }
                    }
                }
                out[(oc * out_h + oy) * out_w + ox] = acc as f32;
            }
        }
    }
    out
}

fn cmd_conv(dev: &Device) {
    let mk = |ic, ih, iw, oc, k, st, p| Conv2dShape {
        stride_h: st,
        stride_w: st,
        pad_top: p,
        pad_left: p,
        pad_bottom: p,
        pad_right: p,
        ..Conv2dShape::valid(ic, ih, iw, oc, k, k)
    };
    let shapes = vec![
        mk(16, 5, 5, 8, 3, 1, 0),
        mk(16, 5, 5, 8, 3, 1, 1),
        mk(32, 7, 7, 16, 3, 2, 1),
        mk(16, 8, 8, 32, 1, 1, 0),
        mk(64, 8, 8, 16, 1, 1, 0),
        mk(16, 10, 10, 16, 5, 5, 0),
        mk(8, 8, 8, 16, 3, 3, 0),
        mk(32, 14, 14, 48, 3, 3, 0),
        mk(16, 8, 8, 16, 3, 3, 1),
        Conv2dShape {
            pad_top: 2,
            pad_right: 1,
            pad_bottom: 0,
            pad_left: 1,
            stride_h: 2,
            stride_w: 1,
            ..Conv2dShape::valid(32, 10, 9, 16, 5, 3)
        },
        Conv2dShape::valid(16, 10, 12, 16, 3, 5),
        Conv2dShape::valid(4, 8, 8, 16, 3, 3),
        Conv2dShape::valid(3, 8, 8, 16, 3, 3),
        Conv2dShape::valid(16, 8, 8, 4, 3, 3),
        Conv2dShape::valid(16, 5, 5, 12, 1, 1),
        mk(16, 4, 4, 16, 1, 1, 0),
        mk(16, 3, 3, 32, 3, 3, 1),
    ];
    for s in shapes {
        let input = pseudo(s.in_c * s.in_h * s.in_w, 0x1234_5678 + s.in_c as u64);
        let weight = pseudo(s.weight_len(), 0x9e37_79b9 + s.out_c as u64);
        let want = conv_reference(&s, &input, &weight);
        let t0 = Instant::now();
        match conv2d_f16(dev, s, &input, &weight) {
            Ok(got) => {
                let mut max_diff = 0f32;
                for (g, w) in got.iter().zip(want.iter()) {
                    max_diff = max_diff.max((g - w).abs());
                }
                let ok = max_diff <= 0.6;
                println!(
                    "conv in={}x{}x{} oc={} k={}x{} s={} p={}: {} max_diff={max_diff:.6} elapsed={:?}",
                    s.in_c, s.in_h, s.in_w, s.out_c, s.kh, s.kw, s.stride_h, s.pad_top,
                    if ok { "PASS" } else { "FAIL" },
                    t0.elapsed()
                );
                if !ok {
                    println!("  got[..8]={:?}", &got[..got.len().min(8)]);
                    println!("  want[..8]={:?}", &want[..want.len().min(8)]);
                }
            }
            Err(e) => println!(
                "conv in={}x{}x{} oc={} k={}x{} s={} p={}: ERROR {e}",
                s.in_c, s.in_h, s.in_w, s.out_c, s.kh, s.kw, s.stride_h, s.pad_top
            ),
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut device: Option<PathBuf> = None;
    let mut cmds: Vec<String> = Vec::new();
    let mut shapes: Vec<(usize, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--device" | "-d" => {
                i += 1;
                if i < args.len() {
                    device = Some(PathBuf::from(&args[i]));
                }
            }
            "--shape" => {
                let p: Vec<usize> = args
                    .iter()
                    .skip(i + 1)
                    .take(3)
                    .filter_map(|s| s.parse().ok())
                    .collect();
                if p.len() == 3 {
                    shapes.push((p[0], p[1], p[2]));
                    i += 3;
                }
            }
            other => cmds.push(other.to_string()),
        }
        i += 1;
    }
    if cmds.is_empty() {
        cmds.push("info".into());
    }
    if cmds.iter().any(|c| c == "nodes") {
        cmd_nodes();
    }
    let dev = match &device {
        Some(p) => match Device::open(p) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("open {} failed: {e}", p.display());
                std::process::exit(2);
            }
        },
        None => match Device::open_default() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("open_default failed: {e}");
                std::process::exit(2);
            }
        },
    };
    for c in &cmds {
        match c.as_str() {
            "info" => cmd_info(&dev),
            "mem" => cmd_mem(&dev),
            "gemm" => cmd_gemm(&dev, &shapes),
            "conv" => cmd_conv(&dev),
            "eltwise" => cmd_eltwise(&dev),
            "nodes" => {}
            other => eprintln!("unknown command: {other}"),
        }
    }
}
