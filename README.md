# rknn-open

An open Rust stack for the Rockchip RK3588 NPU: a userspace driver that talks to
the vendor `rknpu` DRM kernel driver, a library of NPU kernels, and an
ONNX-to-NPU compiler. No dependency on Rockchip's closed `librknnrt`.

## Layout

```
crates/
  rknpu/   device / buffer / job ioctls (M0)
```

Planned:

```
crates/
  rknpu/         device, memory, submit, PC chains            (M0)
  rknpu-ops/     kernels: matmul, conv2d, add, pooling, ...   (M1-M2)
  onnx-import/   ONNX protobuf parser -> IR                   (M3)
  compiler/      graph lowering, quantization, memory plan, model format
  runtime/       model loading and execution
```

## Building

On the board (aarch64 Linux with the vendor `rknpu` driver):

```sh
cargo test
```

`Device::open_default()` scans `/dev/dri` for the DRM node whose driver name is
`rknpu` (on the NanoPC T6: `/dev/dri/renderD129`).

## Status

- M0 (device layer): `DRM_IOCTL_VERSION`, `RKNPU_GET_DRV_VERSION` (0.9.8),
  `RKNPU_GET_HW_VERSION`, `RKNPU_GET_IOMMU_EN`, `RKNPU_GET_FREQ`, memory
  create/map/mmap/sync/destroy, reset; `submit` wrapper present.
- Next: M1 — copy a known-working int8 GEMM register program and run it
  through this layer.
