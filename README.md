# rsrknn

An open Rust stack for the Rockchip RK3588 NPU: a userspace driver that talks to
the vendor `rknpu` DRM kernel driver, a library of NPU kernels, and an
ONNX-to-NPU compiler. No dependency on Rockchip's closed `librknnrt`.

## Layout

```
crates/
  rsrknn/   device / buffer / job ioctls (M0)
```

Planned:

```
crates/
  rsrknn/        device, memory, submit, PC chains, kernels      (M0-M2)
                 + onnx import / compiler / runtime             (M3+)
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
- M1 (first NPU kernel): `ops::gemm::gemm_f16` — fp16 A (m×k) × fp16 B (k×n) →
  fp32 C (m×n) via CNA/CORE/DPU with a PC-chained register program. Tested
  against a scalar reference (max_diff 0 on shapes up to 128×64×64 including
  non-multiples of 32).
- M2 (conv2d): `ops::conv::conv2d_f16` — fp16 Conv2D (batch 1, groups 1,
  stride 1, valid padding), any kernel size, CNA/CORE/DPU register program,
  input/weight packing, 16-channel output tiling. Tested against a scalar
  reference (max_diff 0) for 1x1 / 3x3 / 5x5 / 3x5, in_c 4..64, out_c 16..48.
- M2 continued: `ops::eltwise` (`add_f16`, `eltwise_f16` with Add/Sub/Mul/Max
  over flat fp16 arrays) and `ops::pool` (`pool_f16`: average/max/min pooling,
  kernel/stride/padding, atom-major `(H,W,8)` layout).
- M2 conv coverage: stride, top/right/bottom/left padding, depthwise
  (groups == in_c == out_c), horizontal output-row tiling with a CBUF/NHWC
  feature-grain budget (odd channel counts such as 3 need smaller tiles).
- M3: `onnx` (dependency-free protobuf reader for ModelProto) and `program`
  (ONNX graph -> layer list -> NPU execution). Supported ONNX ops: Conv
  (groups 1 / depthwise, stride, pads), Clip, Relu, Add, Sub, Mul, Max,
  MaxPool, GlobalAveragePool, Concat, Gemm (transB), MatMul, Reshape,
  Transpose, Sigmoid, Softmax, LeakyRelu, Sqrt, Exp, Abs, Neg, ReduceMean,
  ReduceSum, plus constant folding of Shape/Gather/Unsqueeze/Concat/Constant.
  Verified end to end on MobileNetV2-12 (1x3x224x224 -> 1x1000): 100 layers,
  top-1 identical to ONNX Runtime, cosine similarity 0.9996; and on a
  synthetic op-chain model (conv/relu/maxpool/concat/sigmoid/transpose/
  reduce/matmul/softmax/mul/sub/leakyrelu/reduce-sum/reshape/gemm) with every
  intermediate within 0.003 of ONNX Runtime.
- Fast path: a compiled plan of persistent `ConvModel`s / `GemmModel`
  (prepacked weights, prebuilt PC chains, native fp16 inter-layer layout,
  NEON bias/relu6 epilogue, 3-core task split, 32-channel tasks when the
  weight stream fits one CBUF bank, fp16-arithmetic NEON epilogue).
  MobileNetV2-12 runs in ~11 ms per inference (was 118 s -> 2.6 s -> 15 ms
  -> 13.4 ms -> 11 ms). RKNN lite2 on the same board measures ~6.5-7.9 ms.
- Next: quantized (W8A8) conv, multi-core task submission, more graph-level
  fusion.
