# rsrknn architecture

`rsrknn` is an open Rust stack that runs ONNX models on the Rockchip RK3588
NPU **without** Rockchip's closed `librknnrt`: it talks to the vendor
`rknpu` DRM kernel driver directly and programs the NPU blocks (CNA / CORE /
DPU / PPU / RDMA) with register command streams.

```
            ONNX file
                |  crates/rsrknn/src/onnx.rs      dependency-free protobuf reader
                v
            Program (layer list)
                |  crates/rsrknn/src/program.rs   graph lowering, const folding,
                |                                  BN folding, shape inference,
                |                                  fp32 <-> fp16 glue, CPU ops
                v
            ops: conv / gemm / eltwise / pool      register programs + packing
                |  crates/rsrknn/src/ops/*.rs     (CNA CORE DPU / DPU-EW / PPU)
                v
            Device + Buffer                         crates/rsrknn/src/device.rs,
                |                                   buffer.rs, ioctl.rs
                v
            /dev/dri/renderD*  (vendor rknpu DRM driver)
```

## Layers

| module | role |
| --- | --- |
| `ioctl` | raw `rknpu` ABI: ioctl numbers, `rknpu_*` structs, memory/job/action flags (layout verified against the driver and unit-tested) |
| `device` | open `/dev/dri/renderD*` by DRM driver name, version/IOMMU/freq queries, GEM alloc/map/sync/destroy, submit |
| `buffer` | NPU-visible buffers with `MEM_SYNC` cache maintenance and automatic unmap/destroy |
| `half` | binary16 <-> f32 conversion (no external crates) |
| `ops::gemm` | fp16 GEMM (CNA+CORE+DPU), PC-chained multi-tile programs |
| `ops::conv` | fp16 Conv2D: groups 1 / depthwise, stride, asymmetric pads, NHWC small-channel input path, NC1HWC2 feature path, 16-channel output tiles, horizontal output-row tiling with a CBUF / feature-grain budget |
| `ops::eltwise` | DPU+RDMA elementwise Add/Sub/Mul/Max over flat fp16 arrays |
| `ops::pool` | PPU average/max/min pooling with kernel/stride/padding and FP17 reciprocals |
| `onnx` | ModelProto/Graph/Node/Attribute/Tensor parser (no deps) |
| `program` | ONNX -> layer list; constant folding (Shape/Gather/Unsqueeze/Concat/Constant), BatchNorm folding into Conv, CPU fallback ops, `run`/`run_map`/`run_observed` |
| `bin/rsrknn-run` | CLI: `rsrknn-run model.onnx [-i name=path]... [-o out.f32] [-n N] [--bench]` |

## ONNX ops supported

Conv, Gemm, MatMul, Relu, Clip, LeakyRelu, Sigmoid, Softmax, Sqrt, Exp, Abs,
Neg, Add, Sub, Mul, Max, MaxPool, GlobalAveragePool (CPU), Concat, Reshape,
Transpose, ReduceMean, ReduceSum, BatchNormalization (folded into the
producing Conv when its parameters are constant), Pad, Resize (nearest),
Flatten, Identity, Dropout, Squeeze.
Constant folding covers Shape/Gather/Unsqueeze/Concat/Constant.

## Runtime notes

- **Reset policy**: `RKNPU_ACT_RESET` costs ~107 ms on the T6, so a reset is
  issued only when the op *family* changes (CNA / DPU-EW / PPU), tracked by
  `ops::ensure_family`. A completed blocking job leaves the units consistent
  within one family.
- **Buffer flags**: data buffers use `NON_CONTIGUOUS | CACHEABLE | IOMMU`;
  task buffers add `KERNEL_MAPPING`. Cacheable buffers need `MEM_SYNC`
  before the NPU reads them and after it writes (a missing sync let stale
  zeroed cache lines overwrite NPU results nondeterministically).
- **Precision**: activations are fp16 on the NPU; tensors between ops are
  fp32 in Rust. Verified against ONNX Runtime: MobileNetV2-12 top-1 match,
  cosine 0.9996; a synthetic op-chain model matches every intermediate
  within 0.0035.
- **Performance**: MobileNetV2-12 runs in ~0.58 s per inference (was 118 s ->
  2.6 s -> 0.58 s). Wins so far: reset only on NPU op-family change
  (~107 ms each), CPU GlobalAveragePool / elementwise (avoiding family
  switches), one submit per conv with PC-chained tasks and per-tile outputs
  merged from one buffer, one shared input buffer per conv, direct slice
  packing (no intermediate buffers), balanced row tiles (no 1-row remainder:
  out_h == 1 tiles are not supported by the kernel config).
  Still ~40-100x slower than RKNN's compiled pipeline (~6-15 ms): the
  remaining time is mostly CPU-side glue per conv (input slice packing,
  register program/task building, fp16->f32 merging, buffer allocs, f32<->f16
  conversions between layers) plus the per-conv NPU job time (~20 ms total).
  See "Next steps".

## Known limitations

- fp16 only; no W8A8/INT8 quantized conv kernel yet.
- One submit per op instance; no multi-core task split, no cross-op fusion.
- Conv tiling budgets are empirical (e.g. odd channel counts such as 3 need
  8-row tiles); some shapes outside the tested matrix may misbehave.
- No dynamic shapes; batch 1 only for conv/pool.
- ONNX ops outside the supported list are a compile error, not a fallback.
