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
- **Performance**: MobileNetV2-12 now runs in ~11 ms per inference (was 118 s
  -> 2.6 s -> 0.58 s -> 15 ms -> 13.4 ms -> 11 ms), vs RKNN lite2 6.5-7.9 ms on the same board (T6,
  CPU capped at 80%: A55 1.416 GHz / A76 1.8 GHz, performance governor).
  Fast path (`fast.rs`): lazily compiled plan with per-conv `ConvModel`
  (persistent buffers, prepacked weights, prebuilt PC-chained register
  program/tasks), native fp16 `[c1][ws][8]` layout between layers, bias+clamp
  applied with aarch64 NEON f16<->f32 epilogue during the pad/copy pass,
  CPU elementwise add (NEON), persistent `GemmModel`, 3-core task split
  (`subcore_task[2..5]` vendor ABI), balanced row tiles (no 1-row remainder).
  The NEON epilogue uses fp16 vector arithmetic (`fadd/fmax/fmin .8h`, needs
  `.arch_extension fp16` in inline asm; A76 fp16 vector ops measured ~12 GB/s
  on normal values vs ~3 GB/s for the f32 convert path). Remaining time at
  ~10-11 ms: fill ~5.4 ms (native fill 3.8 ms with NEON epilogue, layer-0
  NCHW f32 -> NHWC f16 conversion 1.6 ms), submit ~4.1 ms (52 convs, 3 cores,
  32-ch tasks when weights fit one CBUF bank), add ~0.1 ms, gemm/gap ~0.6 ms.
  To close the last ~2x to RKNN: move bias+relu6 into the NPU DPU (BN/EW
  units) so the fill pass can be skipped / zero-copy chained, and reduce
  per-conv submit overhead.
