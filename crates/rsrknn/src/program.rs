//! ONNX graph compiler and runtime: turns an ONNX `Model` into a list of NPU
//! layers (fp16 activations, fp32 accumulation between NPU ops) and runs it.

use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::Arc;

use crate::device::Device;
use crate::half::{from_f32, to_f32};
use crate::onnx::{Attr, DType, Model, Tensor as OnnxTensor, ValueInfo};
use crate::ops::conv::{conv2d_f16, conv_model_eligible, direct_input_c1, Conv2dShape, ConvModel, DirectInput, HSwishAct};
use crate::ops::eltwise::EltwiseOp;
use crate::ops::pool::{pool_f16, PoolMethod};
use crate::ops::gemm::gemm_f16;
use crate::ops::pool::PoolShape;
use crate::cpu_kernels::{self, BinOp};

/// Runtime tensor: fp32 values with ONNX-style dims (batch included).
#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

#[derive(Debug, Clone)]
pub enum LayerOp {
    Conv {
        shape: Conv2dShape,
        weight: Vec<u16>,
        bias: Option<Vec<f32>>,
    },
    Clip {
        min: f32,
        max: f32,
    },
    Eltwise { op: EltwiseOp },
    GlobalAveragePool,
    MaxPool { shape: PoolShape },
    Concat { axis: usize },
    Gemm {
        k: usize,
        n: usize,
        weight_t: Vec<u16>,
        bias: Option<Vec<f32>>,
        alpha: f32,
        beta: f32,
    },
    Reshape { dims: Vec<usize> },
    Cpu { kind: CpuOp },
}

/// CPU-side elementwise / shape ops (fp32).
fn make_matmul_weight_op(bf: Vec<f32>, k: usize, n: usize, bias: Option<Vec<f32>>) -> CpuOp {
    let q8_min: usize = std::env::var("RSRCNN_MATMUL_Q8_MIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8192);
    if k.saturating_mul(n) >= q8_min {
        let (bq, scales) = cpu_kernels::q8_pack_weight(&bf, k, n);
        CpuOp::MatMulQ8 {
            bq: Arc::new(bq),
            scales: Arc::new(scales),
            k,
            n,
            bias,
            head_layout: None,
        }
    } else {
        CpuOp::MatMulW { b: bf, k, n, bias }
    }
}

#[derive(Debug, Clone)]
pub enum CpuOp {
    Sigmoid,
    HardSigmoid { alpha: f32, beta: f32 },
    Erf,
    Sin,
    Cos,
    Tan,
    Tanh,
    Softmax { axis: usize },
    LeakyRelu { alpha: f32 },
    Sqrt,
    Exp,
    Abs,
    Neg,
    MaxEl,
    BatchNorm {
        g: Vec<f32>,
        b: Vec<f32>,
        m: Vec<f32>,
        v: Vec<f32>,
        eps: f32,
    },
    LayerNorm {
        axis: usize,
        eps: f32,
        scale: Option<Vec<f32>>,
        bias: Option<Vec<f32>>,
    },
    Identity,
    Pad { pads: Vec<usize> },
    Slice {
        starts: Vec<usize>,
        steps: Vec<usize>,
        rev: Vec<bool>,
    },
    Gather {
        axis: usize,
        indices: Vec<i64>,
        idx_dims: Vec<usize>,
    },
    ResizeNearest { fy: usize, fx: usize },
    ResizeNearestTo {
        out_h: usize,
        out_w: usize,
        half_pixel: bool,
    },
    ResizeBilinear {
        out_h: usize,
        out_w: usize,
        half_pixel: bool,
    },
    ConvTranspose {
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        groups: usize,
        kh: usize,
        kw: usize,
        stride_h: usize,
        stride_w: usize,
        pad_top: usize,
        pad_left: usize,
        out_h: usize,
        out_w: usize,
    },
    Transpose { perm: Vec<usize> },
    ReduceMean { axes: Vec<usize>, keepdims: bool },
    ReduceSum { axes: Vec<usize>, keepdims: bool },
    MatMul,
    MatMulW {
        b: Vec<f32>,
        k: usize,
        n: usize,
        bias: Option<Vec<f32>>,
    },
    MatMulQ8 {
        bq: Arc<Vec<i8>>,
        scales: Arc<Vec<f32>>,
        k: usize,
        n: usize,
        bias: Option<Vec<f32>>,
        /// When set, the flat output is [heads][rows][head_dim] instead of
        /// row-major [rows][n]; used by fused attention consumers.
        head_layout: Option<(usize, usize)>,
    },
    Attention {
        heads: usize,
        head_dim: usize,
        scale: f32,
        /// K/V inputs are already in head-major [heads][seq][dim] layout.
        head_major: bool,
    },
    MatMulBiasW {
        b: Vec<f32>,
        k: usize,
        n: usize,
        bias: Option<Vec<f32>>,
        alpha: f32,
        beta: f32,
    },
    /// Constant left operand MatMul: `A (m x k, const) * B (k x n)` -> `(m x n)`.
    MatMulConstLeft {
        a: Arc<Vec<f32>>,
        m: usize,
        k: usize,
        n: usize,
    },
    Pow,
    Square,
    Div,
    IntDiv,
    Log,
    ReduceMax { axes: Vec<usize>, keepdims: bool },
    AvgPool {
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pads: [usize; 4],
    },
    GatherDyn {
        axis: usize,
    },
    GatherConst {
        axis: usize,
        dims: Vec<usize>,
        table: Arc<Vec<f32>>,
    },
    GatherElements {
        axis: usize,
    },
    InstanceNorm {
        scale: Vec<f32>,
        bias: Vec<f32>,
        eps: f32,
    },
    ReduceL2 {
        axes: Vec<usize>,
        keepdims: bool,
    },
    ArgMax {
        axis: usize,
        keepdims: bool,
    },
    Less,
    Greater,
    GreaterOrEqual,
    Softplus,
    CumSum {
        axis: usize,
        exclusive: bool,
        reverse: bool,
    },
    RandomNormal {
        mean: f32,
        scale: f32,
        seed: u64,
    },
    TopK {
        axis: usize,
        k: usize,
        largest: bool,
        indices: bool,
    },
    Mod {
        fmod: bool,
    },
    Einsum { equation: String },
    ScatterND { reduction_add: bool },
    Expand { out_dims: Vec<usize> },
    Equal,
    Not,
    Where,
    OneHot {
        depth: usize,
        axis: usize,
        off: f32,
        on: f32,
    },
    FillConst { value: f32 },
    Tile { repeats: Vec<usize> },
    Floor,
    Reciprocal,
    /// Fused affine HardSwish block from Paddle models:
    /// `((x*a+b) * clamp(x*a+b+shift, lo, hi) / div)*c + d`.
    HardSwishAffine {
        mul_in: f32,
        add_in: f32,
        shift: f32,
        lo: f32,
        hi: f32,
        div: f32,
        mul_out: f32,
        add_out: f32,
    },
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub op: LayerOp,
    pub inputs: Vec<String>,
    pub output: String,
}

#[derive(Debug)]
pub struct Program {
    pub layers: Vec<Layer>,
    pub input_name: String,
    pub input_dims: Vec<usize>,
    /// All graph inputs (name, dims); the first non-initializer one is
    /// `input_name`.
    pub inputs: Vec<(String, Vec<usize>)>,
    pub output_name: String,
    pub output_dims: Vec<usize>,
    /// All graph outputs `(tensor name after identity folding, dims)`.
    pub outputs: Vec<(String, Vec<usize>)>,
    pub shapes: HashMap<String, Vec<usize>>,
    pub initializers: HashMap<String, OnnxTensor>,
    /// Compiler-folded Constant nodes needed at runtime (exact f32 values).
    pub constants: HashMap<String, Tensor>,
    pub fast: std::sync::Mutex<crate::fast::FastCache>,
    /// Lazy persistent cache for the generic (non-fast) executor: prepared
    /// ConvModels save per-run weight packing and device buffer allocation.
    generic: std::sync::Mutex<Option<GenericPlan>>,
    layout: ValueLayout,
    /// Conv layers whose following Clip(0, max) was folded into the DPU
    /// epilogue (keyed by the conv's new output name).
    pub(crate) conv_relux: HashMap<String, f32>,
}

struct CvtPlan {
    model: Box<ConvModel>,
    out_c: usize,
    in_h: usize,
    in_w: usize,
}

struct NpuTile {
    model: Box<ConvModel>,
    row0: usize,
    rows: usize,
    col0: usize,
}

struct NpuMatMul {
    m: usize,
    k: usize,
    n: usize,
    tiles: Vec<NpuTile>,
    head_layout: Option<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct MergedMmRef {
    group: usize,
    first: bool,
}

struct MergedNpuPart {
    layer: usize,
    col_offset: usize,
    n: usize,
    head_layout: Option<(usize, usize)>,
}

/// Several 1xN weight MatMuls sharing the same graph-input activation are
/// concatenated along the output-channel axis into one ConvModel tile set.
/// This loads/packs the shared input once and submits one multi-channel job
/// per row tile instead of one full submit sequence per MatMul.
struct MergedNpuMatMul {
    m: usize,
    k: usize,
    parts: Vec<MergedNpuPart>,
    tiles: Vec<NpuTile>,
}

struct NpuMmInfo {
    m: usize,
    k: usize,
    n: usize,
    tile_w: usize,
}

fn npu_mm_probe_shape(k: usize, tile_w: usize, out_c: usize) -> Conv2dShape {
    Conv2dShape {
        in_c: k,
        in_h: 1,
        in_w: tile_w,
        out_c,
        kh: 1,
        kw: 1,
        groups: 1,
        stride_h: 1,
        stride_w: 1,
        pad_top: 0,
        pad_left: 0,
        pad_bottom: 0,
        pad_right: 0,
    }
}

fn npu_mm_tile_width(k: usize, m: usize, out_c: usize) -> usize {
    let cap: usize = std::env::var("RSRCNN_NPU_MM_TILE_W")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v > 0)
        .unwrap_or(128);
    let mut tile_w = m.min(cap).max(1);
    loop {
        let probe = npu_mm_probe_shape(k, tile_w, 16.min(out_c).max(1));
        if conv_model_eligible(&probe) || tile_w <= 1 {
            return tile_w;
        }
        tile_w -= 1;
    }
}

fn npu_mm_info(prog: &Program, layer: &Layer) -> Option<NpuMmInfo> {
    let LayerOp::Cpu {
        kind: CpuOp::MatMulQ8 { k, n, .. },
    } = &layer.op
    else {
        return None;
    };
    let in_dims = prog.shapes.get(&layer.inputs[0])?;
    if in_dims.len() < 2 || *in_dims.last()? != *k {
        return None;
    }
    let m: usize = in_dims[..in_dims.len() - 1].iter().product();
    if m == 0 || *k == 0 || *n == 0 {
        return None;
    }
    let mac = m.saturating_mul(*k).saturating_mul(*n);
    // Small-batch Transformer projection MatMuls (m <= 32) are faster on the
    // NPU once the output-channel block uses the full CBUF weight budget; keep
    // the original large-GEMM threshold for wider activations.
    let default_min_mac = if m <= 32 { 3_000_000 } else { 50_000_000 };
    let min_mac: usize = std::env::var("RSRCNN_NPU_MM_MIN_MAC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default_min_mac);
    if mac < min_mac {
        return None;
    }
    let tile_w = npu_mm_tile_width(*k, m, *n);
    if !conv_model_eligible(&npu_mm_probe_shape(*k, tile_w, 16.min(*n))) {
        return None;
    }
    Some(NpuMmInfo {
        m,
        k: *k,
        n: *n,
        tile_w,
    })
}

/// NPU plan for a constant-left MatMul `C[M,N] = A[M,K] @ B[K,N]`, executed
/// as the transposed 1x1 conv `B^T[N,K] @ A^T[K,M]` then transposed back.
struct NpuMatMulLeft {
    rows: usize,
    k: usize,
    out_rows: usize,
    tiles: Vec<NpuTile>,
}

#[derive(Debug)]
struct ValueLayout {
    slot_of: HashMap<String, usize>,
    num_slots: usize,
    layer_inputs: Vec<Vec<usize>>,
    layer_outputs: Vec<usize>,
    base_uses: Vec<u32>,
    keep: Vec<bool>,
    output_slots: Vec<usize>,
}

impl ValueLayout {
    fn build(
        layers: &[Layer],
        inputs: &[(String, Vec<usize>)],
        outputs: &[(String, Vec<usize>)],
    ) -> ValueLayout {
        let mut slot_of: HashMap<String, usize> = HashMap::new();
        let mut add = |name: &str, map: &mut HashMap<String, usize>| -> usize {
            if let Some(&s) = map.get(name) {
                return s;
            }
            let s = map.len();
            map.insert(name.to_string(), s);
            s
        };
        for (name, _) in inputs {
            add(name, &mut slot_of);
        }
        for l in layers {
            for inp in &l.inputs {
                add(inp, &mut slot_of);
            }
            add(&l.output, &mut slot_of);
        }
        for (name, _) in outputs {
            add(name, &mut slot_of);
        }
        let num_slots = slot_of.len();
        let mut layer_inputs = Vec::with_capacity(layers.len());
        let mut layer_outputs = Vec::with_capacity(layers.len());
        let mut base_uses = vec![0u32; num_slots];
        for l in layers {
            let ins: Vec<usize> = l.inputs.iter().map(|n| slot_of[n]).collect();
            for &s in &ins {
                base_uses[s] += 1;
            }
            layer_inputs.push(ins);
            layer_outputs.push(slot_of[&l.output]);
        }
        let mut keep = vec![false; num_slots];
        for (name, _) in outputs {
            keep[slot_of[name]] = true;
        }
        let output_slots = outputs.iter().map(|(n, _)| slot_of[n]).collect();
        ValueLayout {
            slot_of,
            num_slots,
            layer_inputs,
            layer_outputs,
            base_uses,
            keep,
            output_slots,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum NativeAct {
    Leaky(f32),
    Clip { min: f32, max: f32 },
    HardSwish(HSwishAct),
}

#[derive(Clone, Debug)]
struct NativeChainOp {
    layer: usize,
    pre_act: Option<NativeAct>,
    direct: bool,
}

#[derive(Clone, Debug)]
struct NativeMaterialize {
    from_op: usize,
    act: Option<NativeAct>,
    dims: Vec<usize>,
    slot: usize,
}

#[derive(Clone, Debug)]
struct NativeGroup {
    start: usize,
    end: usize,
    ops: Vec<NativeChainOp>,
    final_act: Option<NativeAct>,
    out_dims: Vec<usize>,
    materialize: Vec<NativeMaterialize>,
}

struct GenericConvChunkCache {
    models: Vec<ConvModel>,
    out_c: usize,
    out_h: usize,
    out_w: usize,
    bias: Vec<f32>,
    relux: Option<f32>,
}

struct GenericPlan {
    convs: Vec<Option<Box<ConvModel>>>,
    conv_chunks: Vec<Option<Box<GenericConvChunkCache>>>,
    direct_models: Vec<Option<Vec<Option<Box<ConvModel>>>>>,
    cvts: Vec<Option<CvtPlan>>,
    npu_mm: Vec<Option<NpuMatMul>>,
    npu_mm_left: Vec<Option<NpuMatMulLeft>>,
    merged_mm: Vec<MergedNpuMatMul>,
    merged_ref: Vec<Option<MergedMmRef>>,
    merged_results: Vec<Option<Vec<f32>>>,
    small_gems: Vec<Option<Vec<f32>>>,
    seed: Vec<String>,
    move_inputs: HashSet<String>,
    groups: Vec<Option<NativeGroup>>,
}

impl std::fmt::Debug for GenericPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GenericPlan").field("convs", &self.convs.len()).finish()
    }
}

impl GenericPlan {
    fn build(dev: &Device, prog: &Program) -> GenericPlan {
        let layers = &prog.layers;
        let convs: Vec<Option<Box<ConvModel>>> = layers
            .iter()
            .map(|layer| match &layer.op {
                LayerOp::Conv { shape, weight, bias } if conv_model_eligible(shape) => {
                    let relux = prog.conv_relux.get(&layer.output).copied();
                    ConvModel::new_fused(dev, *shape, weight, bias.as_deref(), relux)
                        .ok()
                        .map(Box::new)
                }
                _ => None,
            })
            .collect();
        let conv_chunks: Vec<Option<Box<GenericConvChunkCache>>> = layers
            .iter()
            .enumerate()
            .map(|(i, layer)| {
                if convs[i].is_some() {
                    return None;
                }
                let LayerOp::Conv { shape, weight, bias } = &layer.op else {
                    return None;
                };
                if shape.groups != 1 || shape.in_c == 0 || shape.out_c == 0 {
                    return None;
                }
                let taps = shape.kh * shape.kw;
                let total_ic = shape.in_c;
                let relux = prog.conv_relux.get(&layer.output).copied();
                let mut chunk = total_ic;
                loop {
                    let mut models = Vec::new();
                    let mut ok = true;
                    let mut ic0 = 0usize;
                    while ic0 < total_ic {
                        let c = chunk.min(total_ic - ic0);
                        let sub = Conv2dShape { in_c: c, ..*shape };
                        if !conv_model_eligible(&sub) {
                            ok = false;
                            break;
                        }
                        let mut ws = vec![0u16; shape.out_c * c * taps];
                        for oc in 0..shape.out_c {
                            let src = (oc * total_ic + ic0) * taps;
                            let dst = oc * c * taps;
                            ws[dst..dst + c * taps]
                                .copy_from_slice(&weight[src..src + c * taps]);
                        }
                        match ConvModel::new_fused(dev, sub, &ws, None, None) {
                            Ok(m) => models.push(m),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                        ic0 += c;
                    }
                    if ok && !models.is_empty() {
                        return Some(Box::new(GenericConvChunkCache {
                            models,
                            out_c: shape.out_c,
                            out_h: shape.out_h(),
                            out_w: shape.out_w(),
                            bias: bias.clone().unwrap_or_default(),
                            relux,
                        }));
                    }
                    if chunk <= 1 {
                        return None;
                    }
                    chunk = chunk.div_ceil(2);
                }
            })
            .collect();
        let mut used: HashSet<&str> = HashSet::new();
        for l in layers {
            for inp in &l.inputs {
                used.insert(inp.as_str());
            }
        }
        let mut seed: Vec<String> = Vec::new();
        for name in prog.constants.keys() {
            if used.contains(name.as_str()) {
                seed.push(name.clone());
            }
        }
        for name in prog.initializers.keys() {
            if used.contains(name.as_str()) && !prog.constants.contains_key(name) {
                seed.push(name.clone());
            }
        }
        let mut uses: HashMap<&str, usize> = HashMap::new();
        for l in layers {
            for inp in &l.inputs {
                *uses.entry(inp.as_str()).or_insert(0) += 1;
            }
        }
        let graph_outs: HashSet<&str> = prog.outputs.iter().map(|(n, _)| n.as_str()).collect();
        let graph_ins: HashSet<&str> = prog.inputs.iter().map(|(n, _)| n.as_str()).collect();
        let mut move_inputs: HashSet<String> = HashSet::new();
        for l in layers {
            if matches!(
                l.op,
                LayerOp::Reshape { .. }
                    | LayerOp::Cpu { kind: CpuOp::Identity }
            ) {
                if let Some(inp) = l.inputs.first() {
                    if uses.get(inp.as_str()).copied().unwrap_or(0) == 1
                        && !graph_outs.contains(inp.as_str())
                        && !graph_ins.contains(inp.as_str())
                    {
                        move_inputs.insert(inp.clone());
                    }
                }
            }
        }
        let cvts: Vec<Option<CvtPlan>> = layers
            .iter()
            .map(|layer| {
                let LayerOp::Cpu {
                    kind:
                        CpuOp::ConvTranspose {
                            weight,
                            bias,
                            groups,
                            kh,
                            kw,
                            stride_h,
                            stride_w,
                            pad_top,
                            pad_left,
                            out_h: _,
                            out_w: _,
                        },
                } = &layer.op
                else {
                    return None;
                };
                if *groups != 1
                    || *kh != 2
                    || *kw != 2
                    || *stride_h != 2
                    || *stride_w != 2
                    || *pad_top != 0
                    || *pad_left != 0
                {
                    return None;
                }
                let in_dims = prog.shapes.get(&layer.inputs[0])?;
                let out_dims = prog.shapes.get(&layer.output)?;
                if in_dims.len() != 4
                    || out_dims.len() != 4
                    || in_dims[0] != 1
                    || out_dims[0] != 1
                    || out_dims[2] != in_dims[2] * 2
                    || out_dims[3] != in_dims[3] * 2
                {
                    return None;
                }
                let in_c = in_dims[1];
                let out_c = out_dims[1];
                let in_h = in_dims[2];
                let in_w = in_dims[3];
                if weight.len() != in_c * out_c * 4 {
                    return None;
                }
                let mut w16 = vec![0u16; out_c * 4 * in_c];
                for ic in 0..in_c {
                    for oc in 0..out_c {
                        for ky in 0..2 {
                            for kx in 0..2 {
                                let src = (((ic * out_c + oc) * 2 + ky) * 2 + kx);
                                let tap = ky * 2 + kx;
                                let v = tap * out_c + oc;
                                w16[v * in_c + ic] = from_f32(weight[src]);
                            }
                        }
                    }
                }
                let mut bias4 = vec![0f32; out_c * 4];
                if let Some(b) = bias {
                    for tap in 0..4 {
                        for oc in 0..out_c {
                            bias4[tap * out_c + oc] = b.get(oc).copied().unwrap_or(0.0);
                        }
                    }
                }
                let shape = Conv2dShape {
                    in_c,
                    in_h,
                    in_w,
                    out_c: out_c * 4,
                    kh: 1,
                    kw: 1,
                    groups: 1,
                    stride_h: 1,
                    stride_w: 1,
                    pad_top: 0,
                    pad_left: 0,
                    pad_bottom: 0,
                    pad_right: 0,
                };
                if !conv_model_eligible(&shape) {
                    return None;
                }
                let model = ConvModel::new_fused(dev, shape, &w16, Some(&bias4), None).ok()?;
                Some(CvtPlan {
                    model: Box::new(model),
                    out_c,
                    in_h,
                    in_w,
                })
            })
            .collect();
        let npu_mm_enabled = std::env::var("RSRCNN_NO_NPU_MM").is_err();
        let infos: Vec<Option<NpuMmInfo>> = if npu_mm_enabled {
            layers.iter().map(|l| npu_mm_info(prog, l)).collect()
        } else {
            (0..layers.len()).map(|_| None).collect()
        };
        let mut merged_mm: Vec<MergedNpuMatMul> = Vec::new();
        let mut merged_ref: Vec<Option<MergedMmRef>> = vec![None; layers.len()];
        let mut merged_handled = vec![false; layers.len()];
        if npu_mm_enabled && std::env::var("RSRCNN_NO_NPU_MM_MERGE").is_err() {
            let graph_inputs: HashSet<&str> =
                prog.inputs.iter().map(|(n, _)| n.as_str()).collect();
            let mut group_list: Vec<((String, usize, usize), Vec<usize>)> = Vec::new();
            let mut group_idx: HashMap<(String, usize, usize), usize> = HashMap::new();
            for (li, layer) in layers.iter().enumerate() {
                let Some(info) = infos[li].as_ref() else {
                    continue;
                };
                if layer.inputs.len() != 1 {
                    continue;
                }
                let inp = &layer.inputs[0];
                if !graph_inputs.contains(inp.as_str()) {
                    continue;
                }
                let key = (inp.clone(), info.m, info.k);
                let gi = match group_idx.get(&key) {
                    Some(&gi) => gi,
                    None => {
                        let gi = group_list.len();
                        group_idx.insert(key.clone(), gi);
                        group_list.push((key, Vec::new()));
                        gi
                    }
                };
                group_list[gi].1.push(li);
            }
            for ((_inp, m, k), idxs) in group_list {
                if idxs.len() < 2 {
                    continue;
                }
                let mut parts: Vec<MergedNpuPart> = Vec::with_capacity(idxs.len());
                let mut total_n = 0usize;
                let mut valid = true;
                for &li in &idxs {
                    let Some(info) = infos[li].as_ref() else {
                        valid = false;
                        break;
                    };
                    if info.m != m || info.k != k || info.n % 8 != 0 {
                        valid = false;
                        break;
                    }
                    let head_layout = match &layers[li].op {
                        LayerOp::Cpu {
                            kind: CpuOp::MatMulQ8 { head_layout, .. },
                        } => *head_layout,
                        _ => None,
                    };
                    parts.push(MergedNpuPart {
                        layer: li,
                        col_offset: total_n,
                        n: info.n,
                        head_layout,
                    });
                    total_n += info.n;
                }
                if !valid || total_n == 0 || total_n % 8 != 0 || total_n > 8192 {
                    continue;
                }
                let mut w16 = vec![0u16; total_n * k];
                let mut bias_all = vec![0f32; total_n];
                let mut any_bias = false;
                let mut ok = true;
                let kg = k.div_ceil(4);
                for part in &parts {
                    let LayerOp::Cpu {
                        kind: CpuOp::MatMulQ8 { bq, scales, bias, .. },
                    } = &layers[part.layer].op
                    else {
                        ok = false;
                        break;
                    };
                    let dst_base = part.col_offset * k;
                    for oc_l in 0..part.n {
                        let sc = scales.get(oc_l).copied().unwrap_or(0.0);
                        let jg = oc_l / 4;
                        let lane = oc_l % 4;
                        let dst = dst_base + oc_l * k;
                        for g in 0..kg {
                            let b = (jg * kg + g) * 16 + lane * 4;
                            for t in 0..4 {
                                let ic = g * 4 + t;
                                if ic >= k {
                                    break;
                                }
                                w16[dst + ic] =
                                    from_f32(*bq.get(b + t).unwrap_or(&0) as f32 * sc);
                            }
                        }
                    }
                    if let Some(b) = bias {
                        any_bias = true;
                        for i in 0..part.n.min(b.len()) {
                            bias_all[part.col_offset + i] = b[i];
                        }
                    }
                }
                if !ok {
                    continue;
                }
                let bias_opt = if any_bias {
                    Some(bias_all.as_slice())
                } else {
                    None
                };
                let tile_w = npu_mm_tile_width(k, m, total_n);
                let mut tiles: Vec<NpuTile> = Vec::new();
                let mut row0 = 0usize;
                while row0 < m {
                    let rows = tile_w.min(m - row0);
                    let shape = npu_mm_probe_shape(k, rows, total_n);
                    match ConvModel::new_fused(dev, shape, &w16, bias_opt, None) {
                        Ok(model) => {
                            tiles.push(NpuTile {
                                model: Box::new(model),
                                row0,
                                rows,
                                col0: 0,
                            });
                            row0 += rows;
                        }
                        Err(_) => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || tiles.is_empty() {
                    continue;
                }
                let group_id = merged_mm.len();
                for (pi, part) in parts.iter().enumerate() {
                    merged_ref[part.layer] = Some(MergedMmRef {
                        group: group_id,
                        first: pi == 0,
                    });
                    merged_handled[part.layer] = true;
                }
                merged_mm.push(MergedNpuMatMul {
                    m,
                    k,
                    parts,
                    tiles,
                });
            }
        }
        let npu_mm: Vec<Option<NpuMatMul>> = infos
            .iter()
            .enumerate()
            .map(|(li, info)| {
                let info = info.as_ref()?;
                if merged_handled[li] {
                    return None;
                }
                let LayerOp::Cpu {
                    kind: CpuOp::MatMulQ8 { bq, scales, k, n, bias, head_layout },
                } = &layers[li].op
                else {
                    return None;
                };
                let _ = (info.n, n);
                let _ = bias;
                // Keep one ConvModel's packed weights + output surface under
                // ~64 MiB; small-m large-n MatMuls (e.g. vocab projections)
                // then fit in a single multi-core submit instead of many
                // 4096-column chunks.
                let per_col = (*k * 2).max(1) + (info.m * 2).max(1);
                let col_chunk = ((64usize << 20) / per_col).max(1).min(*n);
                let kg = k.div_ceil(4);
                let mut tiles: Vec<NpuTile> = Vec::new();
                let mut col0 = 0usize;
                while col0 < *n {
                    let cols = col_chunk.min(*n - col0);
                    let mut w16 = vec![0u16; cols * *k];
                    for oc_l in 0..cols {
                        let oc = col0 + oc_l;
                        let sc = scales.get(oc).copied().unwrap_or(0.0);
                        let jg = oc / 4;
                        let lane = oc % 4;
                        let dst = oc_l * *k;
                        for g in 0..kg {
                            let b = (jg * kg + g) * 16 + lane * 4;
                            for t in 0..4 {
                                let ic = g * 4 + t;
                                if ic >= *k {
                                    break;
                                }
                                w16[dst + ic] = from_f32(*bq.get(b + t).unwrap_or(&0) as f32 * sc);
                            }
                        }
                    }
                    let bias_chunk: Option<Vec<f32>> = bias
                        .as_ref()
                        .map(|b| (0..cols).map(|i| b.get(col0 + i).copied().unwrap_or(0.0)).collect());
                    let mut row0 = 0usize;
                    let mut ok = true;
                    while row0 < info.m {
                        let rows = info.tile_w.min(info.m - row0);
                        let shape = npu_mm_probe_shape(*k, rows, cols);
                        let model = match ConvModel::new_fused(
                            dev,
                            shape,
                            &w16,
                            bias_chunk.as_deref(),
                            None,
                        ) {
                            Ok(m) => Box::new(m),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        };
                        tiles.push(NpuTile {
                            model,
                            row0,
                            rows,
                            col0,
                        });
                        row0 += rows;
                    }
                    if !ok {
                        return None;
                    }
                    col0 += cols;
                }
                Some(NpuMatMul {
                    m: info.m,
                    k: *k,
                    n: *n,
                    tiles,
                    head_layout: *head_layout,
                })
            })
            .collect();
        let min_mac: usize = std::env::var("RSRCNN_NPU_MM_MIN_MAC")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(50_000_000);
        let npu_mm_left: Vec<Option<NpuMatMulLeft>> = layers
            .iter()
            .map(|layer| {
                if !npu_mm_enabled {
                    return None;
                }
                let LayerOp::Cpu {
                    kind: CpuOp::MatMulConstLeft { a, m, k, n },
                } = &layer.op
                else {
                    return None;
                };
                if *m == 0 || *k == 0 || *n == 0 {
                    return None;
                }
                let mac = m.saturating_mul(*k).saturating_mul(*n);
                if mac < min_mac {
                    return None;
                }
                // Transposed view: rows = N (from B^T), output cols = M (from A^T).
                let rows_total = *n;
                let mut tile_w = rows_total.min(128);
                loop {
                    let probe_shape = Conv2dShape {
                        in_c: *k,
                        in_h: 1,
                        in_w: tile_w,
                        out_c: 16.min(*m),
                        kh: 1,
                        kw: 1,
                        groups: 1,
                        stride_h: 1,
                        stride_w: 1,
                        pad_top: 0,
                        pad_left: 0,
                        pad_bottom: 0,
                        pad_right: 0,
                    };
                    if conv_model_eligible(&probe_shape) || tile_w <= 1 {
                        break;
                    }
                    tile_w /= 2;
                }
                let col_chunk = 4096usize.min(*m);
                let mut tiles: Vec<NpuTile> = Vec::new();
                let mut col0 = 0usize;
                while col0 < *m {
                    let cols = col_chunk.min(*m - col0);
                    let mut w16 = vec![0u16; cols * *k];
                    for oc_l in 0..cols {
                        let src = (col0 + oc_l) * *k;
                        for ic in 0..*k {
                            w16[oc_l * *k + ic] = from_f32(a[src + ic]);
                        }
                    }
                    let mut row0 = 0usize;
                    let mut ok = true;
                    while row0 < rows_total {
                        let rows = tile_w.min(rows_total - row0);
                        let shape = Conv2dShape {
                            in_c: *k,
                            in_h: 1,
                            in_w: rows,
                            out_c: cols,
                            kh: 1,
                            kw: 1,
                            groups: 1,
                            stride_h: 1,
                            stride_w: 1,
                            pad_top: 0,
                            pad_left: 0,
                            pad_bottom: 0,
                            pad_right: 0,
                        };
                        if !conv_model_eligible(&shape) {
                            ok = false;
                            break;
                        }
                        let model = match ConvModel::new_fused(dev, shape, &w16, None, None) {
                            Ok(m) => Box::new(m),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        };
                        tiles.push(NpuTile {
                            model,
                            row0,
                            rows,
                            col0,
                        });
                        row0 += rows;
                    }
                    if !ok {
                        return None;
                    }
                    col0 += cols;
                }
                Some(NpuMatMulLeft {
                    rows: rows_total,
                    k: *k,
                    out_rows: *m,
                    tiles,
                })
            })
            .collect();
        let small_gems = layers
            .iter()
            .map(|layer| match &layer.op {
                LayerOp::Gemm { k, n, weight_t, .. }
                    if k.saturating_mul(*n) <= (1 << 20) =>
                {
                    Some(weight_t.iter().map(|&u| to_f32(u)).collect())
                }
                _ => None,
            })
            .collect();
        let mut groups = if std::env::var("RSRCNN_NO_NATIVE_CHAIN").as_deref() == Ok("1") {
            vec![None; layers.len()]
        } else {
            build_native_groups(prog, &convs, layers, &uses, &graph_outs)
        };
        let convs = convs;
        let mut direct_models: Vec<Option<Vec<Option<Box<ConvModel>>>>> =
            (0..layers.len()).map(|_| None).collect();
        if std::env::var("RSRCNN_NO_DIRECT_CHAIN").as_deref() != Ok("1") {
            for g in groups.iter_mut().flatten() {
                let mut ov: Vec<Option<Box<ConvModel>>> =
                    (0..g.ops.len()).map(|_| None).collect();
                let mut prev_info = convs
                    .get(g.ops[0].layer)
                    .and_then(|m| m.as_ref())
                    .map(|m| (m.out_dma(), m.out_ws(), m.out_c1_alloc(), m.out_h, m.out_w));
                for k in 1..g.ops.len() {
                    if g.ops[k].pre_act.is_some() {
                        g.ops[k].direct = false;
                        prev_info = convs
                            .get(g.ops[k].layer)
                            .and_then(|m| m.as_ref())
                            .map(|m| (m.out_dma(), m.out_ws(), m.out_c1_alloc(), m.out_h, m.out_w));
                        continue;
                    }
                    let cur_layer = g.ops[k].layer;
                    let LayerOp::Conv { shape: cur_shape, weight, bias } = &layers[cur_layer].op
                    else {
                        prev_info = None;
                        continue;
                    };
                    let mut built_ok = false;
                    if let Some((dma, ws, alloc_c1, ph, pw)) = prev_info {
                        if cur_shape.in_h == ph && cur_shape.in_w == pw {
                            if let Some(c1) = direct_input_c1(cur_shape) {
                                if c1 <= alloc_c1 {
                                    let relux =
                                        prog.conv_relux.get(&layers[cur_layer].output).copied();
                                    let direct = Some(DirectInput {
                                        dma,
                                        plane_stride_atoms: ws,
                                    });
                                    if let Ok(m) = ConvModel::new_fused_direct(
                                        dev,
                                        *cur_shape,
                                        weight,
                                        bias.as_deref(),
                                        relux,
                                        direct,
                                    ) {
                                        prev_info = Some((
                                            m.out_dma(),
                                            m.out_ws(),
                                            m.out_c1_alloc(),
                                            m.out_h,
                                            m.out_w,
                                        ));
                                        ov[k] = Some(Box::new(m));
                                        g.ops[k].direct = true;
                                        built_ok = true;
                                    }
                                }
                            }
                        }
                    }
                    if !built_ok {
                        g.ops[k].direct = false;
                        prev_info = convs
                            .get(cur_layer)
                            .and_then(|m| m.as_ref())
                            .map(|m| (m.out_dma(), m.out_ws(), m.out_c1_alloc(), m.out_h, m.out_w));
                    }
                }
                direct_models[g.start] = Some(ov);
            }
        }
        if std::env::var("RSRCNN_GENERIC_DEBUG").is_ok() {
            let n_conv = convs.iter().filter(|c| c.is_some()).count();
            let n_cvt = cvts.iter().filter(|c| c.is_some()).count();
            let n_grp = groups.iter().filter(|g| g.is_some()).count();
            eprintln!("generic plan: convs cached {n_conv}, cvts cached {n_cvt}, native groups {n_grp}");
            for (gi, g) in merged_mm.iter().enumerate() {
                eprintln!(
                    "  merged mm {gi}: m={} k={} parts={} tiles={} layers={:?}",
                    g.m,
                    g.k,
                    g.parts.len(),
                    g.tiles.len(),
                    g.parts.iter().map(|p| p.layer).collect::<Vec<_>>()
                );
            }
            if std::env::var("RSRCNN_CHAIN_DEBUG").is_ok() {
                for (i, g) in groups.iter().enumerate() {
                    if let Some(g) = g {
                        eprintln!(
                            "  chain start={i} end={} ops={} mat={} final_act={:?} out={}",
                            g.end,
                            g.ops.len(),
                            g.materialize.len(),
                            g.final_act,
                            g.out_dims.len()
                        );
                    }
                }
            }
        }
        GenericPlan {
            convs,
            conv_chunks,
            direct_models,
            cvts,
            npu_mm,
            npu_mm_left,
            merged_mm,
            merged_ref,
            merged_results: (0..layers.len()).map(|_| None).collect(),
            small_gems,
            seed,
            move_inputs,
            groups,
        }
    }
}

fn build_native_groups(
    prog: &Program,
    convs: &[Option<Box<ConvModel>>],
    layers: &[Layer],
    uses: &HashMap<&str, usize>,
    graph_outs: &HashSet<&str>,
) -> Vec<Option<NativeGroup>> {
    let n = layers.len();
    let mut groups: Vec<Option<NativeGroup>> = (0..n).map(|_| None).collect();
    let act_of = |l: &Layer| -> Option<NativeAct> {
        match &l.op {
            LayerOp::Cpu { kind: CpuOp::LeakyRelu { alpha } } => Some(NativeAct::Leaky(*alpha)),
            LayerOp::Clip { min, max } => Some(NativeAct::Clip { min: *min, max: *max }),
            LayerOp::Cpu {
                kind:
                    CpuOp::HardSwishAffine {
                        mul_in,
                        add_in,
                        shift,
                        lo,
                        hi,
                        div,
                        mul_out,
                        add_out,
                    },
            } => Some(NativeAct::HardSwish(HSwishAct {
                mul_in: *mul_in,
                add_in: *add_in,
                shift: *shift,
                lo: *lo,
                hi: *hi,
                div: *div,
                mul_out: *mul_out,
                add_out: *add_out,
            })),
            _ => None,
        }
    };
    let shape_ok = |a: &Conv2dShape, b: &Conv2dShape| -> bool {
        b.in_h == a.out_h()
            && b.in_w == a.out_w()
            && b.in_c == a.out_c
            && crate::ops::conv::native_input_layout_ok(b)
    };
    let batch_of = |name: &str| -> Option<usize> {
        prog.shapes.get(name).and_then(|d| {
            if d.len() == 4 && d[0] > 0 {
                Some(d[0])
            } else {
                None
            }
        })
    };
    let mut i = 0usize;
    while i < n {
        let LayerOp::Conv { shape: start_shape, .. } = &layers[i].op else {
            i += 1;
            continue;
        };
        let model_ok = convs
            .get(i)
            .and_then(|c| c.as_ref())
            .map(|m| m.hw_out_fp16)
            .unwrap_or(false);
        let Some(start_batch) = batch_of(&layers[i].output) else {
            i += 1;
            continue;
        };
        if !model_ok {
            i += 1;
            continue;
        }
        let mut ops = vec![NativeChainOp {
            layer: i,
            pre_act: None,
            direct: false,
        }];
        let mut materialize: Vec<NativeMaterialize> = Vec::new();
        let mut cur = i;
        let mut cur_shape = *start_shape;
        let mut cur_out = layers[i].output.clone();
        let mut end = i;
        let mut final_act = None;
        let mut add_mat = |mat: &mut Vec<NativeMaterialize>, layer: usize, from_op: usize, act: Option<NativeAct>| {
            if let Some(dims) = prog.shapes.get(&layers[layer].output).cloned() {
                mat.push(NativeMaterialize {
                    from_op,
                    act,
                    dims,
                    slot: prog.layout.layer_outputs[layer],
                });
            }
        };
        loop {
            let next = cur + 1;
            if next >= n {
                break;
            }
            let last_op = ops.len() - 1;
            if let Some(act) = act_of(&layers[next]) {
                if layers[next].inputs.len() == 1 && layers[next].inputs[0] == cur_out {
                    if uses.get(cur_out.as_str()).copied().unwrap_or(0) > 1
                        || graph_outs.contains(cur_out.as_str())
                    {
                        add_mat(&mut materialize, cur, last_op, None);
                    }
                    let act_out = layers[next].output.clone();
                    let follow = next + 1;
                    let mut can_continue = false;
                    let mut next_shape = None;
                    if follow < n
                        && convs.get(follow).and_then(|c| c.as_ref()).is_some()
                        && batch_of(&layers[follow].output) == Some(start_batch)
                    {
                        if let LayerOp::Conv { shape: ns, .. } = &layers[follow].op {
                            if layers[follow].inputs.len() == 1
                                && layers[follow].inputs[0] == act_out
                                && shape_ok(&cur_shape, ns)
                            {
                                can_continue = true;
                                next_shape = Some(*ns);
                            }
                        }
                    }
                    if can_continue {
                        if uses.get(act_out.as_str()).copied().unwrap_or(0) > 1
                            || graph_outs.contains(act_out.as_str())
                        {
                            add_mat(&mut materialize, next, last_op, Some(act));
                        }
                        ops.push(NativeChainOp {
                            layer: follow,
                            pre_act: Some(act),
                            direct: false,
                        });
                        cur = follow;
                        cur_shape = next_shape.unwrap();
                        cur_out = layers[follow].output.clone();
                        end = follow;
                        continue;
                    }
                    final_act = Some(act);
                    end = next;
                    break;
                }
            }
            let mut cont = false;
            if next < n
                && convs.get(next).and_then(|c| c.as_ref()).is_some()
                && batch_of(&layers[next].output) == Some(start_batch)
            {
                if let LayerOp::Conv { shape: ns, .. } = &layers[next].op {
                    if layers[next].inputs.len() == 1
                        && layers[next].inputs[0] == cur_out
                        && shape_ok(&cur_shape, ns)
                    {
                        if uses.get(cur_out.as_str()).copied().unwrap_or(0) > 1
                            || graph_outs.contains(cur_out.as_str())
                        {
                            add_mat(&mut materialize, cur, last_op, None);
                        }
                        ops.push(NativeChainOp {
                            layer: next,
                            pre_act: None,
                            direct: false,
                        });
                        cur = next;
                        cur_shape = *ns;
                        cur_out = layers[next].output.clone();
                        end = next;
                        cont = true;
                    }
                }
            }
            if cont {
                continue;
            }
            break;
        }
        if end > i {
            let out_name = layers[end].output.clone();
            let out_dims = prog.shapes.get(&out_name).cloned().unwrap_or_default();
            if !out_dims.is_empty() {
                groups[i] = Some(NativeGroup {
                    start: i,
                    end,
                    ops,
                    final_act,
                    out_dims,
                    materialize,
                });
                i = end + 1;
                continue;
            }
        }
        i += 1;
    }
    groups
}

fn apply_native_act(data: &mut [f32], act: NativeAct) {
    match act {
        NativeAct::Leaky(a) => cpu_kernels::leaky_relu_inplace(data, a),
        NativeAct::Clip { min, max } => {
            for v in data {
                *v = v.clamp(min, max);
            }
        }
        NativeAct::HardSwish(p) => {
            let y = cpu_kernels::hardswish_affine(
                data, p.mul_in, p.add_in, p.shift, p.lo, p.hi, p.div, p.mul_out, p.add_out,
            );
            data.copy_from_slice(&y);
        }
    }
}

fn emit_materialize_for_op(
    group: &NativeGroup,
    entries: &[(usize, Option<usize>, Box<ConvModel>)],
    slots: &mut [Option<Tensor>],
    k: usize,
) {
    for mr in &group.materialize {
        if mr.from_op == k {
            let d = match mr.act {
                Some(NativeAct::Leaky(a)) => entries[k].2.read_out_f32_act(Some(a), None),
                Some(NativeAct::Clip { min, max }) => {
                    entries[k].2.read_out_f32_act(None, Some((min, max)))
                }
                Some(NativeAct::HardSwish(_)) | None => {
                    let mut d = entries[k].2.read_out_f32();
                    if let Some(act) = mr.act {
                        apply_native_act(&mut d, act);
                    }
                    d
                }
            };
            slots[mr.slot] = Some(Tensor {
                dims: mr.dims.clone(),
                data: d,
            });
        }
    }
}

fn run_native_group(
    plan: &mut GenericPlan,
    dev: &Device,
    group: &NativeGroup,
    input_slot: usize,
    slots: &mut [Option<Tensor>],
) -> io::Result<Tensor> {
    let mut entries: Vec<(usize, Option<usize>, Box<ConvModel>)> =
        Vec::with_capacity(group.ops.len());
    for (k, op) in group.ops.iter().enumerate() {
        let from_direct = plan
            .direct_models
            .get_mut(group.start)
            .and_then(|v| v.as_mut())
            .and_then(|v| v.get_mut(k))
            .and_then(|o| o.take());
        let (slot_idx, m) = if let Some(m) = from_direct {
            (Some(k), m)
        } else {
            let Some(m) = plan.convs.get_mut(op.layer).and_then(|c| c.take()) else {
                for (idx, dslot, m) in entries {
                    if let Some(ds) = dslot {
                        if let Some(v) = plan
                            .direct_models
                            .get_mut(group.start)
                            .and_then(|v| v.as_mut())
                        {
                            v[ds] = Some(m);
                        }
                    } else if let Some(slot) = plan.convs.get_mut(idx) {
                        *slot = Some(m);
                    }
                }
                return Err(err("native chain model missing"));
            };
            (None, m)
        };
        entries.push((op.layer, slot_idx, m));
    }
    let res = (|| -> io::Result<Tensor> {
        let x = slots[input_slot]
            .as_ref()
            .ok_or_else(|| err("missing input"))?;
        if x.dims.len() != 4 || x.dims[0] == 0 {
            return Err(err("native chain requires rank-4 input"));
        }
        let batch = x.dims[0];
        if group.out_dims.first().copied() != Some(batch) {
            return Err(err("native chain batch mismatch"));
        }
        let first = &entries[0].2;
        let in_plane = first.in_c * first.in_h * first.in_w;
        if x.data.len() != batch * in_plane {
            return Err(err("native chain input size mismatch"));
        }
        let final_item: usize = group.out_dims[1..].iter().product();
        let mut final_data: Vec<f32> = Vec::with_capacity(batch * final_item);
        let mut mats: Vec<Vec<f32>> = group
            .materialize
            .iter()
            .map(|mr| vec![0f32; mr.dims.iter().product()])
            .collect();
        let n_ops = entries.len();
        if batch == 1 {
            {
                let m = &mut entries[0].2;
                m.fill_from_nchw_f32(&x.data, m.in_h, m.in_w, None)?;
            }
            let mut k = 0usize;
            while k < n_ops {
                if k > 0 && !group.ops[k].direct {
                    let pre = group.ops[k].pre_act;
                    let (left, right) = entries.split_at_mut(k);
                    let prev = &left[k - 1].2;
                    let cur = &mut right[0].2;
                    let src = prev.out_native();
                    match pre {
                        Some(NativeAct::HardSwish(p)) => {
                            cur.fill_from_native_hswish(
                                src, prev.out_h, prev.out_w, prev.out_ws, p,
                            )?;
                        }
                        Some(NativeAct::Clip { min, max }) => {
                            cur.fill_from_native(
                                src, prev.out_h, prev.out_w, prev.out_ws, None,
                                Some((min, max)), None,
                            )?;
                        }
                        Some(NativeAct::Leaky(a)) => {
                            cur.fill_from_native(
                                src, prev.out_h, prev.out_w, prev.out_ws, None,
                                None, Some(a),
                            )?;
                        }
                        None => {
                            cur.fill_from_native(
                                src, prev.out_h, prev.out_w, prev.out_ws, None,
                                None, None,
                            )?;
                        }
                    }
                }
                let mut e = k + 1;
                while e < n_ops {
                    let prev_has_mat =
                        group.materialize.iter().any(|m| m.from_op == e - 1);
                    if prev_has_mat || !group.ops[e].direct {
                        break;
                    }
                    e += 1;
                }
                let last_has_mat =
                    group.materialize.iter().any(|m| m.from_op == e - 1);
                let last_is_last = e == n_ops;
                let last_need_sync = last_is_last
                    || last_has_mat
                    || (e < n_ops && !group.ops[e].direct);
                if e > k + 1
                    && std::env::var("RSRCNN_NO_CONV_BATCH").as_deref() != Ok("1")
                {
                    crate::ops::ensure_family(dev, crate::ops::FAMILY_CNA)?;
                    let mut phases = Vec::with_capacity(e - k);
                    for j in k..e {
                        phases.push(entries[j].2.make_submit(true));
                    }
                    match dev.submit_batch(&mut phases, 6000) {
                        Ok(_) => {
                            if last_need_sync {
                                entries[e - 1].2.sync_out_range()?;
                            }
                        }
                        Err(err)
                            if matches!(
                                err.raw_os_error(),
                                Some(1) | Some(13) | Some(16) | Some(22) | Some(25) | Some(38)
                            ) =>
                        {
                            for j in k..e {
                                let sync = j + 1 == e && last_need_sync;
                                entries[j].2.submit_with_sync(dev, sync)?;
                            }
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    for j in k..e {
                        let is_last = j + 1 == n_ops;
                        let has_mat =
                            group.materialize.iter().any(|m| m.from_op == j);
                        let need_sync = is_last
                            || has_mat
                            || (!is_last && !group.ops[j + 1].direct);
                        entries[j].2.submit_with_sync(dev, need_sync)?;
                    }
                }
                emit_materialize_for_op(group, &entries, slots, k);
                if e > k + 1 {
                    for j in k + 1..e {
                        emit_materialize_for_op(group, &entries, slots, j);
                    }
                }
                k = e;
            }
            let last = &entries.last().unwrap().2;
            let data = match group.final_act {
                Some(NativeAct::Leaky(a)) => last.read_out_f32_act(Some(a), None),
                Some(NativeAct::Clip { min, max }) => {
                    last.read_out_f32_act(None, Some((min, max)))
                }
                Some(NativeAct::HardSwish(_)) | None => {
                    let mut d = last.read_out_f32();
                    if let Some(act) = group.final_act {
                        apply_native_act(&mut d, act);
                    }
                    d
                }
            };
            Ok(Tensor {
                dims: group.out_dims.clone(),
                data,
            })
        } else {
            for bi in 0..batch {
                {
                    let m = &mut entries[0].2;
                    let src = &x.data[bi * in_plane..(bi + 1) * in_plane];
                    m.fill_from_nchw_f32(src, m.in_h, m.in_w, None)?;
                }
                for k in 0..n_ops {
                    if k > 0 && !group.ops[k].direct {
                        let pre = group.ops[k].pre_act;
                        let (clamp, leaky, hswish) = match pre {
                            Some(NativeAct::Clip { min, max }) => {
                                (Some((min, max)), None, None)
                            }
                            Some(NativeAct::Leaky(a)) => (None, Some(a), None),
                            Some(NativeAct::HardSwish(p)) => (None, None, Some(p)),
                            None => (None, None, None),
                        };
                        let (left, right) = entries.split_at_mut(k);
                        let prev = &left[k - 1].2;
                        let cur = &mut right[0].2;
                        let src = prev.out_native();
                        if let Some(p) = hswish {
                            cur.fill_from_native_hswish(
                                src, prev.out_h, prev.out_w, prev.out_ws, p,
                            )?;
                        } else {
                            cur.fill_from_native(
                                src, prev.out_h, prev.out_w, prev.out_ws, None,
                                clamp, leaky,
                            )?;
                        }
                    }
                    let is_last = k + 1 == n_ops;
                    let has_mat =
                        group.materialize.iter().any(|m| m.from_op == k);
                    let need_sync = is_last
                        || has_mat
                        || (!is_last && !group.ops[k + 1].direct);
                    entries[k].2.submit_with_sync(dev, need_sync)?;
                    if has_mat {
                        for (mi, mr) in group.materialize.iter().enumerate() {
                            if mr.from_op == k {
                                let mut d = entries[k].2.read_out_f32();
                                if let Some(act) = mr.act {
                                    apply_native_act(&mut d, act);
                                }
                                let item: usize = mr.dims[1..].iter().product();
                                if d.len() != item || mats[mi].len() != batch * item {
                                    return Err(err("native chain materialize shape mismatch"));
                                }
                                mats[mi][bi * item..(bi + 1) * item]
                                    .copy_from_slice(&d);
                            }
                        }
                    }
                }
                let last = &entries.last().unwrap().2;
                let mut d = last.read_out_f32();
                if let Some(act) = group.final_act {
                    apply_native_act(&mut d, act);
                }
                if d.len() != final_item {
                    return Err(err("native chain output size mismatch"));
                }
                final_data.extend_from_slice(&d);
            }
            for (mr, data) in group.materialize.iter().zip(mats.into_iter()) {
                slots[mr.slot] = Some(Tensor {
                    dims: mr.dims.clone(),
                    data,
                });
            }
            Ok(Tensor {
                dims: group.out_dims.clone(),
                data: final_data,
            })
        }
    })();
    for (idx, dslot, m) in entries {
        if let Some(ds) = dslot {
            if let Some(v) = plan
                .direct_models
                .get_mut(group.start)
                .and_then(|v| v.as_mut())
            {
                v[ds] = Some(m);
            }
        } else if let Some(slot) = plan.convs.get_mut(idx) {
            *slot = Some(m);
        }
    }
    res
}

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

#[derive(Debug, Clone)]
struct ConstVal {
    dims: Vec<usize>,
    vals: Vec<i64>,
}

fn const_binary_fold(
    a: &ConstVal,
    b: &ConstVal,
    op: &str,
) -> io::Result<ConstVal> {
    let (od, ast, bst) = broadcast_dims(&a.dims, &b.dims)?;
    let total: usize = od.iter().product();
    let mut vals = Vec::with_capacity(total);
    for idx in 0..total {
        let mut rem = idx;
        let mut ai = 0usize;
        let mut bi = 0usize;
        for d in (0..od.len()).rev() {
            let c = rem % od[d].max(1);
            rem /= od[d].max(1);
            ai += c * ast[d];
            bi += c * bst[d];
        }
        let x = a.vals[ai];
        let y = b.vals[bi];
        let v = match op {
            "Add" => x + y,
            "Sub" => x - y,
            "Mul" => x * y,
            "Div" => {
                if y == 0 {
                    return Err(err("constant Div by zero"));
                }
                ((x as f64) / (y as f64)).round() as i64
            }
            "IntDiv" => {
                if y == 0 {
                    return Err(err("constant Div by zero"));
                }
                ((x as f64) / (y as f64)).trunc() as i64
            }
            _ => return Err(err("unsupported const binary op")),
        };
        vals.push(v);
    }
    Ok(ConstVal { dims: od, vals })
}

fn const_binary_f32_fold(
    a: &ConstVal,
    af: &[f32],
    b: &ConstVal,
    bf: &[f32],
    op: &str,
) -> io::Result<(Vec<usize>, Vec<f32>)> {
    let (od, ast, bst) = broadcast_dims(&a.dims, &b.dims)?;
    let total: usize = od.iter().product();
    let mut vals = Vec::with_capacity(total);
    for idx in 0..total {
        let mut rem = idx;
        let mut ai = 0usize;
        let mut bi = 0usize;
        for d in (0..od.len()).rev() {
            let c = rem % od[d].max(1);
            rem /= od[d].max(1);
            ai += c * ast[d];
            bi += c * bst[d];
        }
        let x = af[ai];
        let y = bf[bi];
        let v = match op {
            "Add" => x + y,
            "Sub" => x - y,
            "Mul" => x * y,
            "Div" => {
                if y == 0.0 {
                    return Err(err("constant Div by zero"));
                }
                x / y
            }
            _ => return Err(err("unsupported const binary f32 op")),
        };
        vals.push(v);
    }
    Ok((od, vals))
}

fn normalize_slice_params(
    dims: &[usize],
    starts_i: &[i64],
    ends_i: &[i64],
    axes_i: &[i64],
    steps_i: &[i64],
) -> io::Result<(Vec<usize>, Vec<usize>, Vec<bool>, Vec<usize>)> {
    let rank = dims.len();
    if starts_i.len() != ends_i.len() {
        return Err(err("Slice starts/ends length mismatch"));
    }
    let mut starts: Vec<i64> = vec![0; rank];
    let mut ends: Vec<i64> = dims.iter().map(|&x| x as i64).collect();
    let mut steps: Vec<i64> = vec![1; rank];
    let mut rev = vec![false; rank];
    for k in 0..starts_i.len() {
        let ax = if k < axes_i.len() {
            let a = axes_i[k];
            if a < 0 {
                (rank as i64 + a) as usize
            } else {
                a as usize
            }
        } else if axes_i.is_empty() {
            k
        } else {
            return Err(err("Slice axes length mismatch"));
        };
        if ax >= rank {
            return Err(err("Slice axis out of range"));
        }
        let n = dims[ax] as i64;
        let mut st = starts_i[k];
        let mut en = ends_i[k];
        let sp = if k < steps_i.len() { steps_i[k] } else { 1 };
        if sp == 0 {
            return Err(err("Slice zero step unsupported"));
        }
        if sp > 0 {
            if st < 0 {
                st += n;
            }
            if en < 0 {
                en += n;
            }
            starts[ax] = st.clamp(0, n);
            ends[ax] = en.clamp(0, n);
            steps[ax] = sp;
        } else {
            if st < 0 {
                st += n;
            }
            if en < 0 {
                en += n;
            }
            // Python/ONNX negative-step clamping: valid indices [-1, n-1].
            let st = st.clamp(-1, (n - 1).max(-1));
            let en = en.clamp(-1, (n - 1).max(-1));
            starts[ax] = if st >= 0 { st } else { 0 };
            ends[ax] = en;
            steps[ax] = -sp;
            rev[ax] = true;
        }
    }
    let mut out_dims = vec![0usize; rank];
    for i in 0..rank {
        if rev[i] {
            let st = starts[i] as i64;
            let en = ends[i];
            out_dims[i] = if st > en {
                ((st - en + steps[i] as i64 - 1) / steps[i] as i64) as usize
            } else {
                0
            };
        } else {
            let st = starts[i] as i64;
            let en = ends[i];
            out_dims[i] = if en > st {
                ((en - st + steps[i] as i64 - 1) / steps[i] as i64) as usize
            } else {
                0
            };
        }
    }
    Ok((
        starts.iter().map(|&x| x.max(0) as usize).collect(),
        steps.iter().map(|&x| x.max(1) as usize).collect(),
        rev,
        out_dims,
    ))
}

fn slice_const(
    c: &ConstVal,
    starts: &[usize],
    steps: &[usize],
    rev: &[bool],
    out_dims: &[usize],
) -> Vec<i64> {
    let rank = c.dims.len();
    let mut src_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        src_strides[i] = src_strides[i + 1] * c.dims[i + 1];
    }
    let total: usize = out_dims.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut counters = vec![0usize; rank];
    for _ in 0..total {
        let mut si = 0usize;
        for i in 0..rank {
            let pos = if rev[i] {
                starts[i].saturating_sub(counters[i] * steps[i])
            } else {
                starts[i] + counters[i] * steps[i]
            };
            si += pos * src_strides[i];
        }
        out.push(c.vals[si]);
        for i in (0..rank).rev() {
            counters[i] += 1;
            if counters[i] < out_dims[i] {
                break;
            }
            counters[i] = 0;
        }
    }
    out
}

struct Compiler<'a> {
    graph: &'a crate::onnx::Graph,
    shapes: HashMap<String, Vec<usize>>,
    consts: HashMap<String, ConstVal>,
    fconsts: HashMap<String, Tensor>,
    layers: Vec<Layer>,
    /// Names of tensors whose ONNX element type is an integer type.
    int_tensors: HashSet<String>,
}

fn dtype_is_int(dt: DType) -> bool {
    matches!(
        dt,
        DType::Int8
            | DType::Int16
            | DType::Int32
            | DType::Int64
            | DType::Uint8
            | DType::Uint16
            | DType::Uint32
            | DType::Uint64
    )
}

fn f32_tensor_to_u16(t: &OnnxTensor) -> io::Result<Vec<u16>> {
    let v = t.as_f32().map_err(err)?;
    Ok(v.into_iter().map(from_f32).collect())
}

fn scalar_f32(graph: &crate::onnx::Graph, name: &str) -> io::Result<f32> {
    if let Some(t) = graph.initializers.get(name) {
        let v = t.as_f32().map_err(err)?;
        return v
            .first()
            .copied()
            .ok_or_else(|| err(format!("empty scalar initializer {name}")));
    }
    Err(err(format!("missing scalar initializer {name}")))
}

fn broadcast_dims(a: &[usize], b: &[usize]) -> io::Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    // Returns (out_dims, a_strides, b_strides) with right-aligned broadcast.
    let rank = a.len().max(b.len());
    let mut ad = vec![1usize; rank];
    let mut bd = vec![1usize; rank];
    ad[rank - a.len()..].copy_from_slice(a);
    bd[rank - b.len()..].copy_from_slice(b);
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        if ad[i] != bd[i] && ad[i] != 1 && bd[i] != 1 {
            return Err(err("incompatible broadcast dims"));
        }
        out[i] = ad[i].max(bd[i]);
    }
    let strides = |dims: &[usize], target: &[usize]| -> Vec<usize> {
        let mut st = vec![0usize; rank];
        let mut s = 1usize;
        for i in (0..rank).rev() {
            st[i] = if dims[i] == 1 { 0 } else { s };
            s *= dims[i];
        }
        st
    };
    let a_st = strides(&ad, &out);
    let b_st = strides(&bd, &out);
    Ok((out, a_st, b_st))
}

fn parse_einsum_eq(eq: &str) -> io::Result<(Vec<String>, String)> {
    if eq.contains('.') || eq.contains(' ') {
        return Err(err(format!("Einsum: unsupported equation {eq}")));
    }
    let mut it = eq.split("->");
    let lhs = it.next().ok_or_else(|| err("Einsum: bad equation"))?;
    let rhs = it.next().unwrap_or("").to_string();
    if it.next().is_some() {
        return Err(err("Einsum: bad equation"));
    }
    let pats: Vec<String> = if lhs.is_empty() {
        Vec::new()
    } else {
        lhs.split(',').map(|s| s.to_string()).collect()
    };
    Ok((pats, rhs))
}

fn broadcast_strides_of(dims: &[usize], target: &[usize]) -> Vec<usize> {
    let rank = target.len();
    let mut d = vec![1usize; rank];
    if dims.len() <= rank {
        d[rank - dims.len()..].copy_from_slice(dims);
    }
    let mut st = vec![0usize; rank];
    let mut s = 1usize;
    for i in (0..rank).rev() {
        st[i] = if d[i] == 1 { 0 } else { s };
        s *= d[i];
    }
    st
}

fn broadcast_offset(mut idx: usize, target: &[usize], strides: &[usize]) -> usize {
    let mut off = 0usize;
    for i in (0..target.len()).rev() {
        let c = idx % target[i];
        idx /= target[i];
        off += c * strides[i];
    }
    off
}

impl<'a> Compiler<'a> {
    fn dims(&self, name: &str) -> io::Result<Vec<usize>> {
        if let Some(d) = self.shapes.get(name) {
            return Ok(d.clone());
        }
        if let Some(t) = self.graph.initializers.get(name) {
            return Ok(t.dims.clone());
        }
        if let Some(c) = self.consts.get(name) {
            return Ok(c.dims.clone());
        }
        Err(err(format!("unknown shape for {name}")))
    }

    fn const_val(&self, name: &str) -> io::Result<ConstVal> {
        if let Some(c) = self.consts.get(name) {
            return Ok(c.clone());
        }
        if let Some(t) = self.graph.initializers.get(name) {
            let vals = match t.as_i64() {
                Ok(v) => v,
                Err(_) => t
                    .as_f32()
                    .map_err(err)?
                    .into_iter()
                    .map(|x| x.round() as i64)
                    .collect(),
            };
            return Ok(ConstVal {
                dims: t.dims.clone(),
                vals,
            });
        }
        Err(err(format!("{name} is not a constant")))
    }

    fn const_f32(&self, name: &str) -> io::Result<Vec<f32>> {
        if let Some(t) = self.fconsts.get(name) {
            return Ok(t.data.clone());
        }
        if let Some(t) = self.graph.initializers.get(name) {
            return match t.as_f32() {
                Ok(v) => Ok(v),
                Err(_) => Ok(t
                    .as_i64()
                    .map_err(err)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect()),
            };
        }
        if let Some(t) = self.consts.get(name) {
            return Ok(t.vals.iter().map(|&v| v as f32).collect());
        }
        Err(err(format!("{name} is not a constant tensor")))
    }

    fn const_f32_at(&self, name: &str, idx: usize) -> io::Result<f32> {
        self.const_f32(name)?
            .get(idx)
            .copied()
            .ok_or_else(|| err(format!("{name} constant index {idx} out of range")))
    }

    fn is_int_tensor(&self, name: &str) -> bool {
        self.int_tensors.contains(name)
            || self
                .graph
                .initializers
                .get(name)
                .map(|t| dtype_is_int(t.dtype))
                .unwrap_or(false)
    }

    fn emit(&mut self, op: LayerOp, inputs: Vec<String>, output: String, dims: Vec<usize>) {
        self.shapes.insert(output.clone(), dims);
        self.layers.push(Layer {
            op,
            inputs,
            output,
        });
    }

    fn compile_node(&mut self, node: &crate::onnx::Node) -> io::Result<()> {
        let out0 = node
            .outputs
            .first()
            .cloned()
            .ok_or_else(|| err(format!("node {} has no output", node.name)))?;
        match node.op_type.as_str() {
            "Constant" => {
                let t = node
                    .attr_tensor("value")
                    .ok_or_else(|| err(format!("Constant {} has no value tensor", node.name)))?;
                let vals = match t.as_i64() {
                    Ok(v) => v,
                    Err(_) => t
                        .as_f32()
                        .map_err(err)?
                        .iter()
                        .map(|&v| v.round() as i64)
                        .collect(),
                };
                self.shapes.insert(out0.clone(), t.dims.clone());
                if let Ok(v) = t.as_f32() {
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: t.dims.clone(),
                            data: v,
                        },
                    );
                } else if let Ok(v) = t.as_i64() {
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: t.dims.clone(),
                            data: v.into_iter().map(|x| x as f32).collect(),
                        },
                    );
                }
                self.consts.insert(
                    out0,
                    ConstVal {
                        dims: t.dims.clone(),
                        vals,
                    },
                );
            }
            "Shape" => {
                let d = self.dims(&node.inputs[0])?;
                self.consts.insert(
                    out0.clone(),
                    ConstVal {
                        dims: vec![d.len()],
                        vals: d.iter().map(|&x| x as i64).collect(),
                    },
                );
                self.shapes.insert(out0, vec![d.len()]);
            }
            "Gather" => {
                let data_dims = self.dims(&node.inputs[0])?;
                let idx_dims = self.dims(&node.inputs[1])?;
                let axis_raw = node.attr_int("axis").unwrap_or(0);
                let axis_i = if axis_raw < 0 {
                    data_dims.len() as i64 + axis_raw
                } else {
                    axis_raw
                };
                if axis_i < 0 || axis_i >= data_dims.len() as i64 {
                    return Err(err(format!("Gather {}: bad axis {axis_raw}", node.name)));
                }
                let axis = axis_i as usize;
                let mut dims = data_dims[..axis].to_vec();
                dims.extend(idx_dims.iter().copied());
                dims.extend(data_dims[axis + 1..].iter().copied());
                if let Ok(idx) = self.const_val(&node.inputs[1]) {
                    let outer: usize = data_dims[..axis].iter().product();
                    let inner: usize = data_dims[axis + 1..].iter().product();
                    let idx_total: usize = idx.dims.iter().product();
                    let axis_len = data_dims[axis];
                    let map_index = |j: usize| -> io::Result<usize> {
                        let mut ii = idx.vals[j];
                        if ii < 0 {
                            ii += axis_len as i64;
                        }
                        if ii < 0 || ii >= axis_len as i64 {
                            return Err(err("Gather index out of range"));
                        }
                        Ok(ii as usize)
                    };
                    let data_name = &node.inputs[0];
                    let data_is_const = self.graph.initializers.contains_key(data_name)
                        || self.consts.contains_key(data_name)
                        || self.fconsts.contains_key(data_name);
                    let mut folded = false;
                    if data_is_const {
                        if let Ok(data) = self.const_val(data_name) {
                            let mut out = Vec::with_capacity(outer * idx_total * inner);
                            for o in 0..outer {
                                for j in 0..idx_total {
                                    let ii = map_index(j)?;
                                    for k in 0..inner {
                                        out.push(data.vals[(o * axis_len + ii) * inner + k]);
                                    }
                                }
                            }
                            self.consts.insert(
                                out0.clone(),
                                ConstVal {
                                    dims: dims.clone(),
                                    vals: out,
                                },
                            );
                            folded = true;
                        }
                        if let Ok(fsrc) = self.const_f32(data_name) {
                            let mut fout = Vec::with_capacity(outer * idx_total * inner);
                            for o in 0..outer {
                                for j in 0..idx_total {
                                    let ii = map_index(j)?;
                                    for k in 0..inner {
                                        fout.push(fsrc[(o * axis_len + ii) * inner + k]);
                                    }
                                }
                            }
                            self.fconsts.insert(
                                out0.clone(),
                                Tensor {
                                    dims: dims.clone(),
                                    data: fout,
                                },
                            );
                            folded = true;
                        }
                    }
                    if !folded {
                        self.emit(
                            LayerOp::Cpu {
                                kind: CpuOp::Gather {
                                    axis,
                                    indices: idx.vals.clone(),
                                    idx_dims: idx.dims.clone(),
                                },
                            },
                            vec![node.inputs[0].clone()],
                            out0.clone(),
                            dims.clone(),
                        );
                    }
                } else if self.graph.initializers.contains_key(&node.inputs[0])
                    || self.fconsts.contains_key(&node.inputs[0])
                {
                    let table = self.const_f32(&node.inputs[0])?;
                    let data_dims = self.dims(&node.inputs[0])?;
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::GatherConst {
                                axis,
                                dims: data_dims,
                                table: Arc::new(table),
                            },
                        },
                        vec![node.inputs[1].clone()],
                        out0.clone(),
                        dims.clone(),
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::GatherDyn { axis } },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0.clone(),
                        dims.clone(),
                    );
                }
                self.shapes.insert(out0, dims);
            }
            "GatherElements" => {
                let data_dims = self.dims(&node.inputs[0])?;
                let idx_dims = self.dims(&node.inputs[1])?;
                let axis_raw = node.attr_int("axis").unwrap_or(0);
                let axis_i = if axis_raw < 0 { data_dims.len() as i64 + axis_raw } else { axis_raw };
                if axis_i < 0 || axis_i >= data_dims.len() as i64 || data_dims.len() != idx_dims.len() {
                    return Err(err(format!("GatherElements {}: bad shapes", node.name)));
                }
                let axis = axis_i as usize;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::GatherElements { axis } },
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    idx_dims,
                );
            }
            "Unsqueeze" => {
                let d = self.dims(&node.inputs[0])?;
                let axes: Vec<i64> = if let Some(a) = node.attr_ints("axes") {
                    a.to_vec()
                } else if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    self.const_val(&node.inputs[1])?.vals
                } else {
                    Vec::new()
                };
                let mut dims = d.clone();
                let out_rank = dims.len() + axes.len();
                let mut sorted: Vec<usize> = axes
                    .iter()
                    .map(|&a| {
                        let v = if a < 0 { out_rank as i64 + a } else { a };
                        v.max(0) as usize
                    })
                    .collect();
                sorted.sort_unstable();
                for a in sorted {
                    dims.insert(a.min(dims.len()), 1);
                }
                if let Ok(data) = self.const_val(&node.inputs[0]) {
                    self.consts.insert(
                        out0.clone(),
                        ConstVal {
                            dims: dims.clone(),
                            vals: data.vals,
                        },
                    );
                    if let Some(ft) = self.fconsts.get(&node.inputs[0]).cloned() {
                        self.fconsts.insert(out0.clone(), Tensor { dims: dims.clone(), data: ft.data });
                    }
                    self.shapes.insert(out0, dims);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        dims,
                    );
                }
            }
            "Concat"
                if node
                    .inputs
                    .iter()
                    .all(|n| self.consts.contains_key(n) || self.graph.initializers.contains_key(n)) =>
            {
                let first_d = self.dims(&node.inputs[0])?;
                let axis_raw = node.attr_int("axis").unwrap_or(0) as i64;
                let axis = if axis_raw < 0 { (first_d.len() as i64 + axis_raw) as usize } else { axis_raw as usize };
                let mut vals = Vec::new();
                let mut dims: Option<Vec<usize>> = None;
                for inp in &node.inputs {
                    let c = self.const_val(inp)?;
                    vals.extend(c.vals);
                    if dims.is_none() {
                        dims = Some(c.dims.clone());
                    } else {
                        dims.as_mut().unwrap()[axis] += c.dims[axis];
                    }
                }
                let dims = dims.ok_or_else(|| err("Concat without inputs"))?;
                self.consts.insert(
                    out0.clone(),
                    ConstVal {
                        dims: dims.clone(),
                        vals,
                    },
                );
                self.shapes.insert(out0, dims);
            }
            "Reshape" => {
                let in_dims = self.dims(&node.inputs[0])?;
                let target = self.const_val(&node.inputs[1])?.vals;
                let numel: usize = in_dims.iter().product();
                let mut dims = Vec::with_capacity(target.len());
                let mut infer_at = None;
                let mut known = 1usize;
                for (i, &v) in target.iter().enumerate() {
                    if v == 0 {
                        dims.push(in_dims.get(i).copied().unwrap_or(1));
                        known *= dims[i];
                    } else if v == -1 {
                        dims.push(1);
                        infer_at = Some(i);
                    } else {
                        dims.push(v as usize);
                        known *= v as usize;
                    }
                }
                if let Some(i) = infer_at {
                    dims[i] = numel / known.max(1);
                }
                if dims.iter().product::<usize>() != numel {
                    return Err(err(format!(
                        "Reshape {}: cannot reshape {:?} to {:?}",
                        node.name, in_dims, dims
                    )));
                }
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    let data = if let Some(ft) = self.fconsts.get(&node.inputs[0]) {
                        ft.data.clone()
                    } else {
                        c.vals.iter().map(|&v| v as f32).collect()
                    };
                    self.shapes.insert(out0.clone(), dims.clone());
                    self.consts.insert(out0.clone(), ConstVal { dims: dims.clone(), vals: c.vals });
                    self.fconsts.insert(out0.clone(), Tensor { dims: dims.clone(), data });
                    self.shapes.insert(out0, dims);
                } else {
                    self.emit(
                        LayerOp::Reshape { dims: dims.clone() },
                        vec![node.inputs[0].clone()],
                        out0,
                        dims,
                    );
                }
            }
            "Conv" => {
                let xd = self.dims(&node.inputs[0])?;
                let rank = xd.len();
                if (rank != 4 && rank != 3) || xd[0] == 0 {
                    return Err(err(format!("Conv {}: bad input dims {:?}", node.name, xd)));
                }
                let (in_c, in_h, in_w) = if rank == 3 {
                    (xd[1], 1usize, xd[2])
                } else {
                    (xd[1], xd[2], xd[3])
                };
                let wdims = self.dims(&node.inputs[1])?;
                let wf = self.const_f32(&node.inputs[1])?;
                if wdims.len() != rank {
                    return Err(err(format!("Conv {}: bad weight dims {:?}", node.name, wdims)));
                }
                let out_c = wdims[0];
                if wdims[1] * (node.attr_int("group").unwrap_or(1) as usize) != in_c {
                    return Err(err(format!("Conv {}: weight in_c mismatch", node.name)));
                }
                let kh0 = if rank == 3 { 1 } else { wdims[2] };
                let kw0 = if rank == 3 { wdims[2] } else { wdims[3] };
                let dil = node.attr_ints("dilations").map(|d| d.to_vec()).unwrap_or_default();
                let (dh, dw) = if rank == 3 {
                    (1usize, dil.first().copied().unwrap_or(1).max(1) as usize)
                } else {
                    (
                        dil.first().copied().unwrap_or(1).max(1) as usize,
                        dil.get(1).copied().unwrap_or(1).max(1) as usize,
                    )
                };
                let kh = (kh0 - 1) * dh + 1;
                let kw = (kw0 - 1) * dw + 1;
                let group = node.attr_int("group").unwrap_or(1) as usize;
                let mut strides: Vec<usize> = node
                    .attr_ints("strides")
                    .map(|p| p.iter().map(|&x| x as usize).collect())
                    .unwrap_or_else(|| if rank == 3 { vec![1] } else { vec![1, 1] });
                if rank == 3 {
                    strides = vec![1, *strides.first().unwrap_or(&1)];
                } else if strides.len() == 1 {
                    strides.push(strides[0]);
                }
                let raw_pads: Vec<usize> = node
                    .attr_ints("pads")
                    .map(|p| p.iter().map(|&x| x as usize).collect())
                    .unwrap_or_default();
                let mut pads: Vec<usize> = if rank == 3 {
                    vec![0, *raw_pads.first().unwrap_or(&0), 0, *raw_pads.get(1).unwrap_or(raw_pads.first().unwrap_or(&0))]
                } else if raw_pads.len() == 4 {
                    raw_pads
                } else {
                    vec![0, 0, 0, 0]
                };
                if let Some(Attr::Bytes(b)) = node.attrs.get("auto_pad") {
                    let ap = String::from_utf8_lossy(b);
                    if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                        let out_h = (in_h + strides[0] - 1) / strides[0];
                        let out_w = (in_w + strides[1] - 1) / strides[1];
                        let th = ((out_h - 1) * strides[0] + kh).saturating_sub(in_h);
                        let tw = ((out_w - 1) * strides[1] + kw).saturating_sub(in_w);
                        let (pt, pb, pl, pr) = if ap == "SAME_LOWER" {
                            ((th + 1) / 2, th / 2, (tw + 1) / 2, tw / 2)
                        } else {
                            (th / 2, th - th / 2, tw / 2, tw - tw / 2)
                        };
                        pads = vec![pt, pl, pb, pr];
                    } else if ap != "NOTSET" && !ap.is_empty() {
                        return Err(err(format!("Conv {}: auto_pad {ap} unsupported", node.name)));
                    }
                }
                let shape = Conv2dShape {
                    in_c,
                    in_h,
                    in_w,
                    out_c,
                    kh,
                    kw,
                    groups: group,
                    stride_h: strides[0],
                    stride_w: strides[1],
                    pad_top: pads[0],
                    pad_left: pads[1],
                    pad_bottom: pads[2],
                    pad_right: pads[3],
                };
                let out_h = shape.out_h();
                let out_w = shape.out_w();
                let wf_dil: Vec<f32> = if dh == 1 && dw == 1 {
                    wf
                } else {
                    let in_per_g = wdims[1];
                    let mut out = vec![0f32; out_c * in_per_g * kh * kw];
                    for oc in 0..out_c {
                        for ic in 0..in_per_g {
                            for ki in 0..kh0 {
                                for kj in 0..kw0 {
                                    let src = ((oc * in_per_g + ic) * kh0 + ki) * kw0 + kj;
                                    let dst = ((oc * in_per_g + ic) * kh + ki * dh) * kw + kj * dw;
                                    out[dst] = wf[src];
                                }
                            }
                        }
                    }
                    out
                };
                let weight: Vec<u16> = wf_dil.iter().map(|&x| from_f32(x)).collect();
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(self.const_f32(&node.inputs[2])?)
                } else {
                    None
                };
                let od = if rank == 3 {
                    vec![xd[0], out_c, out_w]
                } else {
                    vec![xd[0], out_c, out_h, out_w]
                };
                self.emit(
                    LayerOp::Conv { shape, weight, bias },
                    vec![node.inputs[0].clone()],
                    out0,
                    od,
                );
            }
            "ConvTranspose" => {
                let xd = self.dims(&node.inputs[0])?;
                let rank = xd.len();
                if (rank != 4 && rank != 3) || xd[0] == 0 {
                    return Err(err(format!("ConvTranspose {}: bad input dims {:?}", node.name, xd)));
                }
                let (in_c, in_h, in_w) = if rank == 3 {
                    (xd[1], 1usize, xd[2])
                } else {
                    (xd[1], xd[2], xd[3])
                };
                let wdims = self.dims(&node.inputs[1])?;
                let wf = self.const_f32(&node.inputs[1])?;
                if wdims.len() != rank {
                    return Err(err(format!("ConvTranspose {}: bad weight dims {:?}", node.name, wdims)));
                }
                let groups = node.attr_int("group").unwrap_or(1) as usize;
                let kh = if rank == 3 { 1 } else { wdims[2] };
                let kw = if rank == 3 { wdims[2] } else { wdims[3] };
                let out_c = wdims[1] * groups;
                if wdims[0] != in_c {
                    return Err(err(format!("ConvTranspose {}: weight in_c mismatch", node.name)));
                }
                let strides = node.attr_ints("strides").map(|v| v.to_vec()).unwrap_or_else(|| if rank == 3 { vec![1] } else { vec![1, 1] });
                let (sh, sw) = if rank == 3 {
                    (1usize, strides[0] as usize)
                } else {
                    (strides[0] as usize, strides[1] as usize)
                };
                let pads = node.attr_ints("pads").map(|v| v.to_vec()).unwrap_or_default();
                let (pt, pl, pb, pr) = if rank == 3 {
                    (0usize, pads.first().copied().unwrap_or(0) as usize, 0usize, pads.get(1).copied().unwrap_or(pads.first().copied().unwrap_or(0)) as usize)
                } else {
                    (pads.first().copied().unwrap_or(0) as usize, pads.get(1).copied().unwrap_or(0) as usize, pads.get(2).copied().unwrap_or(0) as usize, pads.get(3).copied().unwrap_or(0) as usize)
                };
                let out_pad_raw = node.attr_ints("output_padding").map(|v| v.to_vec()).unwrap_or_default();
                let (oph, opw) = if rank == 3 {
                    (0usize, out_pad_raw.first().copied().unwrap_or(0) as usize)
                } else {
                    (out_pad_raw.first().copied().unwrap_or(0) as usize, out_pad_raw.get(1).copied().unwrap_or(0) as usize)
                };
                let out_h = (in_h - 1) * sh + kh + oph - pt - pb;
                let out_w = (in_w - 1) * sw + kw + opw - pl - pr;
                let weight = wf;
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(self.const_f32(&node.inputs[2])?)
                } else {
                    None
                };
                let od = if rank == 3 {
                    vec![xd[0], out_c, out_w]
                } else {
                    vec![xd[0], out_c, out_h, out_w]
                };
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::ConvTranspose {
                            weight,
                            bias,
                            groups,
                            kh,
                            kw,
                            stride_h: sh,
                            stride_w: sw,
                            pad_top: pt,
                            pad_left: pl,
                            out_h,
                            out_w,
                        },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    od,
                );
            }
            "Cast" => {
                let d = self.dims(&node.inputs[0])?;
                if let Some(to) = node.attr_int("to") {
                    if dtype_is_int(DType::from_i32(to as i32)) {
                        self.int_tensors.insert(out0.clone());
                    } else {
                        self.int_tensors.remove(&out0);
                    }
                }
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    if let Some(ft) = self.fconsts.get(&node.inputs[0]).cloned() {
                        self.fconsts.insert(out0.clone(), ft);
                    }
                    self.consts.insert(out0.clone(), c);
                    self.shapes.insert(out0, d);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        d,
                    );
                }
            }
            "Pow" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let (od, _, _) = broadcast_dims(&da, &db)?;
                let square = self
                    .const_val(&node.inputs[1])
                    .ok()
                    .filter(|c| c.vals.len() == 1 && c.vals[0] == 2)
                    .is_some();
                if square && od == da {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Square },
                        vec![node.inputs[0].clone()],
                        out0,
                        od,
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Pow },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0,
                        od,
                    );
                }
            }
            "Div" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let integer = self.is_int_tensor(&node.inputs[0]) || self.is_int_tensor(&node.inputs[1]);
                if let (Ok(a), Ok(b)) = (
                    self.const_val(&node.inputs[0]),
                    self.const_val(&node.inputs[1]),
                ) {
                    let (od, fvals) = if integer {
                        let c = const_binary_fold(&a, &b, "IntDiv")?;
                        (c.dims, c.vals.iter().map(|&v| v as f32).collect())
                    } else {
                        let af = self.const_f32(&node.inputs[0])?;
                        let bf = self.const_f32(&node.inputs[1])?;
                        const_binary_f32_fold(&a, &af, &b, &bf, "Div")?
                    };
                    let c = ConstVal {
                        dims: od.clone(),
                        vals: fvals.iter().map(|&v| v.round() as i64).collect(),
                    };
                    self.shapes.insert(out0.clone(), c.dims.clone());
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: od,
                            data: fvals,
                        },
                    );
                    self.consts.insert(out0, c);
                } else {
                    let (od, _, _) = broadcast_dims(&da, &db)?;
                    if integer {
                        self.int_tensors.insert(out0.clone());
                    }
                    self.emit(
                        LayerOp::Cpu { kind: if integer { CpuOp::IntDiv } else { CpuOp::Div } },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0,
                        od,
                    );
                }
            }
            "Log" => {
                let d = self.dims(&node.inputs[0])?;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Log },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "Clip" => {
                let mut min = f32::NEG_INFINITY;
                let mut max = f32::INFINITY;
                if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    min = self.const_f32_at(&node.inputs[1], 0)?;
                }
                if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    max = self.const_f32_at(&node.inputs[2], 0)?;
                }
                if let Some(v) = node.attr_float("min") {
                    min = v;
                }
                if let Some(v) = node.attr_float("max") {
                    max = v;
                }
                let d = self.dims(&node.inputs[0])?;
                self.emit(
                    LayerOp::Clip { min, max },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "Add" | "Sub" | "Mul" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                if let (Ok(a), Ok(b)) = (
                    self.const_val(&node.inputs[0]),
                    self.const_val(&node.inputs[1]),
                ) {
                    let af = self.const_f32(&node.inputs[0])?;
                    let bf = self.const_f32(&node.inputs[1])?;
                    let (od, fvals) =
                        const_binary_f32_fold(&a, &af, &b, &bf, node.op_type.as_str())?;
                    let c = ConstVal {
                        dims: od.clone(),
                        vals: fvals.iter().map(|&v| v.round() as i64).collect(),
                    };
                    self.shapes.insert(out0.clone(), c.dims.clone());
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: od,
                            data: fvals,
                        },
                    );
                    self.consts.insert(out0, c);
                } else {
                    let (od, _, _) = broadcast_dims(&da, &db)?;
                    let op = match node.op_type.as_str() {
                        "Add" => EltwiseOp::Add,
                        "Sub" => EltwiseOp::Sub,
                        _ => EltwiseOp::Mul,
                    };
                    self.emit(
                        LayerOp::Eltwise { op },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0,
                        od,
                    );
                }
            }
            "Max" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let (od, _, _) = broadcast_dims(&da, &db)?;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::MaxEl },
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    od,
                );
            }
            "Relu" => {
                let d = self.dims(&node.inputs[0])?;
                self.emit(
                    LayerOp::Clip {
                        min: 0.0,
                        max: f32::INFINITY,
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "LeakyRelu" => {
                let alpha = node.attr_float("alpha").unwrap_or(0.01);
                let d = self.dims(&node.inputs[0])?;
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::LeakyRelu { alpha },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "HardSigmoid" => {
                let alpha = node.attr_float("alpha").unwrap_or(0.2);
                let beta = node.attr_float("beta").unwrap_or(0.5);
                let d = self.dims(&node.inputs[0])?;
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::HardSigmoid { alpha, beta },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "Sigmoid" | "Sqrt" | "Exp" | "Abs" | "Neg" | "Erf" | "Sin" | "Cos"
            | "Tan" | "Tanh" => {
                let d = self.dims(&node.inputs[0])?;
                let kind = match node.op_type.as_str() {
                    "Sigmoid" => CpuOp::Sigmoid,
                    "Sqrt" => CpuOp::Sqrt,
                    "Exp" => CpuOp::Exp,
                    "Abs" => CpuOp::Abs,
                    "Erf" => CpuOp::Erf,
                    "Sin" => CpuOp::Sin,
                    "Cos" => CpuOp::Cos,
                    "Tan" => CpuOp::Tan,
                    "Tanh" => CpuOp::Tanh,
                    _ => CpuOp::Neg,
                };
                self.emit(
                    LayerOp::Cpu { kind },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "Softmax" => {
                let axis = node.attr_int("axis").unwrap_or(-1) as i64;
                let d = self.dims(&node.inputs[0])?;
                let rank = d.len();
                let axis = if axis < 0 { rank as i64 + axis } else { axis } as usize;
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::Softmax { axis },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "MaxPool" => {
                let xd = self.dims(&node.inputs[0])?;
                if xd.len() != 4 || xd[0] != 1 {
                    return Err(err(format!("MaxPool {}: bad dims {:?}", node.name, xd)));
                }
                let kernel: Vec<usize> = node
                    .attr_ints("kernel_shape")
                    .map(|k| k.iter().map(|&x| x as usize).collect())
                    .ok_or_else(|| err(format!("MaxPool {}: no kernel_shape", node.name)))?;
                let strides: Vec<usize> = node
                    .attr_ints("strides")
                    .map(|k| k.iter().map(|&x| x as usize).collect())
                    .unwrap_or_else(|| vec![1, 1]);
                let pads: Vec<usize> = node
                    .attr_ints("pads")
                    .map(|p| p.iter().map(|&x| x as usize).collect())
                    .unwrap_or_else(|| vec![0, 0, 0, 0]);
                let shape = PoolShape {
                    in_h: xd[2],
                    in_w: xd[3],
                    channels: 8,
                    out_h: (xd[2] + pads[0] + pads[2] - kernel[0]) / strides[0] + 1,
                    out_w: (xd[3] + pads[1] + pads[3] - kernel[1]) / strides[1] + 1,
                    kernel_h: kernel[0],
                    kernel_w: kernel[1],
                    stride_h: strides[0],
                    stride_w: strides[1],
                    padding: (pads[0], pads[1], pads[2], pads[3]),
                };
                if kernel == [1, 1]
                    && strides == [1, 1]
                    && pads.iter().all(|&p| p == 0)
                {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        xd,
                    );
                } else {
                    self.emit(
                        LayerOp::MaxPool { shape },
                        vec![node.inputs[0].clone()],
                        out0,
                        vec![1, xd[1], shape.out_h, shape.out_w],
                    );
                }
            }
            "Concat" => {
                let first_d = self.dims(&node.inputs[0])?;
                let axis_raw = node.attr_int("axis").unwrap_or(0) as i64;
                let axis = if axis_raw < 0 {
                    (first_d.len() as i64 + axis_raw) as usize
                } else {
                    axis_raw as usize
                };
                let mut dims: Option<Vec<usize>> = None;
                for inp in &node.inputs {
                    let d = self.dims(inp)?;
                    if axis >= d.len() {
                        return Err(err(format!("Concat {}: bad axis {axis}", node.name)));
                    }
                    if dims.is_none() {
                        dims = Some(d);
                    } else {
                        dims.as_mut().unwrap()[axis] += d[axis];
                    }
                }
                let dims = dims.ok_or_else(|| err("Concat without inputs"))?;
                self.emit(
                    LayerOp::Concat { axis },
                    node.inputs.clone(),
                    out0,
                    dims,
                );
            }
            "Transpose" => {
                let d = self.dims(&node.inputs[0])?;
                let perm: Vec<usize> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    self.const_val(&node.inputs[1])?.vals.iter().map(|&x| x as usize).collect()
                } else {
                    node.attr_ints("perm")
                        .map(|p| p.iter().map(|&x| x as usize).collect())
                        .unwrap_or_else(|| (0..d.len()).rev().collect())
                };
                let mut out_dims = Vec::with_capacity(d.len());
                for &p in &perm {
                    out_dims.push(d[p]);
                }
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    let rank = c.dims.len();
                    let mut src_st = vec![1usize; rank];
                    for i in (0..rank.saturating_sub(1)).rev() {
                        src_st[i] = src_st[i + 1] * c.dims[i + 1];
                    }
                    let total: usize = out_dims.iter().product();
                    let mut vals = Vec::with_capacity(total);
                    let mut cnt = vec![0usize; rank];
                    for _ in 0..total {
                        let mut si = 0usize;
                        for oi in 0..rank {
                            si += cnt[oi] * src_st[perm[oi]];
                        }
                        vals.push(c.vals[si]);
                        for oi in (0..rank).rev() {
                            cnt[oi] += 1;
                            if cnt[oi] < out_dims[oi] {
                                break;
                            }
                            cnt[oi] = 0;
                        }
                    }
                    let fdata = if let Some(ft) = self.fconsts.get(&node.inputs[0]) {
                        // permute exact f32 too
                        let mut res = Vec::with_capacity(total);
                        let mut cnt = vec![0usize; rank];
                        for _ in 0..total {
                            let mut si = 0usize;
                            for oi in 0..rank {
                                si += cnt[oi] * src_st[perm[oi]];
                            }
                            res.push(ft.data[si]);
                            for oi in (0..rank).rev() {
                                cnt[oi] += 1;
                                if cnt[oi] < out_dims[oi] {
                                    break;
                                }
                                cnt[oi] = 0;
                            }
                        }
                        res
                    } else {
                        vals.iter().map(|&v| v as f32).collect()
                    };
                    self.shapes.insert(out0.clone(), out_dims.clone());
                    self.consts.insert(out0.clone(), ConstVal { dims: out_dims.clone(), vals });
                    self.fconsts.insert(out0.clone(), Tensor { dims: out_dims.clone(), data: fdata });
                    self.shapes.insert(out0, out_dims);
                } else {
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::Transpose { perm },
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "ReduceMean" | "ReduceSum" | "ReduceMax" | "ReduceL2" => {
                let d = self.dims(&node.inputs[0])?;
                let raw_axes: Vec<i64> = match node.attr_ints("axes") {
                    Some(a) => a.to_vec(),
                    None if node.inputs.len() > 1 && !node.inputs[1].is_empty() => {
                        self.const_val(&node.inputs[1])?.vals
                    }
                    None => (0..d.len() as i64).collect(),
                };
                let mut axes: Vec<usize> = Vec::with_capacity(raw_axes.len());
                for x in raw_axes {
                    let a = if x < 0 { d.len() as i64 + x } else { x };
                    if a < 0 || a >= d.len() as i64 {
                        return Err(err(format!(
                            "{} {}: axis {x} out of range for {:?}",
                            node.op_type, node.name, d
                        )));
                    }
                    let a = a as usize;
                    if !axes.contains(&a) {
                        axes.push(a);
                    }
                }
                axes.sort_unstable();
                let keepdims = node.attr_int("keepdims").unwrap_or(1) != 0;
                let mut out_dims = d.clone();
                let mut reduced = Vec::new();
                for &a in &axes {
                    reduced.push(out_dims[a]);
                    if keepdims {
                        out_dims[a] = 1;
                    } else {
                        out_dims[a] = 0;
                    }
                }
                out_dims.retain(|&x| x != 0 || keepdims);
                if !keepdims {
                    out_dims.retain(|&x| x != 0);
                }
                let reduced: Vec<bool> =
                    (0..d.len()).map(|ax| axes.contains(&ax)).collect();
                let kind = match node.op_type.as_str() {
                    "ReduceMean" => CpuOp::ReduceMean { axes, keepdims },
                    "ReduceSum" => CpuOp::ReduceSum { axes, keepdims },
                    "ReduceL2" => CpuOp::ReduceL2 { axes, keepdims },
                    _ => CpuOp::ReduceMax { axes, keepdims },
                };
                if self.const_val(&node.inputs[0]).is_ok() {
                    let inv = self.const_f32(&node.inputs[0])?;
                    let in_total: usize = d.iter().product();
                    let out_total: usize = out_dims.iter().product();
                    let mut acc = vec![
                        if matches!(kind, CpuOp::ReduceMax { .. }) {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        };
                        out_total
                    ];
                    let mut cnt = vec![0usize; out_total];
                    for i in 0..in_total {
                        let mut rem = i;
                        let mut coords = vec![0usize; d.len()];
                        for ax in (0..d.len()).rev() {
                            let dim = d[ax].max(1);
                            coords[ax] = rem % dim;
                            rem /= dim;
                        }
                        let mut oi = 0usize;
                        if keepdims {
                            for ax in 0..d.len() {
                                let c = if reduced[ax] { 0 } else { coords[ax] };
                                oi = oi * out_dims[ax] + c;
                            }
                        } else {
                            let mut k = 0usize;
                            for ax in 0..d.len() {
                                if !reduced[ax] {
                                    oi = oi * out_dims[k] + coords[ax];
                                    k += 1;
                                }
                            }
                        }
                        let v = inv[i];
                        match kind {
                            CpuOp::ReduceMax { .. } => {
                                if v > acc[oi] {
                                    acc[oi] = v;
                                }
                            }
                            CpuOp::ReduceSum { .. } => acc[oi] += v,
                            CpuOp::ReduceMean { .. } => acc[oi] += v,
                            CpuOp::ReduceL2 { .. } => acc[oi] += v * v,
                            _ => unreachable!(),
                        }
                        cnt[oi] += 1;
                    }
                    let mut fvals = acc;
                    match kind {
                        CpuOp::ReduceMean { .. } => {
                            for (o, &n) in fvals.iter_mut().zip(cnt.iter()) {
                                *o /= n.max(1) as f32;
                            }
                        }
                        CpuOp::ReduceL2 { .. } => {
                            for o in fvals.iter_mut() {
                                *o = o.sqrt();
                            }
                        }
                        _ => {}
                    }
                    let c = ConstVal {
                        dims: out_dims.clone(),
                        vals: fvals.iter().map(|&v| v.round() as i64).collect(),
                    };
                    self.shapes.insert(out0.clone(), out_dims.clone());
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: out_dims,
                            data: fvals,
                        },
                    );
                    self.consts.insert(out0, c);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "MatMul" => {
                let ad = self.dims(&node.inputs[0])?;
                let bd = self.dims(&node.inputs[1])?;
                if ad.len() < 2 || bd.len() < 2 {
                    return Err(err(format!("MatMul {}: bad dims {:?} x {:?}", node.name, ad, bd)));
                }
                let ra = ad.len();
                let rb = bd.len();
                let k = ad[ra - 1];
                if bd[rb - 2] != k {
                    return Err(err(format!("MatMul {}: k mismatch {:?} x {:?}", node.name, ad, bd)));
                }
                let m = ad[ra - 2];
                let n = bd[rb - 1];
                let abatch = &ad[..ra - 2];
                let bbatch = &bd[..rb - 2];
                let brank = abatch.len().max(bbatch.len());
                let mut ab = vec![1usize; brank];
                let mut bb = vec![1usize; brank];
                ab[brank - abatch.len()..].copy_from_slice(abatch);
                bb[brank - bbatch.len()..].copy_from_slice(bbatch);
                let mut out_dims = Vec::with_capacity(brank + 2);
                for i in 0..brank {
                    if ab[i] != bb[i] && ab[i] != 1 && bb[i] != 1 {
                        return Err(err(format!("MatMul {}: batch broadcast mismatch", node.name)));
                    }
                    out_dims.push(ab[i].max(bb[i]));
                }
                out_dims.push(m);
                out_dims.push(n);
                let a_is_const = self.graph.initializers.contains_key(&node.inputs[0])
                    || self.fconsts.contains_key(&node.inputs[0]);
                let b_is_const = self.graph.initializers.contains_key(&node.inputs[1])
                    || self.fconsts.contains_key(&node.inputs[1]);
                if a_is_const && rb == 2 && ra >= 2 && !b_is_const {
                    let af = self.const_f32(&node.inputs[0])?;
                    let m_total: usize = ad[..ra - 1].iter().product();
                    if m_total > 0 && af.len() == m_total * k {
                        self.emit(
                            LayerOp::Cpu {
                                kind: CpuOp::MatMulConstLeft {
                                    a: Arc::new(af),
                                    m: m_total,
                                    k,
                                    n,
                                },
                            },
                            vec![node.inputs[1].clone()],
                            out0,
                            out_dims,
                        );
                        return Ok(());
                    }
                }
                if ra == 2 && rb == 2 && m == 1 {
                    let bf = self.const_f32(&node.inputs[1])?;
                    let mut wt = vec![0u16; k * n];
                    for i in 0..k {
                        for o in 0..n {
                            wt[i * n + o] = from_f32(bf[i * n + o]);
                        }
                    }
                    self.emit(
                        LayerOp::Gemm {
                            k,
                            n,
                            weight_t: wt,
                            bias: None,
                            alpha: 1.0,
                            beta: 1.0,
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        vec![1, n],
                    );
                } else if rb == 2
                    && (self.graph.initializers.contains_key(&node.inputs[1])
                        || self.fconsts.contains_key(&node.inputs[1]))
                {
                    let bf = self.const_f32(&node.inputs[1])?;
                    self.emit(
                        LayerOp::Cpu {
                            kind: make_matmul_weight_op(bf, k, n, None),
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::MatMul },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "Expand" => {
                let d = self.dims(&node.inputs[0])?;
                let target: Vec<usize> = self
                    .const_val(&node.inputs[1])?
                    .vals
                    .iter()
                    .map(|&x| x.max(0) as usize)
                    .collect();
                // ONNX Expand broadcasts the input against the shape vector
                // (result dims = max(input_dim, target_dim) right-aligned),
                // so target entries smaller than input dims do not shrink it.
                let (od, _, _) = broadcast_dims(&d, &target)?;
                if d == od {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        od,
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Expand { out_dims: od.clone() } },
                        vec![node.inputs[0].clone()],
                        out0,
                        od,
                    );
                }
            }
            "Equal" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let (od, _, _) = broadcast_dims(&da, &db)?;
                if let (Ok(a), Ok(b)) = (self.const_val(&node.inputs[0]), self.const_val(&node.inputs[1])) {
                    let (bo, ast, bst) = broadcast_dims(&a.dims, &b.dims)?;
                    let total: usize = bo.iter().product();
                    let mut vals = Vec::with_capacity(total);
                    for idx in 0..total {
                        let (mut ai, mut bi, mut rem) = (0usize, 0usize, idx);
                        for d in (0..bo.len()).rev() {
                            let c = rem % bo[d].max(1);
                            rem /= bo[d].max(1);
                            ai += c * ast[d];
                            bi += c * bst[d];
                        }
                        vals.push(if a.vals[ai] == b.vals[bi] { 1 } else { 0 });
                    }
                    self.shapes.insert(out0.clone(), od.clone());
                    self.fconsts.insert(out0.clone(), Tensor { dims: od.clone(), data: vals.iter().map(|&v| v as f32).collect() });
                    self.consts.insert(out0, ConstVal { dims: od, vals });
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Equal },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0,
                        od,
                    );
                }
            }
            "Not" => {
                let d = self.dims(&node.inputs[0])?;
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    let vals: Vec<i64> = c.vals.iter().map(|&v| if v == 0 { 1 } else { 0 }).collect();
                    self.shapes.insert(out0.clone(), d.clone());
                    self.fconsts.insert(out0.clone(), Tensor { dims: d.clone(), data: vals.iter().map(|&v| v as f32).collect() });
                    self.consts.insert(out0, ConstVal { dims: d, vals });
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Not },
                        vec![node.inputs[0].clone()],
                        out0,
                        d,
                    );
                }
            }
            "Where" => {
                let dc = self.dims(&node.inputs[0])?;
                let dx = self.dims(&node.inputs[1])?;
                let dy = self.dims(&node.inputs[2])?;
                let (od1, _, _) = broadcast_dims(&dc, &dx)?;
                let (od, _, _) = broadcast_dims(&od1, &dy)?;
                if let (Ok(c), Ok(x), Ok(y)) = (
                    self.const_val(&node.inputs[0]),
                    self.const_val(&node.inputs[1]),
                    self.const_val(&node.inputs[2]),
                ) {
                    let cst = broadcast_strides_of(&c.dims, &od);
                    let xst = broadcast_strides_of(&x.dims, &od);
                    let yst = broadcast_strides_of(&y.dims, &od);
                    let total: usize = od.iter().product();
                    let mut vals = Vec::with_capacity(total);
                    for idx in 0..total {
                        let cv = c.vals[broadcast_offset(idx, &od, &cst)];
                        let xv = x.vals[broadcast_offset(idx, &od, &xst)];
                        let yv = y.vals[broadcast_offset(idx, &od, &yst)];
                        vals.push(if cv != 0 { xv } else { yv });
                    }
                    self.shapes.insert(out0.clone(), od.clone());
                    self.fconsts.insert(out0.clone(), Tensor { dims: od.clone(), data: vals.iter().map(|&v| v as f32).collect() });
                    self.consts.insert(out0, ConstVal { dims: od, vals });
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Where },
                        vec![
                            node.inputs[0].clone(),
                            node.inputs[1].clone(),
                            node.inputs[2].clone(),
                        ],
                        out0,
                        od,
                    );
                }
            }
            "OneHot" => {
                let d = self.dims(&node.inputs[0])?;
                let depth = self
                    .const_f32_at(&node.inputs[1], 0)?
                    .round()
                    .max(1.0) as usize;
                let axis_raw = node.attr_int("axis").unwrap_or(-1);
                let out_rank = d.len() + 1;
                let axis_i = if axis_raw < 0 {
                    out_rank as i64 + axis_raw
                } else {
                    axis_raw
                };
                let axis = axis_i.clamp(0, d.len() as i64) as usize;
                let (off, on) = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    let v = self.const_f32(&node.inputs[2])?;
                    (v.get(0).copied().unwrap_or(0.0), v.get(1).copied().unwrap_or(1.0))
                } else {
                    (0.0, 1.0)
                };
                let mut od = d.clone();
                od.insert(axis, depth);
                if let Ok(x) = self.const_val(&node.inputs[0]) {
                    // Constant-fold OneHot when its indices are compile-time
                    // constants (e.g. Shape-derived repeat vectors consumed by
                    // Reshape/Tile in exported prompt encoders).
                    let total: usize = od.iter().product();
                    let mut vals = vec![off; total];
                    let inner_stride: usize = od[axis + 1..].iter().product();
                    let axis_stride = inner_stride * depth;
                    for i in 0..x.vals.len() {
                        let before = (i / inner_stride) * axis_stride;
                        let after = i % inner_stride;
                        let mut idx = x.vals[i];
                        if idx < 0 {
                            idx += depth as i64;
                        }
                        if idx >= 0 && (idx as usize) < depth {
                            vals[before + idx as usize * inner_stride + after] = on;
                        }
                    }
                    self.shapes.insert(out0.clone(), od.clone());
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: od.clone(),
                            data: vals.clone(),
                        },
                    );
                    self.consts.insert(
                        out0,
                        ConstVal {
                            dims: od,
                            vals: vals.iter().map(|&v| v.round() as i64).collect(),
                        },
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::OneHot {
                                depth,
                                axis,
                                off,
                                on,
                            },
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        od,
                    );
                }
            }
            "ConstantOfShape" => {
                let shape: Vec<usize> = self
                    .const_val(&node.inputs[0])?
                    .vals
                    .iter()
                    .map(|&x| x.max(0) as usize)
                    .collect();
                let value = if let Some(t) = node.attr_tensor("value") {
                    if let Ok(v) = t.as_f32() {
                        v.first().copied().unwrap_or(0.0)
                    } else if let Ok(v) = t.as_i64() {
                        v.first().copied().unwrap_or(0) as f32
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                self.shapes.insert(out0.clone(), shape.clone());
                self.consts.insert(
                    out0.clone(),
                    ConstVal {
                        dims: shape.clone(),
                        vals: vec![value.round() as i64; shape.iter().product()],
                    },
                );
                self.fconsts.insert(
                    out0.clone(),
                    Tensor {
                        dims: shape.clone(),
                        data: vec![value; shape.iter().product()],
                    },
                );
                self.shapes.insert(out0, shape);
            }
            "Tile" => {
                let d = self.dims(&node.inputs[0])?;
                let reps: Vec<usize> = self
                    .const_val(&node.inputs[1])?
                    .vals
                    .iter()
                    .map(|&x| x.max(0) as usize)
                    .collect();
                if reps.len() != d.len() {
                    return Err(err(format!("Tile {}: repeats len mismatch", node.name)));
                }
                let od: Vec<usize> = d.iter().zip(reps.iter()).map(|(&a, &b)| a * b).collect();
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Tile { repeats: reps } },
                    vec![node.inputs[0].clone()],
                    out0,
                    od,
                );
            }
            "Floor" => {
                let d = self.dims(&node.inputs[0])?;
                if self.const_val(&node.inputs[0]).is_ok() {
                    let fvals: Vec<f32> = self
                        .const_f32(&node.inputs[0])?
                        .iter()
                        .map(|&v| v.floor())
                        .collect();
                    let c = ConstVal {
                        dims: d.clone(),
                        vals: fvals.iter().map(|&v| v.round() as i64).collect(),
                    };
                    self.shapes.insert(out0.clone(), d.clone());
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: d,
                            data: fvals,
                        },
                    );
                    self.consts.insert(out0, c);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Floor },
                        vec![node.inputs[0].clone()],
                        out0,
                        d,
                    );
                }
            }
            "Reciprocal" => {
                let d = self.dims(&node.inputs[0])?;
                if self.const_val(&node.inputs[0]).is_ok() {
                    let fvals: Vec<f32> = self
                        .const_f32(&node.inputs[0])?
                        .iter()
                        .map(|&v| 1.0 / v)
                        .collect();
                    let c = ConstVal {
                        dims: d.clone(),
                        vals: fvals.iter().map(|&v| v.round() as i64).collect(),
                    };
                    self.shapes.insert(out0.clone(), d.clone());
                    self.fconsts.insert(
                        out0.clone(),
                        Tensor {
                            dims: d,
                            data: fvals,
                        },
                    );
                    self.consts.insert(out0, c);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Reciprocal },
                        vec![node.inputs[0].clone()],
                        out0,
                        d,
                    );
                }
            }
            "InstanceNormalization" => {
                let d = self.dims(&node.inputs[0])?;
                let eps = node.attr_float("epsilon").unwrap_or(1e-5);
                let scale = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    self.const_f32(&node.inputs[1])?
                } else {
                    vec![1.0]
                };
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    self.const_f32(&node.inputs[2])?
                } else {
                    vec![0.0]
                };
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::InstanceNorm { scale, bias, eps },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "ArgMax" => {
                let d = self.dims(&node.inputs[0])?;
                let axis_raw = node.attr_int("axis").unwrap_or(0) as i64;
                let axis_i = if axis_raw < 0 { d.len() as i64 + axis_raw } else { axis_raw };
                if axis_i < 0 || axis_i >= d.len() as i64 {
                    return Err(err(format!("ArgMax {}: bad axis {axis_raw}", node.name)));
                }
                let axis = axis_i as usize;
                let keepdims = node.attr_int("keepdims").unwrap_or(1) != 0;
                let mut od = d.clone();
                if keepdims {
                    od[axis] = 1;
                } else {
                    od.remove(axis);
                }
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::ArgMax { axis, keepdims } },
                    vec![node.inputs[0].clone()],
                    out0,
                    od,
                );
            }
            "Less" | "Greater" | "GreaterOrEqual" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let (od, _, _) = broadcast_dims(&da, &db)?;
                let kind = match node.op_type.as_str() {
                    "Less" => CpuOp::Less,
                    "Greater" => CpuOp::Greater,
                    _ => CpuOp::GreaterOrEqual,
                };
                if let (Ok(a), Ok(b)) = (self.const_val(&node.inputs[0]), self.const_val(&node.inputs[1])) {
                    let (bo, ast, bst) = broadcast_dims(&a.dims, &b.dims)?;
                    let total: usize = bo.iter().product();
                    let mut vals = Vec::with_capacity(total);
                    for idx in 0..total {
                        let (mut ai, mut bi, mut rem) = (0usize, 0usize, idx);
                        for d in (0..bo.len()).rev() {
                            let c = rem % bo[d].max(1);
                            rem /= bo[d].max(1);
                            ai += c * ast[d];
                            bi += c * bst[d];
                        }
                        let r = match kind {
                            CpuOp::Less => a.vals[ai] < b.vals[bi],
                            CpuOp::Greater => a.vals[ai] > b.vals[bi],
                            _ => a.vals[ai] >= b.vals[bi],
                        };
                        vals.push(if r { 1 } else { 0 });
                    }
                    self.shapes.insert(out0.clone(), od.clone());
                    self.fconsts.insert(out0.clone(), Tensor { dims: od.clone(), data: vals.iter().map(|&v| v as f32).collect() });
                    self.consts.insert(out0, ConstVal { dims: od, vals });
                } else {
                    self.emit(
                        LayerOp::Cpu { kind },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0,
                        od,
                    );
                }
            }
            "Softplus" => {
                let d = self.dims(&node.inputs[0])?;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Softplus },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "CumSum" => {
                let d = self.dims(&node.inputs[0])?;
                let axis_val = self.const_f32_at(&node.inputs[1], 0)?.round() as i64;
                let axis_i = if axis_val < 0 { d.len() as i64 + axis_val } else { axis_val };
                if axis_i < 0 || axis_i >= d.len() as i64 {
                    return Err(err(format!("CumSum {}: bad axis {axis_val}", node.name)));
                }
                let axis = axis_i as usize;
                let exclusive = node.attr_int("exclusive").unwrap_or(0) != 0;
                let reverse = node.attr_int("reverse").unwrap_or(0) != 0;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::CumSum { axis, exclusive, reverse } },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "RandomNormalLike" => {
                let d = self.dims(&node.inputs[0])?;
                let mean = node.attr_float("mean").unwrap_or(0.0);
                let scale = node.attr_float("scale").unwrap_or(1.0);
                let seed = node.attr_float("seed").unwrap_or(0.0).to_bits() as u64;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::RandomNormal { mean, scale, seed } },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "TopK" => {
                let d = self.dims(&node.inputs[0])?;
                let k = (self.const_f32_at(&node.inputs[1], 0)?.round().max(1.0) as usize).min(d.last().copied().unwrap_or(1));
                let axis_raw = node.attr_int("axis").unwrap_or(-1) as i64;
                let axis_i = if axis_raw < 0 { d.len() as i64 + axis_raw } else { axis_raw };
                if axis_i < 0 || axis_i >= d.len() as i64 {
                    return Err(err(format!("TopK {}: bad axis", node.name)));
                }
                let axis = axis_i as usize;
                let largest = node.attr_int("largest").unwrap_or(1) != 0;
                let mut od = d.clone();
                od[axis] = k;
                let out_values = node.outputs.first().cloned().unwrap_or(out0.clone());
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::TopK { axis, k, largest, indices: false } },
                    vec![node.inputs[0].clone()],
                    out_values.clone(),
                    od.clone(),
                );
                if node.outputs.len() > 1 {
                    self.int_tensors.insert(node.outputs[1].clone());
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::TopK { axis, k, largest, indices: true } },
                        vec![node.inputs[0].clone()],
                        node.outputs[1].clone(),
                        od.clone(),
                    );
                }
                self.shapes.insert(out0, od);
            }
            "Mod" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let (od, _, _) = broadcast_dims(&da, &db)?;
                let fmod = node.attr_int("fmod").unwrap_or(0) != 0;
                if self.is_int_tensor(&node.inputs[0]) || self.is_int_tensor(&node.inputs[1]) {
                    self.int_tensors.insert(out0.clone());
                }
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Mod { fmod } },
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    od,
                );
            }
            "Einsum" => {
                let eq = match node.attrs.get("equation") {
                    Some(Attr::Bytes(b)) => String::from_utf8_lossy(b).to_string(),
                    _ => return Err(err(format!("Einsum {}: missing equation", node.name))),
                };
                let (pats, rhs) = parse_einsum_eq(&eq)?;
                if pats.len() != node.inputs.len() {
                    return Err(err(format!("Einsum {}: input count mismatch", node.name)));
                }
                let mut sizes: std::collections::HashMap<char, usize> = std::collections::HashMap::new();
                for (p, inp) in pats.iter().zip(node.inputs.iter()) {
                    let d = self.dims(inp)?;
                    let chars: Vec<char> = p.chars().collect();
                    if chars.len() != d.len() {
                        return Err(err(format!("Einsum {}: pattern {} vs dims {:?}", node.name, p, d)));
                    }
                    for (c, &sz) in chars.iter().zip(d.iter()) {
                        if let Some(&old) = sizes.get(c) {
                            if old != sz && old != 1 && sz != 1 {
                                return Err(err(format!("Einsum {}: dimension mismatch on {c}", node.name)));
                            }
                            if sz > old {
                                sizes.insert(*c, sz);
                            }
                        } else {
                            sizes.insert(*c, sz);
                        }
                    }
                }
                let od: Vec<usize> = rhs
                    .chars()
                    .map(|c| sizes.get(&c).copied().unwrap_or(1))
                    .collect();
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Einsum { equation: eq } },
                    node.inputs.clone(),
                    out0,
                    od,
                );
            }
            "Range" => {
                let start = self.const_f32_at(&node.inputs[0], 0)?;
                let limit = self.const_f32_at(&node.inputs[1], 0)?;
                let delta = self.const_f32_at(&node.inputs[2], 0)?;
                if delta == 0.0 {
                    return Err(err("Range: zero delta"));
                }
                let n = (((limit - start) / delta).ceil()).max(0.0) as usize;
                let mut vals = Vec::with_capacity(n);
                let mut fdata = Vec::with_capacity(n);
                for i in 0..n {
                    let v = start + delta * i as f32;
                    fdata.push(v);
                    vals.push(v.round() as i64);
                }
                let od = vec![n];
                self.shapes.insert(out0.clone(), od.clone());
                self.consts.insert(out0.clone(), ConstVal { dims: od.clone(), vals });
                self.fconsts.insert(out0.clone(), Tensor { dims: od.clone(), data: fdata });
                self.shapes.insert(out0, od);
            }
            "ScatterND" => {
                let dd = self.dims(&node.inputs[0])?;
                let idx_d = self.dims(&node.inputs[1])?;
                if idx_d.is_empty() {
                    return Err(err(format!("ScatterND {}: bad indices dims", node.name)));
                }
                let k = idx_d[idx_d.len() - 1];
                if k > dd.len() {
                    return Err(err(format!("ScatterND {}: index depth {k} > rank {}", node.name, dd.len())));
                }
                let mut upd = idx_d[..idx_d.len() - 1].to_vec();
                upd.extend_from_slice(&dd[k..]);
                let ud = self.dims(&node.inputs[2])?;
                if ud != upd {
                    return Err(err(format!(
                        "ScatterND {}: updates dims {:?} != expected {:?}",
                        node.name, ud, upd
                    )));
                }
                let red = match node.attrs.get("reduction") {
                    Some(Attr::Bytes(b)) => String::from_utf8_lossy(b).to_string(),
                    _ => "none".to_string(),
                };
                let reduction_add = match red.as_str() {
                    "add" => true,
                    "none" | "" => false,
                    _ => return Err(err(format!("ScatterND {}: reduction {red} unsupported", node.name))),
                };
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::ScatterND { reduction_add } },
                    vec![
                        node.inputs[0].clone(),
                        node.inputs[1].clone(),
                        node.inputs[2].clone(),
                    ],
                    out0,
                    dd,
                );
            }
            "LayerNormalization" => {
                let d = self.dims(&node.inputs[0])?;
                let axis_raw = node.attr_int("axis").unwrap_or(-1) as i64;
                let axis_i = if axis_raw < 0 {
                    d.len() as i64 + axis_raw
                } else {
                    axis_raw
                };
                if axis_i < 0 || axis_i >= d.len() as i64 {
                    return Err(err(format!("LayerNormalization {}: bad axis {axis_raw}", node.name)));
                }
                let axis = axis_i as usize;
                let eps = node.attr_float("epsilon").unwrap_or(1e-5);
                let scale = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    Some(self.const_f32(&node.inputs[1])?)
                } else {
                    None
                };
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(self.const_f32(&node.inputs[2])?)
                } else {
                    None
                };
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::LayerNorm {
                            axis,
                            eps,
                            scale,
                            bias,
                        },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "BatchNormalization" => {
                // Fold constant BatchNorm into the producing Conv.
                let x = &node.inputs[0];
                let eps = node.attr_float("epsilon").unwrap_or(1e-5);
                let get = |idx: usize| -> Option<Vec<f32>> {
                    if idx < node.inputs.len() && !node.inputs[idx].is_empty() {
                        self.const_f32(&node.inputs[idx]).ok()
                    } else {
                        None
                    }
                };
                let gamma = get(1);
                let beta = get(2);
                let mean = get(3);
                let var = get(4);
                let beta_v = get(2);
                if let (Some(gamma), Some(mean), Some(var)) = (gamma, mean, var) {
                    if let Some(pos) = self
                        .layers
                        .iter()
                        .rposition(|l| &l.output == x && matches!(l.op, LayerOp::Conv { .. }))
                    {
                        let (w, b) = match &self.layers[pos].op {
                            LayerOp::Conv {
                                weight,
                                bias,
                                shape,
                                ..
                            } => {
                                let out_c = shape.out_c;
                                let atoms = shape.out_h() * shape.out_w();
                                let wf32: Vec<f32> = weight.iter().map(|&x| to_f32(x)).collect();
                                let mut folded_w = weight.clone();
                                for oc in 0..out_c {
                                    let f = gamma[oc] / (var[oc] + eps).sqrt();
                                    for k in 0..(weight.len() / out_c) {
                                        let idx = oc * (weight.len() / out_c) + k;
                                        folded_w[idx] = from_f32(wf32[idx] * f);
                                    }
                                    let _ = atoms;
                                }
                                let mut folded_b = match bias {
                                    Some(b) => b.clone(),
                                    None => vec![0.0; out_c],
                                };
                                for oc in 0..out_c {
                                    let f = gamma[oc] / (var[oc] + eps).sqrt();
                                    let m = mean.get(oc).copied().unwrap_or(0.0);
                                    let be = beta.as_ref().and_then(|v| v.get(oc)).copied().unwrap_or(0.0);
                                    folded_b[oc] = (folded_b[oc] - m) * f + be;
                                }
                                (folded_w, folded_b)
                            }
                            _ => unreachable!(),
                        };
                        if let LayerOp::Conv {
                            weight, bias, ..
                        } = &mut self.layers[pos].op
                        {
                            *weight = w;
                            *bias = Some(b);
                        }
                        // BN output dims = input dims
                        let d = self.dims(x)?;
                        self.shapes.insert(out0.clone(), d);
                        // mark as identity by recording shape; layer list unchanged
                        self.shapes.insert(out0.clone(), self.dims(x)?);
                        // produce an explicit pass-through layer so the graph stays linear
                        self.layers.push(Layer {
                            op: LayerOp::Cpu { kind: CpuOp::Identity },
                            inputs: vec![x.clone()],
                            output: out0.clone(),
                        });
                    } else {
                        let d = self.dims(x)?;
                        let b = beta_v.unwrap_or_else(|| vec![0.0; gamma.len()]);
                        self.emit(
                            LayerOp::Cpu {
                                kind: CpuOp::BatchNorm {
                                    g: gamma,
                                    b,
                                    m: mean,
                                    v: var,
                                    eps,
                                },
                            },
                            vec![x.clone()],
                            out0,
                            d,
                        );
                    }
                } else {
                    let d = self.dims(x)?;
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![x.clone()],
                        out0,
                        d,
                    );
                }
            }
            "Slice" => {
                let d = self.dims(&node.inputs[0])?;
                let get_ints = |cmp: &Self, idx: usize, attr: &str| -> io::Result<Vec<i64>> {
                    if node.inputs.len() > idx && !node.inputs[idx].is_empty() {
                        Ok(cmp.const_val(&node.inputs[idx])?.vals)
                    } else if let Some(a) = node.attr_ints(attr) {
                        Ok(a.to_vec())
                    } else {
                        Ok(Vec::new())
                    }
                };
                let starts_i = get_ints(&self, 1, "starts")?;
                let ends_i = get_ints(&self, 2, "ends")?;
                let mut axes_i = get_ints(&self, 3, "axes")?;
                if axes_i.is_empty() {
                    axes_i = (0..starts_i.len() as i64).collect();
                }
                let steps_i = get_ints(&self, 4, "steps")?;
                let (starts, steps, rev, out_dims) =
                    normalize_slice_params(&d, &starts_i, &ends_i, &axes_i, &steps_i)?;
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    if c.dims == d {
                        let vals = slice_const(&c, &starts, &steps, &rev, &out_dims);
                        self.consts.insert(
                            out0.clone(),
                            ConstVal {
                                dims: out_dims.clone(),
                                vals,
                            },
                        );
                        self.shapes.insert(out0, out_dims);
                        return Ok(());
                    }
                }
                if out_dims == d
                    && starts.iter().all(|&v| v == 0)
                    && steps.iter().all(|&v| v == 1)
                    && rev.iter().all(|&v| !v)
                {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::Slice { starts, steps, rev },
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "Split" => {
                let d = self.dims(&node.inputs[0])?;
                let axis_raw = node.attr_int("axis").unwrap_or(0);
                let axis = if axis_raw < 0 {
                    (d.len() as i64 + axis_raw) as usize
                } else {
                    axis_raw as usize
                };
                let split_sizes: Vec<usize> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    self.const_val(&node.inputs[1])?.vals.iter().map(|&x| x as usize).collect()
                } else if let Some(a) = node.attr_ints("split") {
                    a.iter().map(|&x| x as usize).collect()
                } else {
                    let n = node.outputs.len();
                    vec![d[axis] / n; n]
                };
                if split_sizes.iter().sum::<usize>() != d[axis] {
                    return Err(err(format!("Split {}: split sizes mismatch", node.name)));
                }
                let mut off = 0usize;
                for (oi, &sz) in split_sizes.iter().enumerate() {
                    let out_name = node
                        .outputs
                        .get(oi)
                        .ok_or_else(|| err(format!("Split {}: missing output {oi}", node.name)))?
                        .clone();
                    let mut starts = vec![0usize; d.len()];
                    let mut steps = vec![1usize; d.len()];
                    let mut out_dims = d.clone();
                    starts[axis] = off;
                    out_dims[axis] = sz;
                    steps[axis] = 1;
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::Slice { starts, steps, rev: vec![false; d.len()] },
                        },
                        vec![node.inputs[0].clone()],
                        out_name,
                        out_dims,
                    );
                    off += sz;
                }
            }
            "Pad" => {
                let d = self.dims(&node.inputs[0])?;
                let pads_i: Vec<i64> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    self.const_val(&node.inputs[1])?.vals
                } else {
                    node.attr_ints("pads").map(|p| p.to_vec()).unwrap_or_default()
                };
                if let Some(crate::onnx::Attr::Bytes(mode)) = node.attrs.get("mode") {
                    if mode != b"constant" {
                        return Err(err(format!("Pad {}: mode != constant unsupported", node.name)));
                    }
                }
                let rank = d.len();
                if pads_i.len() != 2 * rank {
                    return Err(err(format!(
                        "Pad {}: pads len {} != 2*rank {}",
                        node.name, pads_i.len(), rank
                    )));
                }
                let mut pads = Vec::with_capacity(2 * rank);
                for &p in &pads_i {
                    if p < 0 {
                        return Err(err(format!("Pad {}: negative pad unsupported", node.name)));
                    }
                    pads.push(p as usize);
                }
                let mut out_dims = d.clone();
                for i in 0..rank {
                    out_dims[i] = d[i] + pads[i] + pads[rank + i];
                }
                if pads.iter().all(|&p| p == 0) {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Pad { pads } },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "Upsample" => {
                let d = self.dims(&node.inputs[0])?;
                let mut fy = 1usize;
                let mut fx = 1usize;
                if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    let sc = self.const_val(&node.inputs[1])?.vals;
                    if sc.len() == 4 {
                        fy = sc[2].max(1) as usize;
                        fx = sc[3].max(1) as usize;
                    }
                } else if let Some(a) = node.attr_ints("scales") {
                    if a.len() == 4 {
                        fy = a[2].max(1) as usize;
                        fx = a[3].max(1) as usize;
                    }
                }
                let out_dims = vec![d[0], d[1], d[2] * fy, d[3] * fx];
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::ResizeNearest { fy, fx },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    out_dims,
                );
            }
            "Resize" => {
                let d = self.dims(&node.inputs[0])?;
                if d.len() != 4 {
                    return Err(err(format!("Resize {}: bad dims {:?}", node.name, d)));
                }
                let mut out_h = d[2];
                let mut out_w = d[3];
                let mut have_sizes = false;
                if node.inputs.len() > 3 && !node.inputs[3].is_empty() {
                    if let Ok(v) = self.const_val(&node.inputs[3]) {
                        if v.vals.len() == 4 {
                            out_h = v.vals[2].max(1) as usize;
                            out_w = v.vals[3].max(1) as usize;
                            have_sizes = true;
                        }
                    }
                }
                if !have_sizes {
                    let mut fy = 1usize;
                    let mut fx = 1usize;
                    if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                        if let Ok(v) = self.const_val(&node.inputs[2]) {
                            if v.vals.len() == 4 {
                                fy = v.vals[2].max(1) as usize;
                                fx = v.vals[3].max(1) as usize;
                            }
                        }
                    } else if let Some(a) = node.attr_ints("scales") {
                        if a.len() == 4 {
                            fy = a[2].max(1) as usize;
                            fx = a[3].max(1) as usize;
                        }
                    }
                    out_h = d[2].saturating_mul(fy);
                    out_w = d[3].saturating_mul(fx);
                }
                let mode = match node.attrs.get("mode") {
                    Some(crate::onnx::Attr::Bytes(b)) => String::from_utf8_lossy(b).to_string(),
                    _ => "nearest".to_string(),
                };
                let coord = match node.attrs.get("coordinate_transformation_mode") {
                    Some(crate::onnx::Attr::Bytes(b)) => String::from_utf8_lossy(b).to_string(),
                    _ => "half_pixel".to_string(),
                };
                let half_pixel = coord != "asymmetric" && coord != "align_corners";
                let out_dims = vec![d[0], d[1], out_h, out_w];
                let kind = if mode == "linear" || mode == "bilinear" {
                    CpuOp::ResizeBilinear { out_h, out_w, half_pixel }
                } else if out_h % d[2] == 0 && out_w % d[3] == 0 {
                    let fy = out_h / d[2];
                    let fx = out_w / d[3];
                    if fy >= 1 && fx >= 1 && (fy == fx || !half_pixel) {
                        CpuOp::ResizeNearest { fy, fx }
                    } else {
                        CpuOp::ResizeNearestTo { out_h, out_w, half_pixel }
                    }
                } else {
                    CpuOp::ResizeNearestTo { out_h, out_w, half_pixel }
                };
                self.emit(
                    LayerOp::Cpu { kind },
                    vec![node.inputs[0].clone()],
                    out0,
                    out_dims,
                );
            }
            "Flatten" => {
                let d = self.dims(&node.inputs[0])?;
                let axis = node.attr_int("axis").unwrap_or(1).clamp(0, d.len() as i64) as usize;
                let outer: usize = d[..axis].iter().product();
                let inner: usize = d[axis..].iter().product();
                let out_dims = vec![outer, inner];
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    self.shapes.insert(out0.clone(), out_dims.clone());
                    self.consts.insert(out0.clone(), ConstVal { dims: out_dims.clone(), vals: c.vals });
                    if let Some(ft) = self.fconsts.get(&node.inputs[0]).cloned() {
                        self.fconsts.insert(out0.clone(), Tensor { dims: out_dims.clone(), data: ft.data });
                    }
                    self.shapes.insert(out0, out_dims);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "Identity" | "Dropout" => {
                let d = self.dims(&node.inputs[0])?;
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    self.shapes.insert(out0.clone(), c.dims.clone());
                    self.consts.insert(out0.clone(), c);
                    if let Some(ft) = self.fconsts.get(&node.inputs[0]).cloned() {
                        self.fconsts.insert(out0.clone(), Tensor { dims: d.clone(), data: ft.data });
                    } else if let Some(t) = self.graph.initializers.get(&node.inputs[0]) {
                        if let Ok(v) = t.as_f32() {
                            self.fconsts.insert(out0.clone(), Tensor { dims: d.clone(), data: v });
                        }
                    }
                    self.shapes.insert(out0, d);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        d,
                    );
                }
            }
            "Squeeze" => {
                let d = self.dims(&node.inputs[0])?;
                let mut axes: Vec<usize> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    self.const_val(&node.inputs[1])?.vals.iter().map(|&x| {
                        if x < 0 { (d.len() as i64 + x) as usize } else { x as usize }
                    }).collect()
                } else {
                    node.attr_ints("axes").map(|a| a.iter().map(|&x| {
                        if x < 0 { (d.len() as i64 + x) as usize } else { x as usize }
                    }).collect()).unwrap_or_default()
                };
                let mut out_dims = d.clone();
                if axes.is_empty() {
                    out_dims.retain(|&x| x != 1);
                } else {
                    axes.sort_unstable();
                    axes.dedup();
                    for &a in axes.iter().rev() {
                        if a < out_dims.len() && out_dims[a] == 1 {
                            out_dims.remove(a);
                        }
                    }
                }
                if let Ok(c) = self.const_val(&node.inputs[0]) {
                    self.shapes.insert(out0.clone(), out_dims.clone());
                    self.consts.insert(out0.clone(), ConstVal { dims: out_dims.clone(), vals: c.vals });
                    if let Some(ft) = self.fconsts.get(&node.inputs[0]).cloned() {
                        self.fconsts.insert(out0.clone(), Tensor { dims: out_dims.clone(), data: ft.data });
                    }
                    self.shapes.insert(out0, out_dims);
                } else {
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::Identity },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "GlobalAveragePool" => {
                let d = self.dims(&node.inputs[0])?;
                if d.len() != 4 {
                    return Err(err(format!("GAP {}: bad dims {:?}", node.name, d)));
                }
                self.emit(
                    LayerOp::GlobalAveragePool,
                    vec![node.inputs[0].clone()],
                    out0,
                    vec![d[0], d[1], 1, 1],
                );
            }
            "AveragePool" => {
                let d = self.dims(&node.inputs[0])?;
                if d.len() != 4 {
                    return Err(err(format!("AveragePool {}: bad dims {:?}", node.name, d)));
                }
                let ks = node
                    .attr_ints("kernel_shape")
                    .ok_or_else(|| err(format!("AveragePool {}: missing kernel_shape", node.name)))?;
                if ks.len() != 2 {
                    return Err(err(format!("AveragePool {}: bad kernel_shape {:?}", node.name, ks)));
                }
                let strides = node
                    .attr_ints("strides")
                    .map(|v| v.to_vec())
                    .unwrap_or_else(|| vec![1, 1]);
                let pads = node
                    .attr_ints("pads")
                    .map(|v| v.to_vec())
                    .unwrap_or_else(|| vec![0, 0, 0, 0]);
                let (kh, kw) = (ks[0] as usize, ks[1] as usize);
                let (sh, sw) = (strides[0] as usize, strides[1] as usize);
                let p = |i: usize| if i < pads.len() { pads[i] as usize } else { 0 };
                let (pt, pl, pb, pr) = (p(0), p(1), p(2), p(3));
                let out_h = (d[2] + pt + pb - kh) / sh + 1;
                let out_w = (d[3] + pl + pr - kw) / sw + 1;
                if kh == d[2] && kw == d[3] && pt == 0 && pl == 0 && pb == 0 && pr == 0 && out_h == 1 && out_w == 1 {
                    self.emit(
                        LayerOp::GlobalAveragePool,
                        vec![node.inputs[0].clone()],
                        out0,
                        vec![d[0], d[1], 1, 1],
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::AvgPool {
                                kh,
                                kw,
                                sh,
                                sw,
                                pads: [pt, pl, pb, pr],
                            },
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        vec![d[0], d[1], out_h, out_w],
                    );
                }
            }
            "Gemm" => {
                let ad = self.dims(&node.inputs[0])?;
                let b_dims = self.dims(&node.inputs[1])?;
                let bf = self.const_f32(&node.inputs[1])?;
                let alpha = node.attr_float("alpha").unwrap_or(1.0);
                let beta = node.attr_float("beta").unwrap_or(1.0);
                let trans_a = node.attr_int("transA").unwrap_or(0);
                let trans_b = node.attr_int("transB").unwrap_or(0);
                if trans_a != 0 {
                    return Err(err(format!("Gemm {}: transA unsupported", node.name)));
                }
                if ad.len() != 2 || ad[0] == 0 {
                    return Err(err(format!("Gemm {}: bad A dims {:?}", node.name, ad)));
                }
                let m = ad[0];
                let k = ad[1];
                let (n, b_kn) = if trans_b == 1 {
                    let n = b_dims[0];
                    if b_dims[1] != k {
                        return Err(err(format!("Gemm {}: B {:?} vs k={}", node.name, b_dims, k)));
                    }
                    let mut bk = vec![0f32; k * n];
                    for o in 0..n {
                        for i in 0..k {
                            bk[i * n + o] = bf[o * k + i];
                        }
                    }
                    (n, bk)
                } else {
                    let n = b_dims[1];
                    if b_dims[0] != k {
                        return Err(err(format!("Gemm {}: B {:?} vs k={}", node.name, b_dims, k)));
                    }
                    (n, bf)
                };
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(self.const_f32(&node.inputs[2])?)
                } else {
                    None
                };
                if m == 1 {
                    let mut weight_t = vec![0u16; k * n];
                    for i in 0..k {
                        for o in 0..n {
                            weight_t[i * n + o] = from_f32(b_kn[i * n + o]);
                        }
                    }
                    self.emit(
                        LayerOp::Gemm {
                            k,
                            n,
                            weight_t,
                            bias,
                            alpha,
                            beta,
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        vec![1, n],
                    );
                } else {
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::MatMulBiasW {
                                b: b_kn,
                                k,
                                n,
                                bias,
                                alpha,
                                beta,
                            },
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        vec![m, n],
                    );
                }
            }
            other => {
                return Err(err(format!(
                    "unsupported ONNX op {other} ({})",
                    node.name
                )));
            }
        }
        Ok(())
    }
}

fn scalar_f32_vec(graph: &crate::onnx::Graph, name: &str) -> io::Result<Vec<f32>> {
    let t = graph
        .initializers
        .get(name)
        .ok_or_else(|| err(format!("missing initializer {name}")))?;
    t.as_f32().map_err(err)
}

/// Eliminate adjacent inverse Transpose pairs (`P` followed by `P^-1`) when
/// the intermediate tensor has no other consumers and is not a graph output.
/// Both layers become same-shape Identity layers and are removed by the
/// following identity-fold pass (e.g. LPRNet's two consecutive [0,3,2,1]
/// transposes around a MaxPool are exact inverse layout round-trips only when
/// directly adjacent; here we only fold direct producer/consumer pairs).
fn fold_inverse_transposes(
    layers: &mut Vec<Layer>,
    shapes: &mut HashMap<String, Vec<usize>>,
    graph_outputs: &[ValueInfo],
) {
    let outs: HashSet<&str> = graph_outputs.iter().map(|o| o.name.as_str()).collect();
    let mut uses: HashMap<String, usize> = HashMap::new();
    for l in layers.iter() {
        for inp in &l.inputs {
            *uses.entry(inp.clone()).or_insert(0) += 1;
        }
    }
    let mut producer: HashMap<String, usize> = HashMap::new();
    for (i, l) in layers.iter().enumerate() {
        producer.insert(l.output.clone(), i);
    }
    let mut dead = vec![false; layers.len()];
    for i in 0..layers.len() {
        let (p, out_i) = match &layers[i].op {
            LayerOp::Cpu {
                kind: CpuOp::Transpose { perm },
            } => (perm.clone(), layers[i].output.clone()),
            _ => continue,
        };
        if layers[i].inputs.len() != 1 {
            continue;
        }
        // Walk back through same-shape Identity layers that the later
        // compile pass would otherwise remove, so `Transpose -> Identity ->
        // Transpose` pairs are found as well as directly adjacent ones.
        let mut cur_inp = layers[i].inputs[0].clone();
        let mut chain: Vec<usize> = Vec::new();
        let mut transp: Option<(usize, Vec<usize>)> = None;
        loop {
            let Some(&j) = producer.get(&cur_inp) else {
                break;
            };
            if j >= i || dead[j] || outs.contains(cur_inp.as_str()) {
                break;
            }
            if uses.get(&cur_inp).copied().unwrap_or(0) != 1 {
                break;
            }
            match &layers[j].op {
                LayerOp::Cpu {
                    kind: CpuOp::Identity,
                } if layers[j].inputs.len() == 1 => {
                    let same_shape = shapes.get(&layers[j].inputs[0])
                        == shapes.get(&layers[j].output);
                    if !same_shape {
                        break;
                    }
                    chain.push(j);
                    cur_inp = layers[j].inputs[0].clone();
                }
                LayerOp::Cpu {
                    kind: CpuOp::Transpose { perm },
                } => {
                    transp = Some((j, perm.clone()));
                    break;
                }
                _ => break,
            }
        }
        let Some((j, q)) = transp else {
            continue;
        };
        if layers[j].inputs.len() != 1 || p.is_empty() || p.len() != q.len() {
            continue;
        }
        if !(0..p.len()).all(|k| p[k] < q.len() && q[p[k]] == k) {
            continue;
        }
        let src = layers[j].inputs[0].clone();
        let Some(src_dims) = shapes.get(&src).cloned() else {
            continue;
        };
        if src_dims.len() != p.len() {
            continue;
        }
        let Some(j_out_dims) = shapes.get(&layers[j].output).cloned() else {
            continue;
        };
        let Some(i_out_dims) = shapes.get(&out_i).cloned() else {
            continue;
        };
        let after_q: Vec<usize> = (0..q.len()).map(|k| src_dims[q[k]]).collect();
        let after_p: Vec<usize> = (0..p.len()).map(|k| after_q[p[k]]).collect();
        if after_q != j_out_dims || after_p != src_dims || i_out_dims != src_dims {
            continue;
        }
        layers[i].inputs = vec![src.clone()];
        layers[i].op = LayerOp::Cpu {
            kind: CpuOp::Identity,
        };
        shapes.insert(out_i, src_dims);
        dead[j] = true;
        for &d in &chain {
            dead[d] = true;
        }
    }
    if dead.iter().any(|&d| d) {
        let mut kept = Vec::with_capacity(layers.len());
        for (i, layer) in layers.drain(..).enumerate() {
            if !dead[i] {
                kept.push(layer);
            }
        }
        *layers = kept;
    }
}

/// Fold `Transpose[0,3,2,1] -> MaxPool(1x1 stride (1,s)) -> Transpose[0,3,2,1]`
/// into a channel slice `x[:, ::s, :, :]` (`CpuOp::Slice` step s on axis 1).
/// The transpose pair puts the channel axis last, the 1x1 strided MaxPool
/// subsamples it, and the inverse transpose restores NCHW.
fn fuse_transpose_stride_pool(
    layers: &mut Vec<Layer>,
    shapes: &HashMap<String, Vec<usize>>,
    graph_outputs: &[ValueInfo],
) {
    let outs: HashSet<&str> = graph_outputs.iter().map(|o| o.name.as_str()).collect();
    let mut uses: HashMap<String, usize> = HashMap::new();
    for l in layers.iter() {
        for inp in &l.inputs {
            *uses.entry(inp.clone()).or_insert(0) += 1;
        }
    }
    let is_t321 = |l: &Layer| -> bool {
        l.inputs.len() == 1
            && matches!(
                &l.op,
                LayerOp::Cpu {
                    kind: CpuOp::Transpose { perm },
                } if perm == &[0, 3, 2, 1]
            )
    };
    let mut i = 0usize;
    while i + 2 < layers.len() {
        if !is_t321(&layers[i]) || !is_t321(&layers[i + 2]) {
            i += 1;
            continue;
        }
        let (m_shape, sw) = match &layers[i + 1].op {
            LayerOp::MaxPool { shape }
                if layers[i + 1].inputs.len() == 1
                    && shape.kernel_h == 1
                    && shape.kernel_w == 1
                    && shape.stride_h == 1
                    && shape.stride_w > 0
                    && shape.padding == (0, 0, 0, 0) =>
            {
                (shape.clone(), shape.stride_w)
            }
            _ => {
                i += 1;
                continue;
            }
        };
        let a = layers[i].output.clone();
        let b = layers[i + 1].output.clone();
        if layers[i + 1].inputs[0] != a
            || layers[i + 2].inputs[0] != b
            || outs.contains(a.as_str())
            || outs.contains(b.as_str())
            || uses.get(&a).copied().unwrap_or(0) != 1
            || uses.get(&b).copied().unwrap_or(0) != 1
        {
            i += 1;
            continue;
        }
        let src = layers[i].inputs[0].clone();
        let Some(dims) = shapes.get(&src) else {
            i += 1;
            continue;
        };
        if dims.len() != 4 || dims[1] == 0 {
            i += 1;
            continue;
        }
        let c_out = (dims[1] - 1) / sw + 1;
        let expect_l0 = vec![dims[0], dims[3], dims[2], dims[1]];
        let expect_l1 = vec![dims[0], dims[3], dims[2], c_out];
        let expect_l2 = vec![dims[0], c_out, dims[2], dims[3]];
        if shapes.get(&a) != Some(&expect_l0)
            || shapes.get(&b) != Some(&expect_l1)
            || shapes.get(&layers[i + 2].output) != Some(&expect_l2)
            || m_shape.out_h != dims[2]
            || m_shape.out_w != c_out
        {
            i += 1;
            continue;
        }
        layers[i + 2].op = LayerOp::Cpu {
            kind: CpuOp::Slice {
                starts: vec![0, 0, 0, 0],
                steps: vec![1, sw, 1, 1],
                rev: vec![false; 4],
            },
        };
        layers[i + 2].inputs = vec![src];
        layers.remove(i + 1);
        layers.remove(i);
    }
}


fn fuse_conv_clip(
    layers: &mut Vec<Layer>,
    graph_outs: &HashSet<String>,
) -> HashMap<String, f32> {
    let mut relux = HashMap::new();
    let mut uses: HashMap<String, usize> = HashMap::new();
    for l in layers.iter() {
        for inp in &l.inputs {
            *uses.entry(inp.clone()).or_insert(0) += 1;
        }
    }
    let mut i = 0usize;
    while i + 1 < layers.len() {
        let (conv_out, max) = match (&layers[i].op, &layers[i + 1].op) {
            (
                LayerOp::Conv { .. },
                LayerOp::Clip { min, max },
            ) if *min == 0.0 && *max > 0.0 => (layers[i].output.clone(), *max),
            _ => {
                i += 1;
                continue;
            }
        };
        let clip_ok = layers[i + 1].inputs.len() == 1
            && layers[i + 1].inputs[0] == conv_out
            && uses.get(&conv_out).copied().unwrap_or(0) == 1
            && !graph_outs.contains(&conv_out);
        if !clip_ok {
            i += 1;
            continue;
        }
        let clip_out = layers[i + 1].output.clone();
        let max = if max.is_finite() { max } else { 65504.0 };
        relux.insert(clip_out.clone(), max);
        layers[i].output = clip_out;
        layers.remove(i + 1);
        uses.remove(&conv_out);
        // Keep i to allow another Clip(0, ...) to fuse into the same Conv.
    }
    relux
}

fn fuse_matmul_bias(
    layers: &mut Vec<Layer>,
    consts: &HashMap<String, Tensor>,
    inits: &HashMap<String, OnnxTensor>,
    graph_outputs: &HashSet<String>,
) {
    let get_const = |name: &str| -> Option<Vec<f32>> {
        if let Some(t) = consts.get(name) {
            return Some(t.data.clone());
        }
        if let Some(t) = inits.get(name) {
            return t.as_f32().ok();
        }
        None
    };
    let mut uses: HashMap<String, usize> = HashMap::new();
    for l in layers.iter() {
        for inp in &l.inputs {
            *uses.entry(inp.clone()).or_insert(0) += 1;
        }
    }
    let mut out: Vec<Layer> = Vec::with_capacity(layers.len());
    let mut i = 0usize;
    while i < layers.len() {
        if i + 1 < layers.len() {
            let n_dim = match &layers[i].op {
                LayerOp::Cpu { kind: CpuOp::MatMulQ8 { n, .. } } => Some(*n),
                LayerOp::Cpu { kind: CpuOp::MatMulW { n, .. } } => Some(*n),
                _ => None,
            };
            if let Some(n) = n_dim {
                let y = layers[i].output.clone();
                let add = &layers[i + 1];
                if matches!(&add.op, LayerOp::Eltwise { op: EltwiseOp::Add })
                    && add.inputs.len() == 2
                    && !graph_outputs.contains(&y)
                    && uses.get(&y).copied().unwrap_or(0) == 1
                {
                    let bias_name = if add.inputs[0] == y {
                        Some(add.inputs[1].clone())
                    } else if add.inputs[1] == y {
                        Some(add.inputs[0].clone())
                    } else {
                        None
                    };
                    if let Some(bn) = bias_name {
                        if let Some(bv) = get_const(&bn) {
                            if bv.len() == n {
                                let mut layer = layers[i].clone();
                                match &mut layer.op {
                                    LayerOp::Cpu { kind: CpuOp::MatMulQ8 { bias, .. } } => {
                                        *bias = Some(bv);
                                    }
                                    LayerOp::Cpu { kind: CpuOp::MatMulW { bias, .. } } => {
                                        *bias = Some(bv);
                                    }
                                    _ => {}
                                }
                                layer.output = add.output.clone();
                                out.push(layer);
                                i += 2;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out.push(layers[i].clone());
        i += 1;
    }
    *layers = out;
}

/// Fuse the 8-layer Paddle HardSwish block emitted by PP-OCR (`Mul(c0,x)`,
/// `Add(.,c1)`, `Add(.,shift)`, `Clip`, `Mul(.,clip)`, `Div(.,div)`,
/// `Mul(c4,.)`, `Add(.,c5)`) into one `HardSwishAffine` CPU kernel.
fn fuse_hardswish_blocks(
    layers: &mut Vec<Layer>,
    shapes: &HashMap<String, Vec<usize>>,
    consts: &HashMap<String, Tensor>,
    inits: &HashMap<String, OnnxTensor>,
    graph_outputs: &HashSet<String>,
) {
    let scalar_of = |name: &str| -> Option<f32> {
        if let Some(t) = consts.get(name) {
            if t.data.len() == 1 {
                return Some(t.data[0]);
            }
        }
        if let Some(t) = inits.get(name) {
            if let Ok(v) = t.as_f32() {
                if v.len() == 1 {
                    return Some(v[0]);
                }
            }
        }
        None
    };
    let elt = |l: &Layer, want: EltwiseOp| -> Option<(String, String)> {
        match &l.op {
            LayerOp::Eltwise { op }
                if matches!(
                    (op, &want),
                    (EltwiseOp::Mul, EltwiseOp::Mul)
                        | (EltwiseOp::Add, EltwiseOp::Add)
                        | (EltwiseOp::Sub, EltwiseOp::Sub)
                        | (EltwiseOp::Max, EltwiseOp::Max)
                ) && l.inputs.len() == 2 =>
            {
                Some((l.inputs[0].clone(), l.inputs[1].clone()))
            }
            _ => None,
        }
    };
    // extract (runtime_input, scalar_const) from either operand order
    let split_scalar = |a: &str, b: &str| -> Option<(String, f32)> {
        if let Some(s) = scalar_of(a) {
            if scalar_of(b).is_none() {
                return Some((b.to_string(), s));
            }
        }
        if let Some(s) = scalar_of(b) {
            if scalar_of(a).is_none() {
                return Some((a.to_string(), s));
            }
        }
        None
    };
    loop {
        let mut uses: HashMap<&str, usize> = HashMap::new();
        for l in layers.iter() {
            for inp in &l.inputs {
                *uses.entry(inp.as_str()).or_insert(0) += 1;
            }
        }
        let mut found = None;
        let n = layers.len();
        let mut i = 0usize;
        while i + 7 < n {
            let l0 = &layers[i];
            let l1 = &layers[i + 1];
            let l2 = &layers[i + 2];
            let l3 = &layers[i + 3];
            let l4 = &layers[i + 4];
            let l5 = &layers[i + 5];
            let l6 = &layers[i + 6];
            let l7 = &layers[i + 7];
            let ok = (|| -> Option<(String, f32, f32, f32, f32, f32, f32, f32, f32, String)> {
                let (a0, b0) = elt(l0, EltwiseOp::Mul)?;
                let (x_name, mul_in) = split_scalar(&a0, &b0)?;
                let (a1, b1) = elt(l1, EltwiseOp::Add)?;
                let (t1, add_in) = split_scalar(&a1, &b1)?;
                if t1 != l0.output {
                    return None;
                }
                let (a2, b2) = elt(l2, EltwiseOp::Add)?;
                let (t2, shift) = split_scalar(&a2, &b2)?;
                if t2 != l1.output {
                    return None;
                }
                let LayerOp::Clip { min, max } = l3.op else {
                    return None;
                };
                if l3.inputs.len() != 1 || l3.inputs[0] != l2.output {
                    return None;
                }
                let (a4, b4) = elt(l4, EltwiseOp::Mul)?;
                if !((a4 == l1.output && b4 == l3.output)
                    || (a4 == l3.output && b4 == l1.output))
                {
                    return None;
                }
                let LayerOp::Cpu {
                    kind: CpuOp::Div,
                } = l5.op
                else {
                    return None;
                };
                if l5.inputs.len() != 2 || l5.inputs[0] != l4.output {
                    return None;
                }
                let div = scalar_of(&l5.inputs[1])?;
                let (a6, b6) = elt(l6, EltwiseOp::Mul)?;
                let (t6, mul_out) = split_scalar(&a6, &b6)?;
                if t6 != l5.output {
                    return None;
                }
                let (a7, b7) = elt(l7, EltwiseOp::Add)?;
                let (t7, add_out) = split_scalar(&a7, &b7)?;
                if t7 != l6.output {
                    return None;
                }
                let outs = [
                    &l0.output, &l1.output, &l2.output, &l3.output, &l4.output, &l5.output,
                    &l6.output,
                ];
                let exp_uses = [1usize, 2, 1, 1, 1, 1, 1];
                for (o, eu) in outs.iter().zip(exp_uses.iter()) {
                    if uses.get(o.as_str()).copied().unwrap_or(0) != *eu {
                        return None;
                    }
                    if graph_outputs.contains(o.as_str()) {
                        return None;
                    }
                }
                let xs = shapes.get(&x_name)?;
                for k in 0..8 {
                    if shapes.get(&layers[i + k].output) != Some(xs) {
                        return None;
                    }
                }
                Some((
                    x_name,
                    mul_in,
                    add_in,
                    shift,
                    min,
                    max,
                    div,
                    mul_out,
                    add_out,
                    l7.output.clone(),
                ))
            })();
            if let Some((x_name, mul_in, add_in, shift, lo, hi, div, mul_out, add_out, out_name)) =
                ok
            {
                found = Some((i, x_name, mul_in, add_in, shift, lo, hi, div, mul_out, add_out, out_name));
                break;
            }
            i += 1;
        }
        let Some((i, x_name, mul_in, add_in, shift, lo, hi, div, mul_out, add_out, out_name)) =
            found
        else {
            break;
        };
        layers[i] = Layer {
            op: LayerOp::Cpu {
                kind: CpuOp::HardSwishAffine {
                    mul_in,
                    add_in,
                    shift,
                    lo,
                    hi,
                    div,
                    mul_out,
                    add_out,
                },
            },
            inputs: vec![x_name],
            output: out_name,
        };
        layers.drain(i + 1..i + 8);
    }
}

fn fuse_layernorm_patterns(
    layers: &mut Vec<Layer>,
    shapes: &HashMap<String, Vec<usize>>,
    consts: &HashMap<String, Tensor>,
    inits: &HashMap<String, OnnxTensor>,
    graph_outputs: &HashSet<String>,
) {
    let get_const = |name: &str| -> Option<Vec<f32>> {
        if let Some(t) = consts.get(name) {
            return Some(t.data.clone());
        }
        if let Some(t) = inits.get(name) {
            return t.as_f32().ok();
        }
        None
    };
    let mut uses: HashMap<String, usize> = HashMap::new();
    for l in layers.iter() {
        for inp in &l.inputs {
            *uses.entry(inp.clone()).or_insert(0) += 1;
        }
    }
    let mut out_layers: Vec<Layer> = Vec::with_capacity(layers.len());
    let mut i = 0usize;
    while i < layers.len() {
        let can = i + 9 <= layers.len();
        if can {
            let l0 = &layers[i];
            let l1 = &layers[i + 1];
            let l2 = &layers[i + 2];
            let l3 = &layers[i + 3];
            let l4 = &layers[i + 4];
            let l5 = &layers[i + 5];
            let l6 = &layers[i + 6];
            let l7 = &layers[i + 7];
            let l8 = &layers[i + 8];
            let x = &l0.inputs[0];
            let ok0 = matches!(
                &l0.op,
                LayerOp::Cpu { kind: CpuOp::ReduceMean { axes, keepdims: true } }
                    if axes.len() == 1
            );
            let (axis, _) = if ok0 {
                match &l0.op {
                    LayerOp::Cpu { kind: CpuOp::ReduceMean { axes, .. } } => {
                        (axes[0], ())
                    }
                    _ => (0, ()),
                }
            } else {
                (0, ())
            };
            let rank = shapes.get(&l0.output).map(|d| d.len()).unwrap_or(0);
            let ok = ok0
                && axis + 1 == rank
                && matches!(&l1.op, LayerOp::Eltwise { op: EltwiseOp::Sub }
                    if l1.inputs.len() == 2 && &l1.inputs[0] == x && &l1.inputs[1] == &l0.output)
                && matches!(&l2.op, LayerOp::Cpu { kind: CpuOp::Square })
                    && l2.inputs.len() == 1 && l2.inputs[0] == l1.output
                && matches!(&l3.op, LayerOp::Cpu { kind: CpuOp::ReduceMean { axes, keepdims: true } }
                    if axes.len() == 1 && axes[0] == axis)
                    && l3.inputs.len() == 1 && l3.inputs[0] == l2.output
                && matches!(&l4.op, LayerOp::Eltwise { op: EltwiseOp::Add })
                    && l4.inputs.len() == 2 && l4.inputs[0] == l3.output
                && get_const(&l4.inputs[1]).map(|v| v.len() == 1).unwrap_or(false)
                && matches!(&l5.op, LayerOp::Cpu { kind: CpuOp::Sqrt })
                    && l5.inputs.len() == 1 && l5.inputs[0] == l4.output
                && matches!(&l6.op, LayerOp::Cpu { kind: CpuOp::Div })
                    && l6.inputs.len() == 2 && l6.inputs[0] == l1.output && l6.inputs[1] == l5.output
                && matches!(&l7.op, LayerOp::Eltwise { op: EltwiseOp::Mul })
                    && l7.inputs.len() == 2 && l7.inputs[0] == l6.output
                    && get_const(&l7.inputs[1]).is_some()
                && matches!(&l8.op, LayerOp::Eltwise { op: EltwiseOp::Add })
                    && l8.inputs.len() == 2 && l8.inputs[0] == l7.output
                    && get_const(&l8.inputs[1]).is_some();
            let inter = [
                &l0.output, &l1.output, &l2.output, &l3.output, &l4.output, &l5.output,
                &l6.output, &l7.output,
            ];
            let single_use = inter.iter().all(|name| {
                if graph_outputs.contains(*name) {
                    return false;
                }
                let inside: usize = layers[i..i + 9]
                    .iter()
                    .map(|l| l.inputs.iter().filter(|x| *x == *name).count())
                    .sum();
                uses.get(*name).copied().unwrap_or(0) == inside
            });
            if ok && single_use {
                let eps = get_const(&l4.inputs[1]).unwrap()[0];
                let scale = get_const(&l7.inputs[1]).unwrap();
                let bias = get_const(&l8.inputs[1]).unwrap();
                out_layers.push(Layer {
                    op: LayerOp::Cpu {
                        kind: CpuOp::LayerNorm {
                            axis,
                            eps,
                            scale: Some(scale),
                            bias: Some(bias),
                        },
                    },
                    inputs: vec![x.clone()],
                    output: l8.output.clone(),
                });
                i += 9;
                continue;
            }
        }
        out_layers.push(layers[i].clone());
        i += 1;
    }
    *layers = out_layers;
}

fn fuse_attention_patterns(
    layers: &mut Vec<Layer>,
    shapes: &HashMap<String, Vec<usize>>,
    consts: &HashMap<String, Tensor>,
    inits: &HashMap<String, OnnxTensor>,
    graph_outputs: &HashSet<String>,
) {
    if std::env::var("RSRCNN_NO_ATTN_FUSE").as_deref() == Ok("1") {
        return;
    }
    let get_scalar = |name: &str| -> Option<f32> {
        if let Some(t) = consts.get(name) {
            return if t.data.len() == 1 {
                Some(t.data[0])
            } else {
                None
            };
        }
        if let Some(t) = inits.get(name) {
            if let Ok(v) = t.as_f32() {
                return if v.len() == 1 { Some(v[0]) } else { None };
            }
        }
        None
    };
    let mut uses: HashMap<&str, usize> = HashMap::new();
    for l in layers.iter() {
        for inp in &l.inputs {
            *uses.entry(inp.as_str()).or_insert(0) += 1;
        }
    }
    let mut out_layers: Vec<Layer> = Vec::with_capacity(layers.len());
    let mut head_annot: Vec<(String, usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < layers.len() {
        if i + 13 <= layers.len() {
            let w = &layers[i..i + 13];
            let mut fused: Option<Layer> = None;
            'attn: {
                let q_shape = match &w[0].op {
                    LayerOp::Reshape { .. } if w[0].inputs.len() == 1 => {
                        match shapes.get(&w[0].output) {
                            Some(d) if d.len() == 4 => d,
                            _ => break 'attn,
                        }
                    }
                    _ => break 'attn,
                };
                let (b, sq, h, d) =
                    (q_shape[0], q_shape[1], q_shape[2], q_shape[3]);
                if h == 0 || d == 0 || sq == 0 {
                    break 'attn;
                }
                let hidden = h * d;
                let q_name = w[0].inputs[0].clone();
                if shapes.get(&q_name).map(|x| x.as_slice())
                    != Some([b, sq, hidden].as_slice())
                {
                    break 'attn;
                }
                // q transpose + scalar Mul
                let ok_q_t = matches!(&w[1].op, LayerOp::Cpu { kind: CpuOp::Transpose { perm } }
                    if perm.as_slice() == [0, 2, 1, 3])
                    && w[1].inputs.len() == 1
                    && w[1].inputs[0] == w[0].output;
                if !ok_q_t {
                    break 'attn;
                }
                let q_scale = match &w[2].op {
                    LayerOp::Eltwise { op: EltwiseOp::Mul } if w[2].inputs.len() == 2 => {
                        if w[2].inputs[0] == w[1].output {
                            match get_scalar(&w[2].inputs[1]) {
                                Some(s) => s,
                                None => break 'attn,
                            }
                        } else if w[2].inputs[1] == w[1].output {
                            match get_scalar(&w[2].inputs[0]) {
                                Some(s) => s,
                                None => break 'attn,
                            }
                        } else {
                            break 'attn;
                        }
                    }
                    _ => break 'attn,
                };
                // k reshape + transpose [0,2,3,1] + scalar Mul
                let k_shape = match &w[3].op {
                    LayerOp::Reshape { .. } if w[3].inputs.len() == 1 => {
                        match shapes.get(&w[4].output) {
                            Some(x) if x.len() == 4 => x,
                            _ => break 'attn,
                        }
                    }
                    _ => break 'attn,
                };
                if k_shape[0] != b || k_shape[1] != h || k_shape[2] != d {
                    break 'attn;
                }
                let sk = k_shape[3];
                if sk == 0 {
                    break 'attn;
                }
                let k_name = w[3].inputs[0].clone();
                if shapes.get(&k_name).map(|x| x.as_slice())
                    != Some([b, sk, hidden].as_slice())
                {
                    break 'attn;
                }
                if shapes.get(&w[3].output).map(|x| x.as_slice())
                    != Some([b, sk, h, d].as_slice())
                {
                    break 'attn;
                }
                let ok_k_t = matches!(&w[4].op, LayerOp::Cpu { kind: CpuOp::Transpose { perm } }
                    if perm.as_slice() == [0, 2, 3, 1])
                    && w[4].inputs.len() == 1
                    && w[4].inputs[0] == w[3].output;
                if !ok_k_t {
                    break 'attn;
                }
                let k_scale = match &w[5].op {
                    LayerOp::Eltwise { op: EltwiseOp::Mul } if w[5].inputs.len() == 2 => {
                        if w[5].inputs[0] == w[4].output {
                            match get_scalar(&w[5].inputs[1]) {
                                Some(s) => s,
                                None => break 'attn,
                            }
                        } else if w[5].inputs[1] == w[4].output {
                            match get_scalar(&w[5].inputs[0]) {
                                Some(s) => s,
                                None => break 'attn,
                            }
                        } else {
                            break 'attn;
                        }
                    }
                    _ => break 'attn,
                };
                // v reshape + transpose [0,2,1,3]
                let v_shape = match &w[6].op {
                    LayerOp::Reshape { .. } if w[6].inputs.len() == 1 => {
                        match shapes.get(&w[6].output) {
                            Some(x) if x.len() == 4 => x,
                            _ => break 'attn,
                        }
                    }
                    _ => break 'attn,
                };
                if v_shape.as_slice() != [b, sk, h, d] {
                    break 'attn;
                }
                let v_name = w[6].inputs[0].clone();
                if shapes.get(&v_name).map(|x| x.as_slice())
                    != Some([b, sk, hidden].as_slice())
                {
                    break 'attn;
                }
                let ok_v_t = matches!(&w[7].op, LayerOp::Cpu { kind: CpuOp::Transpose { perm } }
                    if perm.as_slice() == [0, 2, 1, 3])
                    && w[7].inputs.len() == 1
                    && w[7].inputs[0] == w[6].output;
                if !ok_v_t {
                    break 'attn;
                }
                // qk matmul -> softmax -> pv matmul
                let ok_qk = matches!(&w[8].op, LayerOp::Cpu { kind: CpuOp::MatMul })
                    && w[8].inputs.len() == 2
                    && w[8].inputs[0] == w[2].output
                    && w[8].inputs[1] == w[5].output
                    && shapes.get(&w[8].output).map(|x| x.as_slice())
                        == Some([b, h, sq, sk].as_slice());
                if !ok_qk {
                    break 'attn;
                }
                let ok_sm = matches!(
                    &w[9].op,
                    LayerOp::Cpu { kind: CpuOp::Softmax { axis: 3 } }
                ) && w[9].inputs.len() == 1
                    && w[9].inputs[0] == w[8].output;
                if !ok_sm {
                    break 'attn;
                }
                let ok_pv = matches!(&w[10].op, LayerOp::Cpu { kind: CpuOp::MatMul })
                    && w[10].inputs.len() == 2
                    && w[10].inputs[0] == w[9].output
                    && w[10].inputs[1] == w[7].output
                    && shapes.get(&w[10].output).map(|x| x.as_slice())
                        == Some([b, h, sq, d].as_slice());
                if !ok_pv {
                    break 'attn;
                }
                let ok_ot = matches!(&w[11].op, LayerOp::Cpu { kind: CpuOp::Transpose { perm } }
                    if perm.as_slice() == [0, 2, 1, 3])
                    && w[11].inputs.len() == 1
                    && w[11].inputs[0] == w[10].output
                    && shapes.get(&w[11].output).map(|x| x.as_slice())
                        == Some([b, sq, h, d].as_slice());
                if !ok_ot {
                    break 'attn;
                }
                let ok_or = matches!(&w[12].op, LayerOp::Reshape { .. })
                    && w[12].inputs.len() == 1
                    && w[12].inputs[0] == w[11].output
                    && shapes.get(&w[12].output).map(|x| x.as_slice())
                        == Some([b, sq, hidden].as_slice());
                if !ok_or {
                    break 'attn;
                }
                // Intermediates must be consumed only by this chain.
                let mut single = true;
                for l in w.iter().take(12) {
                    if graph_outputs.contains(&l.output)
                        || uses.get(l.output.as_str()).copied().unwrap_or(0) != 1
                    {
                        single = false;
                        break;
                    }
                }
                if !single {
                    break 'attn;
                }
                for name in [&q_name, &k_name, &v_name] {
                    if w.iter().take(12).any(|l| &l.output == name) {
                        break 'attn;
                    }
                }
                let mut can_head_major = b == 1
                    && d % 8 == 0
                    && hidden <= 4096
                    && !graph_outputs.contains(&k_name)
                    && !graph_outputs.contains(&v_name)
                    && uses.get(k_name.as_str()).copied().unwrap_or(0) == 1
                    && uses.get(v_name.as_str()).copied().unwrap_or(0) == 1;
                if can_head_major {
                    let producer_ok = |name: &str| -> bool {
                        layers
                            .iter()
                            .find(|l| l.output == name)
                            .map(|l| {
                                matches!(
                                    &l.op,
                                    LayerOp::Cpu { kind: CpuOp::MatMulQ8 { n, .. } }
                                        if *n == hidden
                                )
                            })
                            .unwrap_or(false)
                    };
                    can_head_major = producer_ok(&k_name) && producer_ok(&v_name);
                }
                if can_head_major {
                    head_annot.push((k_name.clone(), h, d));
                    head_annot.push((v_name.clone(), h, d));
                }
                fused = Some(Layer {
                    op: LayerOp::Cpu {
                        kind: CpuOp::Attention {
                            heads: h,
                            head_dim: d,
                            scale: q_scale * k_scale,
                            head_major: can_head_major,
                        },
                    },
                    inputs: vec![q_name, k_name, v_name],
                    output: w[12].output.clone(),
                });
            }
            if let Some(layer) = fused {
                out_layers.push(layer);
                i += 13;
                continue;
            }
        }
        out_layers.push(layers[i].clone());
        i += 1;
    }
    if !head_annot.is_empty() {
        for (name, hh, dd) in head_annot {
            if let Some(layer) = out_layers.iter_mut().find(|l| l.output == name) {
                if let LayerOp::Cpu {
                    kind: CpuOp::MatMulQ8 { head_layout, .. },
                } = &mut layer.op
                {
                    *head_layout = Some((hh, dd));
                }
            }
        }
    }
    *layers = out_layers;
}

/// Compile an ONNX model into an executable program.
pub fn compile(model: &Model) -> io::Result<Program> {
    compile_with_input_dims(model, &HashMap::new())
}

/// Compile an ONNX model, supplying concrete shapes for dynamic graph inputs.
pub fn compile_with_input_dims(
    model: &Model,
    input_overrides: &HashMap<String, Vec<usize>>,
) -> io::Result<Program> {
    compile_with_input_values(model, input_overrides, &HashMap::new())
}

/// Compile an ONNX model with concrete shapes for dynamic graph inputs and
/// optional compile-time constant values for runtime inputs.
///
/// Inputs listed in `const_input_values` are folded into constants (e.g. shape
/// values such as `orig_im_size` that control Resize/Slice output shapes);
/// they are not required at run time and are excluded from `Program::inputs`.
pub fn compile_with_input_values(
    model: &Model,
    input_overrides: &HashMap<String, Vec<usize>>,
    const_input_values: &HashMap<String, Vec<f32>>,
) -> io::Result<Program> {
    let g = &model.graph;
    let input: &ValueInfo = g
        .inputs
        .iter()
        .find(|i| {
            !g.initializers.contains_key(&i.name)
                && !const_input_values.contains_key(&i.name)
        })
        .ok_or_else(|| err("graph has no runtime input"))?;
    // Allow a dynamic batch dimension (treated as batch 1) unless overridden;
    // other dynamic dims require an explicit override (e.g. CLIP 224x224).
    if !input_overrides.contains_key(&input.name)
        && input.dims.iter().enumerate().any(|(i, d)| d.is_none() && i != 0)
    {
        return Err(err(format!("input {} has dynamic dims {:?}", input.name, input.dims)));
    }
    let resolve_dims = |vi: &ValueInfo| -> io::Result<Vec<usize>> {
        if let Some(ov) = input_overrides.get(&vi.name) {
            if vi.dims.len() != ov.len() {
                return Err(err(format!(
                    "input {} override rank {} != graph rank {}",
                    vi.name,
                    ov.len(),
                    vi.dims.len()
                )));
            }
            return Ok(ov.clone());
        }
        Ok(vi
            .dims
            .iter()
            .enumerate()
            .map(|(i, d)| d.unwrap_or(if i == 0 { 1 } else { 1 }) as usize)
            .collect())
    };
    let input_dims: Vec<usize> = resolve_dims(input)?;
    let mut int_tensors: HashSet<String> = HashSet::new();
    for (name, t) in &g.initializers {
        if dtype_is_int(t.dtype) {
            int_tensors.insert(name.clone());
        }
    }
    for vi in g.inputs.iter().chain(g.outputs.iter()).chain(g.value_info.iter()) {
        if dtype_is_int(vi.elem_type) {
            int_tensors.insert(vi.name.clone());
        }
    }
    let mut c = Compiler {
        graph: g,
        shapes: HashMap::new(),
        consts: HashMap::new(),
        fconsts: HashMap::new(),
        layers: Vec::new(),
        int_tensors,
    };
    let mut inputs: Vec<(String, Vec<usize>)> = Vec::new();
    for vi in &g.inputs {
        let dims = resolve_dims(vi)?;
        c.shapes.insert(vi.name.clone(), dims.clone());
        // Some ONNX exports also list initializers in graph.input; only
        // genuine runtime inputs belong to Program.inputs.
        if !g.initializers.contains_key(&vi.name) {
            if let Some(vals) = const_input_values.get(&vi.name) {
                let n: usize = dims.iter().product();
                if vals.len() != n {
                    return Err(err(format!(
                        "const input {} has {} values, expected {} for dims {:?}",
                        vi.name,
                        vals.len(),
                        n,
                        dims
                    )));
                }
                c.consts.insert(
                    vi.name.clone(),
                    ConstVal {
                        dims: dims.clone(),
                        vals: vals.iter().map(|&v| v.round() as i64).collect(),
                    },
                );
                c.fconsts.insert(
                    vi.name.clone(),
                    Tensor {
                        dims,
                        data: vals.clone(),
                    },
                );
            } else {
                inputs.push((vi.name.clone(), dims));
            }
        }
    }
    for node in &g.nodes {
        c.compile_node(node)?;
    }
    // Fold a BatchNorm into a directly following Conv when the BN output has
    // no other consumer and no activation sits in between (e.g. ResNet-v2
    // stem BN -> Conv7x7). Conv(BN(x)) stays affine, so scaling the input
    // channels and adjusting the bias is exact. BNs followed by ReLU stay as
    // explicit CPU/int8 BatchNorm layers.
    let n_layers = c.layers.len();
    for i in 0..n_layers {
        let (gamma, beta, mean, var, eps) = match &c.layers[i].op {
            LayerOp::Cpu {
                kind: CpuOp::BatchNorm { g, b, m, v, eps },
            } => (g.clone(), b.clone(), m.clone(), v.clone(), *eps),
            _ => continue,
        };
        let out_name = c.layers[i].output.clone();
        let mut consumer: Option<usize> = None;
        let mut ncons = 0usize;
        for j in 0..n_layers {
            if j != i && c.layers[j].inputs.iter().any(|x| x == &out_name) {
                ncons += 1;
                consumer = Some(j);
                if ncons > 1 {
                    break;
                }
            }
        }
        if ncons != 1 {
            continue;
        }
        let j = consumer.unwrap();
        let direct_conv = matches!(c.layers[j].op, LayerOp::Conv { .. })
            && c.layers[j].inputs.len() == 1
            && c.layers[j].inputs[0] == out_name;
        if !direct_conv {
            continue;
        }
        let (shape, weight) = match &c.layers[j].op {
            LayerOp::Conv {
                shape,
                weight,
                bias,
            } => (*shape, (weight.clone(), bias.clone())),
            _ => continue,
        };
        let (weight, bias) = weight;
        let groups = shape.groups.max(1);
        let in_per = shape.in_c / groups;
        let out_per = shape.out_c / groups;
        let kk = shape.kh * shape.kw;
        let mut sc = vec![0f32; shape.in_c];
        let mut off = vec![0f32; shape.in_c];
        for ch in 0..shape.in_c {
            let gv = gamma.get(ch).copied().unwrap_or(1.0);
            let vv = var.get(ch).copied().unwrap_or(1.0);
            let f = gv / (vv + eps).sqrt();
            sc[ch] = f;
            off[ch] = beta.get(ch).copied().unwrap_or(0.0)
                - mean.get(ch).copied().unwrap_or(0.0) * f;
        }
        let mut new_w = weight.clone();
        let mut new_b = bias.unwrap_or_else(|| vec![0f32; shape.out_c]);
        for oc in 0..shape.out_c {
            let grp = oc / out_per;
            let mut add = 0f32;
            for local in 0..in_per {
                let ic = grp * in_per + local;
                let base = oc * in_per * kk + local * kk;
                for k in 0..kk {
                    let idx = base + k;
                    let w0 = to_f32(weight[idx]);
                    add += w0 * off[ic];
                    new_w[idx] = from_f32(w0 * sc[ic]);
                }
            }
            new_b[oc] += add;
        }
        if let LayerOp::Conv { weight, bias, .. } = &mut c.layers[j].op {
            *weight = new_w;
            *bias = Some(new_b);
        }
        c.layers[i].op = LayerOp::Cpu {
            kind: CpuOp::Identity,
        };
    }
    if std::env::var("RSRCNN_INT8").as_deref() != Ok("1")
        && std::env::var("RSRCNN_NO_TRANSPOSE_FOLD").as_deref() != Ok("1")
    {
        fold_inverse_transposes(&mut c.layers, &mut c.shapes, &g.outputs);
    }
    // Drop same-shape Identity layers (folded BatchNorm, Dropout, ...) and
    // rewrite consumers to the original tensor name.
    let mut rename: HashMap<String, String> = HashMap::new();
    let mut kept_layers = Vec::with_capacity(c.layers.len());
    for mut layer in c.layers {
        for inp in layer.inputs.iter_mut() {
            let mut cur = inp.clone();
            while let Some(next) = rename.get(&cur) {
                cur = next.clone();
            }
            *inp = cur;
        }
        if matches!(
            layer.op,
            LayerOp::Cpu {
                kind: CpuOp::Identity
            }
        ) && layer.inputs.len() == 1
        {
            let same_shape = c.shapes.get(&layer.inputs[0]) == c.shapes.get(&layer.output);
            if same_shape {
                if let Some(sh) = c.shapes.get(&layer.inputs[0]).cloned() {
                    c.shapes.insert(layer.output.clone(), sh);
                }
                rename.insert(layer.output.clone(), layer.inputs[0].clone());
                continue;
            }
        }
        kept_layers.push(layer);
    }
    c.layers = kept_layers;
    if std::env::var("RSRCNN_INT8").as_deref() != Ok("1")
        && std::env::var("RSRCNN_NO_TRANSPOSE_FOLD").as_deref() != Ok("1")
    {
        fuse_transpose_stride_pool(&mut c.layers, &c.shapes, &g.outputs);
    }
    if g.outputs.is_empty() {
        return Err(err("graph has no output"));
    }
    let mut outputs: Vec<(String, Vec<usize>)> = Vec::with_capacity(g.outputs.len());
    for output in &g.outputs {
        let dims = c.dims(&output.name)?;
        let mut output_name = output.name.clone();
        while let Some(next) = rename.get(&output_name) {
            output_name = next.clone();
        }
        outputs.push((output_name, dims));
    }
    let (output_name, output_dims) = outputs[0].clone();
    let graph_out_names: HashSet<String> = outputs.iter().map(|(n, _)| n.clone()).collect();
    fuse_layernorm_patterns(
        &mut c.layers,
        &c.shapes,
        &c.fconsts,
        &g.initializers,
        &graph_out_names,
    );
    fuse_matmul_bias(
        &mut c.layers,
        &c.fconsts,
        &g.initializers,
        &graph_out_names,
    );
    if std::env::var("RSRCNN_NO_HSWISH_FUSE").as_deref() != Ok("1")
        && std::env::var("RSRCNN_INT8").as_deref() != Ok("1")
    {
        fuse_hardswish_blocks(
            &mut c.layers,
            &c.shapes,
            &c.fconsts,
            &g.initializers,
            &graph_out_names,
        );
    }
    if std::env::var("RSRCNN_INT8").as_deref() != Ok("1") {
        fuse_attention_patterns(
            &mut c.layers,
            &c.shapes,
            &c.fconsts,
            &g.initializers,
            &graph_out_names,
        );
    }
    let conv_relux = if std::env::var("RSRCNN_INT8").as_deref() == Ok("1") {
        HashMap::new()
    } else {
        fuse_conv_clip(&mut c.layers, &graph_out_names)
    };
    let layout = ValueLayout::build(&c.layers, &inputs, &outputs);
    Ok(Program {
        layers: c.layers,
        input_name: input.name.clone(),
        input_dims,
        output_name,
        output_dims,
        outputs,
        shapes: c.shapes,
        initializers: g.initializers.clone(),
        constants: c.fconsts,
        inputs,
        fast: std::sync::Mutex::new(crate::fast::FastCache::Unbuilt),
        generic: std::sync::Mutex::new(None),
        layout,
        conv_relux,
    })
}

fn to_u16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| from_f32(x)).collect()
}

impl Program {
    /// Run the program on `input` (must match the graph input dims).
    pub fn run(&self, dev: &Device, input: &Tensor) -> io::Result<Tensor> {
        if input.dims != self.input_dims {
            return Err(err(format!(
                "input dims {:?} != expected {:?}",
                input.dims, self.input_dims
            )));
        }
        if self.inputs.len() == 1 {
            self.ensure_plans(dev, &input.data);
            let mut cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *cache {
                crate::fast::FastCache::Ready(plan) => {
                    return plan.run(dev, &input.data);
                }
                crate::fast::FastCache::ReadyI8(plan) => {
                    return plan.run(dev, &input.data);
                }
                _ => {}
            }
        }
        // Fast plan unavailable: run generically. Note: go straight to
        // run_map_fast (run_map would call back into run for single-input
        // graphs and recurse).
        let mut map = HashMap::new();
        map.insert(self.input_name.clone(), input.clone());
        Ok(self.run_map_fast(dev, &map)?.remove(0))
    }

    fn ensure_plans(&self, dev: &Device, input: &[f32]) {
        // Fast/int8 plans are RK3588-only register programs.  On RK356x the
        // generic runner dispatches conv/gemm/eltwise to the RK356x backends.
        if dev.is_rk356x() {
            return;
        }
        let mut cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*cache, crate::fast::FastCache::Unbuilt) {
            let mut built_i8 = false;
            if std::env::var("RSRCNN_INT8").as_deref() == Ok("1") {
                if let Some(p) = crate::int8_plan::Int8Plan::build(self, dev, input) {
                    *cache = crate::fast::FastCache::ReadyI8(Box::new(p));
                    built_i8 = true;
                }
            }
            if !built_i8 {
                if self.outputs.len() == 1 {
                    match crate::fast::FastPlan::build(self, dev) {
                        Some(p) => *cache = crate::fast::FastCache::Ready(p),
                        None => *cache = crate::fast::FastCache::Unavailable,
                    }
                } else {
                    *cache = crate::fast::FastCache::Unavailable;
                }
            }
        }
    }

    /// Run the program and return every graph output (in graph order).
    pub fn run_multi(&self, dev: &Device, input: &Tensor) -> io::Result<Vec<Tensor>> {
        if input.dims != self.input_dims {
            return Err(err(format!(
                "input dims {:?} != expected {:?}",
                input.dims, self.input_dims
            )));
        }
        if self.inputs.len() == 1 {
            self.ensure_plans(dev, &input.data);
            let mut cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *cache {
                crate::fast::FastCache::ReadyI8(plan) => {
                    return plan.run_multi(dev, &input.data);
                }
                crate::fast::FastCache::Ready(plan) => {
                    return Ok(vec![plan.run(dev, &input.data)?]);
                }
                _ => {}
            }
        }
        let mut map = HashMap::new();
        map.insert(self.input_name.clone(), input.clone());
        self.run_map_fast(dev, &map)
    }

    /// Like [`run_multi`](Self::run_multi) but writes into caller-provided
    /// output tensors (reused across runs to avoid allocation/page-fault
    /// overhead).
    pub fn run_multi_into(
        &self,
        dev: &Device,
        input: &Tensor,
        outs: &mut [Tensor],
    ) -> io::Result<()> {
        if input.dims != self.input_dims {
            return Err(err(format!(
                "input dims {:?} != expected {:?}",
                input.dims, self.input_dims
            )));
        }
        if outs.len() != self.outputs.len() {
            return Err(err(format!(
                "run_multi_into: expected {} outputs, got {}",
                self.outputs.len(),
                outs.len()
            )));
        }
        if self.inputs.len() == 1 {
            self.ensure_plans(dev, &input.data);
            let mut cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
            match &mut *cache {
                crate::fast::FastCache::ReadyI8(plan) => {
                    return plan.run_multi_into(dev, &input.data, outs);
                }
                crate::fast::FastCache::Ready(plan) => {
                    if outs.len() == 1 {
                        outs[0] = plan.run(dev, &input.data)?;
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
        let mut map = HashMap::new();
        map.insert(self.input_name.clone(), input.clone());
        let res = self.run_map_fast(dev, &map)?;
        for (dst, src) in outs.iter_mut().zip(res) {
            *dst = src;
        }
        Ok(())
    }

    /// Snapshot the packed ARGB int8 input produced by the int8 plan's first
    /// input layer (available after an int8 plan has been built by a first
    /// `run`).
    pub fn int8_input_snapshot(&self) -> Option<Vec<u8>> {
        let cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
        match &*cache {
            crate::fast::FastCache::ReadyI8(plan) => plan.packed_input_snapshot(),
            _ => None,
        }
    }

    /// Run the cached int8 plan with a pre-quantized packed RGB int8 input
    /// (`w*h*3` bytes; see [`int8_input_snapshot`](Self::int8_input_snapshot)).
    /// The int8 plan must already have been built by a prior `run` with f32
    /// input.  This copies the packed bytes into the NPU input buffer on each
    /// call; for repeated runs with the same input use
    /// [`prepare_packed_argb_input`](Self::prepare_packed_argb_input) once and
    /// then [`run_prefilled`](Self::run_prefilled).
    pub fn run_packed_argb(&self, dev: &Device, packed: &[u8]) -> io::Result<Tensor> {
        let mut cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *cache {
            crate::fast::FastCache::ReadyI8(plan) => plan.run_packed_argb(dev, packed),
            _ => Err(err("run_packed_argb: int8 plan not ready (run once with f32 input)")),
        }
    }

    /// Copy a pre-quantized packed RGB int8 input into the int8 plan's input
    /// buffer once; call [`run_prefilled`](Self::run_prefilled) afterwards.
    pub fn prepare_packed_argb_input(&self, packed: &[u8]) -> io::Result<()> {
        let mut cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *cache {
            crate::fast::FastCache::ReadyI8(plan) => plan.fill_packed_input(packed),
            _ => Err(err(
                "prepare_packed_argb_input: int8 plan not ready (run once with f32 input)",
            )),
        }
    }

    /// Run the cached int8 plan without touching the input buffer (already
    /// filled by a prior `run`/`prepare_packed_argb_input`).
    pub fn run_prefilled(&self, dev: &Device) -> io::Result<Tensor> {
        let mut cache = self.fast.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *cache {
            crate::fast::FastCache::ReadyI8(plan) => plan.run_prefilled(dev),
            _ => Err(err(
                "run_prefilled: int8 plan not ready (run once with f32 input)",
            )),
        }
    }

    /// Run with explicit tensors for every graph input (missing ones are
    /// zero-filled).
    pub fn run_map(&self, dev: &Device, inputs: &HashMap<String, Tensor>) -> io::Result<Tensor> {
        Ok(self.run_map_multi(dev, inputs)?.remove(0))
    }

    /// Like [`run_map`](Self::run_map) but returns every graph output.
    pub fn run_map_multi(
        &self,
        dev: &Device,
        inputs: &HashMap<String, Tensor>,
    ) -> io::Result<Vec<Tensor>> {
        if self.inputs.len() == 1 && inputs.len() == 1 {
            let (name, dims) = &self.inputs[0];
            if let Some(t) = inputs.get(name) {
                return self.run_multi(dev, t);
            }
            let n: usize = dims.iter().product();
            let t = Tensor {
                dims: dims.clone(),
                data: vec![0.0; n],
            };
            return self.run_multi(dev, &t);
        }
        self.run_map_fast(dev, inputs)
    }

    /// Like [`run_map_multi`](Self::run_map_multi) but writes caller-owned
    /// output tensors.
    pub fn run_map_multi_into(
        &self,
        dev: &Device,
        inputs: &HashMap<String, Tensor>,
        outs: &mut [Tensor],
    ) -> io::Result<()> {
        if self.inputs.len() == 1 && inputs.len() == 1 {
            let (name, dims) = &self.inputs[0];
            if let Some(t) = inputs.get(name) {
                return self.run_multi_into(dev, t, outs);
            }
            let n: usize = dims.iter().product();
            let t = Tensor {
                dims: dims.clone(),
                data: vec![0.0; n],
            };
            return self.run_multi_into(dev, &t, outs);
        }
        let res = self.run_map_fast(dev, inputs)?;
        if outs.len() != res.len() {
            return Err(err("run_map_multi_into: output count mismatch"));
        }
        for (dst, src) in outs.iter_mut().zip(res) {
            *dst = src;
        }
        Ok(())
    }

    pub fn run_observed(
        &self,
        dev: &Device,
        input: &Tensor,
        observe: impl FnMut(usize, &Layer, &Tensor),
    ) -> io::Result<Tensor> {
        let mut map = HashMap::new();
        map.insert(self.input_name.clone(), input.clone());
        Ok(self.run_observed_map(dev, &map, observe)?.remove(0))
    }

    /// Run the generic (non-fast) executor and collect per-layer output min/max
    /// ranges for int8 calibration.
    pub(crate) fn observe_ranges(
        &self,
        dev: &Device,
        input: &[f32],
    ) -> io::Result<HashMap<String, (f32, f32)>> {
        let mut map = HashMap::new();
        map.insert(
            self.input_name.clone(),
            Tensor {
                dims: self.input_dims.clone(),
                data: input.to_vec(),
            },
        );
        let mut ranges: HashMap<String, (f32, f32)> = HashMap::new();
        let _ = self.run_observed_map(dev, &map, |_, layer, t| {
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in &t.data {
                if v.is_finite() {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
            }
            if mn <= mx {
                ranges.insert(layer.output.clone(), (mn, mx));
            }
        })?;
        Ok(ranges)
    }

    /// Like [`run`](Self::run) but calls `observe` after every layer with the
    /// produced tensor.
    /// Debug helper: run generically and capture selected layer outputs.
    pub fn run_debug_outputs(
        &self,
        dev: &Device,
        input: &Tensor,
        wanted: &[String],
    ) -> io::Result<HashMap<String, Tensor>> {
        let mut map = HashMap::new();
        map.insert(self.input_name.clone(), input.clone());
        let mut found = HashMap::new();
        self.run_observed_map(dev, &map, |_, layer, tensor| {
            if wanted.iter().any(|w| w == &layer.output) {
                found.insert(layer.output.clone(), tensor.clone());
            }
        })?;
        Ok(found)
    }

    fn run_observed_map(
        &self,
        dev: &Device,
        inputs: &HashMap<String, Tensor>,
        observe: impl FnMut(usize, &Layer, &Tensor),
    ) -> io::Result<Vec<Tensor>> {
        self.run_map_impl(dev, inputs, observe, false)
    }

    fn run_map_fast(
        &self,
        dev: &Device,
        inputs: &HashMap<String, Tensor>,
    ) -> io::Result<Vec<Tensor>> {
        self.run_map_impl(dev, inputs, |_, _, _| {}, true)
    }

    fn run_map_impl(
        &self,
        dev: &Device,
        inputs: &HashMap<String, Tensor>,
        mut observe: impl FnMut(usize, &Layer, &Tensor),
        use_groups: bool,
    ) -> io::Result<Vec<Tensor>> {
        let mut slots: Vec<Option<Tensor>> = (0..self.layout.num_slots).map(|_| None).collect();
        let mut uses = self.layout.base_uses.clone();
        for (name, dims) in &self.inputs {
            let slot = self.layout.slot_of[name];
            match inputs.get(name) {
                Some(t) => {
                    if &t.dims != dims {
                        return Err(err(format!(
                            "input {name} dims {:?} != expected {:?}",
                            t.dims, dims
                        )));
                    }
                    slots[slot] = Some(t.clone());
                }
                None => {
                    let n: usize = dims.iter().product();
                    slots[slot] = Some(Tensor {
                        dims: dims.clone(),
                        data: vec![0.0; n],
                    });
                }
            }
        }
        let mut generic_guard = self.generic.lock().unwrap_or_else(|e| e.into_inner());
        if generic_guard.is_none() {
            *generic_guard = Some(GenericPlan::build(dev, self));
        }
        // Seed only runtime constants/initializers that a layer actually reads.
        let seed_names: Vec<String> = generic_guard
            .as_ref()
            .map(|p| p.seed.clone())
            .unwrap_or_default();
        for name in &seed_names {
            let Some(&slot) = self.layout.slot_of.get(name.as_str()) else {
                continue;
            };
            if slots[slot].is_some() {
                continue;
            }
            if let Some(t) = self.constants.get(name) {
                slots[slot] = Some(t.clone());
                continue;
            }
            if let Some(t) = self.initializers.get(name) {
                let data = match t.as_f32() {
                    Ok(v) => v,
                    Err(_) => match t.as_i64() {
                        Ok(v) => v.into_iter().map(|x| x as f32).collect(),
                        Err(_) => continue,
                    },
                };
                slots[slot] = Some(Tensor {
                    dims: t.dims.clone(),
                    data,
                });
            }
        }
        let keep = &self.layout.keep;
        let mut layer_idx = 0usize;
        while layer_idx < self.layers.len() {
            let layer = &self.layers[layer_idx];
            if use_groups {
                let group = generic_guard
                    .as_ref()
                    .and_then(|p| p.groups.get(layer_idx))
                    .and_then(|g| g.clone());
                if let Some(group) = group {
                    let in_slot = self.layout.layer_inputs[layer_idx][0];
                    let tensor = run_native_group(
                        generic_guard.as_mut().unwrap(),
                        dev,
                        &group,
                        in_slot,
                        &mut slots,
                    )?;
                    let out_slot = self.layout.layer_outputs[group.end];
                    slots[out_slot] = Some(tensor);
                    let mut touched: Vec<usize> = Vec::new();
                    for l in group.start..=group.end {
                        for &s in &self.layout.layer_inputs[l] {
                            if uses[s] > 0 {
                                uses[s] -= 1;
                            }
                            touched.push(s);
                        }
                    }
                    for s in touched {
                        if uses[s] == 0 && !keep[s] && s != out_slot {
                            slots[s] = None;
                        }
                    }
                    if uses[out_slot] == 0 && !keep[out_slot] {
                        slots[out_slot] = None;
                    }
                    layer_idx = group.end + 1;
                    continue;
                }
            }
            let in_slots = &self.layout.layer_inputs[layer_idx];
            let out_slot = self.layout.layer_outputs[layer_idx];
            macro_rules! tget {
                ($i:expr) => {
                    slots[in_slots[$i]]
                        .as_ref()
                        .ok_or_else(|| err("missing input"))?
                };
            }
            macro_rules! tget_name {
                ($name:expr) => {{
                    let s = *self
                        .layout
                        .slot_of
                        .get($name.as_str())
                        .ok_or_else(|| err("missing input"))?;
                    slots[s].as_ref().ok_or_else(|| err("missing input"))
                }};
            }
            let out_dims = self
                .shapes
                .get(&layer.output)
                .cloned()
                .ok_or_else(|| err(format!("missing shape for {}", layer.output)))?;
            let data: Vec<f32> = (|| -> io::Result<Vec<f32>> { Ok(match &layer.op {
                LayerOp::Conv { shape, weight, bias } => {
                    let x = tget!(0);
                    let batch = x.dims[0];
                    let in_plane = shape.in_c * shape.in_h * shape.in_w;
                    let out_plane = shape.out_c * shape.out_h() * shape.out_w();
                    let cached = generic_guard
                        .as_mut()
                        .and_then(|p| p.convs.get_mut(layer_idx))
                        .and_then(|c| c.as_mut());
                    if let Some(cm) = cached {
                        if batch == 1 {
                            cm.fill_from_nchw_f32(&x.data, shape.in_h, shape.in_w, None)?;
                            cm.submit_with_sync(dev, true)?;
                            cm.read_out_f32()
                        } else {
                            let mut out = Vec::with_capacity(batch * out_plane);
                            for bi in 0..batch {
                                let src = &x.data[bi * in_plane..(bi + 1) * in_plane];
                                cm.fill_from_nchw_f32(src, shape.in_h, shape.in_w, None)?;
                                cm.submit_with_sync(dev, true)?;
                                let part = cm.read_out_f32();
                                out.extend_from_slice(&part);
                            }
                            out
                        }
                    } else if let Some(cc) = generic_guard
                        .as_mut()
                        .and_then(|p| p.conv_chunks.get_mut(layer_idx))
                        .and_then(|c| c.as_mut())
                    {
                        let out_c = cc.out_c;
                        let out_sp = cc.out_h * cc.out_w;
                        let mut out = vec![0f32; batch * out_c * out_sp];
                        for bi in 0..batch {
                            let obase = bi * out_c * out_sp;
                            let mut ch0 = 0usize;
                            for m in cc.models.iter_mut() {
                                let c_in = m.shape.in_c;
                                let ibase = bi * in_plane + ch0 * shape.in_h * shape.in_w;
                                let src = &x.data[ibase..ibase + c_in * shape.in_h * shape.in_w];
                                m.fill_from_nchw_f32(src, shape.in_h, shape.in_w, None)?;
                                m.submit_with_sync(dev, true)?;
                                let part = m.read_out_f32();
                                for (d, v) in out[obase..obase + out_c * out_sp]
                                    .iter_mut()
                                    .zip(part.iter())
                                {
                                    *d += *v;
                                }
                                ch0 += c_in;
                            }
                            if !cc.bias.is_empty() {
                                for c in 0..out_c {
                                    let bv = cc.bias.get(c).copied().unwrap_or(0.0);
                                    let row = &mut out[obase + c * out_sp..obase + (c + 1) * out_sp];
                                    for v in row {
                                        *v += bv;
                                    }
                                }
                            }
                            if let Some(max) = cc.relux {
                                let row = &mut out[obase..obase + out_c * out_sp];
                                for v in row {
                                    *v = v.clamp(0.0, max);
                                }
                            }
                        }
                        out
                    } else {
                        let mut out = Vec::with_capacity(batch * out_plane);
                        for bi in 0..batch {
                            let inp16: Vec<u16> = x.data[bi * in_plane..(bi + 1) * in_plane]
                                .iter()
                                .map(|&v| from_f32(v))
                                .collect();
                            let mut part = conv2d_f16(dev, *shape, &inp16, weight)?;
                            if let Some(b) = bias {
                                let out_c = shape.out_c;
                                let atoms = part.len() / out_c;
                                for c in 0..out_c {
                                    let bv = b[c];
                                    for a in 0..atoms {
                                        part[c * atoms + a] += bv;
                                    }
                                }
                            }
                            if let Some(&max) = self.conv_relux.get(&layer.output) {
                                for v in &mut part {
                                    *v = v.clamp(0.0, max);
                                }
                            }
                            if batch == 1 {
                                return Ok(part);
                            }
                            out.extend_from_slice(&part);
                        }
                        out
                    }
                }
                LayerOp::Clip { min, max } => {
                    let x = tget!(0);
                    cpu_kernels::clip_slice(&x.data, *min, *max)
                }
                LayerOp::Eltwise { op } => {
                    // Small elementwise ops run on the CPU: switching the NPU
                    // between CNA and DPU-EW families needs a ~107 ms reset.
                    let a = tget!(0);
                    let b = tget!(1);
                    let bop = match op {
                        EltwiseOp::Add => BinOp::Add,
                        EltwiseOp::Sub => BinOp::Sub,
                        EltwiseOp::Mul => BinOp::Mul,
                        EltwiseOp::Max => BinOp::Max,
                    };
                    cpu_kernels::binary_broadcast(bop, &a.data, &a.dims, &b.data, &b.dims)?
                }
                LayerOp::GlobalAveragePool => {
                    // CPU: global average is a cheap reduction; the NPU path
                    // would need one submit per 8-channel block.
                    let x = tget!(0);
                    let n = x.dims[0];
                    let c = x.dims[1];
                    let plane = x.dims[2] * x.dims[3];
                    let mut out = vec![0f32; n * c];
                    for ni in 0..n {
                        for ch in 0..c {
                            let base = (ni * c + ch) * plane;
                            let mut sum = 0f64;
                            for v in &x.data[base..base + plane] {
                                sum += *v as f64;
                            }
                            out[ni * c + ch] = (sum / plane as f64) as f32;
                        }
                    }
                    out
                }
                LayerOp::Gemm {
                    k,
                    n,
                    weight_t,
                    bias,
                    alpha,
                    beta,
                } => {
                    let x = tget!(0);
                    if x.data.len() != *k {
                        return Err(err(format!(
                            "Gemm input len {} != k {}",
                            x.data.len(),
                            k
                        )));
                    }
                    let cached = generic_guard
                        .as_ref()
                        .and_then(|p| p.small_gems.get(layer_idx))
                        .and_then(|g| g.as_ref());
                    let mut out = if let Some(w) = cached {
                        let mut o = vec![0f32; *n];
                        cpu_kernels::matmul_f32_add(&x.data[..*k], w, &mut o, 1, *k, *n);
                        o
                    } else {
                        let a16 = to_u16(&x.data);
                        gemm_f16(dev, 1, *n, *k, &a16, weight_t)?
                    };
                    for (o, v) in out.iter_mut().enumerate() {
                        let mut y = *v * *alpha;
                        if let Some(b) = bias {
                            y += *beta * b[o];
                        }
                        *v = y;
                    }
                    out
                }
                LayerOp::MaxPool { shape } => {
                    let x = tget!(0);
                    let (c, h, w) = (x.dims[1], x.dims[2], x.dims[3]);
                    let (pt, _pr, _pb, pl) = shape.padding;
                    cpu_kernels::maxpool_f32(
                        &x.data,
                        c,
                        h,
                        w,
                        shape.out_h,
                        shape.out_w,
                        shape.kernel_h,
                        shape.kernel_w,
                        shape.stride_h,
                        shape.stride_w,
                        pt,
                        pl,
                    )
                }
                LayerOp::Concat { axis } => {
                    let tens: Vec<&Tensor> = layer
                        .inputs
                        .iter()
                        .map(|n| tget_name!(n))
                        .collect::<Result<Vec<_>, _>>()?;
                    let outer: usize = out_dims[..*axis].iter().product();
                    let inner: usize = out_dims[*axis + 1..].iter().product();
                    let out_c = out_dims[*axis];
                    let mut out = vec![0f32; outer * out_c * inner];
                    let mut off = 0usize;
                    for t in &tens {
                        let tc = t.dims[*axis];
                        for o in 0..outer {
                            let sb = o * tc * inner;
                            let db = (o * out_c + off) * inner;
                            out[db..db + tc * inner]
                                .copy_from_slice(&t.data[sb..sb + tc * inner]);
                        }
                        off += tc;
                    }
                    out
                }
                LayerOp::Cpu { kind } => match kind {
                    CpuOp::Sigmoid => {
                        let x = tget!(0);
                        cpu_kernels::sigmoid_slice(&x.data)
                    }
                    CpuOp::HardSigmoid { alpha, beta } => {
                        let x = tget!(0);
                        x.data
                            .iter()
                            .map(|&v| (alpha * v + beta).clamp(0.0, 1.0))
                            .collect()
                    }
                    CpuOp::Erf => {
                        let x = tget!(0);
                        cpu_kernels::erf_slice(&x.data)
                    }
                    CpuOp::Sin => {
                        let x = tget!(0);
                        cpu_kernels::sin_slice(&x.data)
                    }
                    CpuOp::Cos => {
                        let x = tget!(0);
                        cpu_kernels::cos_slice(&x.data)
                    }
                    CpuOp::Tan => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| v.tan()).collect()
                    }
                    CpuOp::Tanh => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| v.tanh()).collect()
                    }
                    CpuOp::Sqrt => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| v.sqrt()).collect()
                    }
                    CpuOp::Exp => {
                        let x = tget!(0);
                        cpu_kernels::exp_slice(&x.data)
                    }
                    CpuOp::Abs => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| v.abs()).collect()
                    }
                    CpuOp::Neg => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| -v).collect()
                    }
                    CpuOp::LeakyRelu { alpha } => {
                        let x = tget!(0);
                        cpu_kernels::leaky_relu(&x.data, *alpha)
                    }
                    CpuOp::Softmax { axis } => {
                        let x = tget!(0);
                        let outer: usize = x.dims[..*axis].iter().product();
                        let n: usize = x.dims[*axis];
                        let inner: usize = x.dims[*axis + 1..].iter().product();
                        if inner == 1 {
                            cpu_kernels::softmax_last(&x.data, outer, n)
                        } else {
                            let mut out = x.data.clone();
                            for o in 0..outer {
                                for i in 0..inner {
                                    let base = (o * n) * inner + i;
                                    let mut m = f32::NEG_INFINITY;
                                    for j in 0..n {
                                        m = m.max(x.data[base + j * inner]);
                                    }
                                    let mut sum = 0f32;
                                    for j in 0..n {
                                        let e =
                                            cpu_kernels::fast_exp(x.data[base + j * inner] - m);
                                        out[base + j * inner] = e;
                                        sum += e;
                                    }
                                    for j in 0..n {
                                        out[base + j * inner] /= sum;
                                    }
                                }
                            }
                            out
                        }
                    }
                    CpuOp::BatchNorm { g, b, m, v, eps } => {
                        let x = tget!(0);
                        let c = x.dims[1];
                        let plane = x.numel() / c;
                        let mut out = vec![0f32; x.numel()];
                        for ch in 0..c {
                            let f = g[ch] / (v[ch] + eps).sqrt();
                            for i in 0..plane {
                                out[ch * plane + i] = (x.data[ch * plane + i] - m[ch]) * f + b[ch];
                            }
                        }
                        out
                    }
                    CpuOp::LayerNorm {
                        axis,
                        eps,
                        scale,
                        bias,
                    } => {
                        let x = tget!(0);
                        let outer: usize = x.dims[..*axis].iter().product();
                        let norm: usize = x.dims[*axis..].iter().product();
                        let mut out: Vec<f32> = Vec::with_capacity(x.data.len());
                        unsafe {
                            out.set_len(x.data.len());
                        }
                        let sc_vec = scale.as_ref().filter(|s| s.len() == norm);
                        let bi_vec = bias.as_ref().filter(|b| b.len() == norm);
                        if norm == 0 {
                            return Ok(out);
                        }
                        for o in 0..outer {
                            let base = o * norm;
                            let row = &x.data[base..base + norm];
                            let mean;
                            let var;
                            #[cfg(target_arch = "aarch64")]
                            {
                                use std::arch::aarch64::*;
                                unsafe {
                                    let rp = row.as_ptr();
                                    let mut sacc = vdupq_n_f32(0.0);
                                    let mut i = 0usize;
                                    while i + 4 <= norm {
                                        sacc = vaddq_f32(sacc, vld1q_f32(rp.add(i)));
                                        i += 4;
                                    }
                                    let mut sm = vaddvq_f32(sacc);
                                    while i < norm {
                                        sm += *rp.add(i);
                                        i += 1;
                                    }
                                    mean = sm / norm as f32;
                                    let mv = vdupq_n_f32(mean);
                                    let mut vacc = vdupq_n_f32(0.0);
                                    let mut j = 0usize;
                                    while j + 4 <= norm {
                                        let d = vsubq_f32(vld1q_f32(rp.add(j)), mv);
                                        vacc = vfmaq_f32(vacc, d, d);
                                        j += 4;
                                    }
                                    let mut vm = vaddvq_f32(vacc);
                                    while j < norm {
                                        let d = *rp.add(j) - mean;
                                        vm += d * d;
                                        j += 1;
                                    }
                                    var = vm / norm as f32;
                                    let inv = 1.0 / (var + *eps).sqrt();
                                    let invv = vdupq_n_f32(inv);
                                    let op = out.as_mut_ptr().add(base);
                                    let mut k = 0usize;
                                    if let (Some(sc), Some(bi)) = (sc_vec, bi_vec) {
                                        let scp = sc.as_ptr();
                                        let bip = bi.as_ptr();
                                        while k + 4 <= norm {
                                            let v = vmulq_f32(
                                                vsubq_f32(vld1q_f32(rp.add(k)), mv),
                                                invv,
                                            );
                                            let r = vfmaq_f32(
                                                vld1q_f32(bip.add(k)),
                                                v,
                                                vld1q_f32(scp.add(k)),
                                            );
                                            vst1q_f32(op.add(k), r);
                                            k += 4;
                                        }
                                        while k < norm {
                                            *op.add(k) = (*rp.add(k) - mean) * inv
                                                * *scp.add(k)
                                                + *bip.add(k);
                                            k += 1;
                                        }
                                    } else {
                                        while k < norm {
                                            let mut v = (*rp.add(k) - mean) * inv;
                                            if let Some(sc) = sc_vec {
                                                v *= if sc.len() == 1 { sc[0] } else { sc[k] };
                                            } else if let Some(sc) = scale {
                                                if !sc.is_empty() {
                                                    v *= if sc.len() == 1 { sc[0] } else { sc[k % sc.len()] };
                                                }
                                            }
                                            if let Some(bi) = bias {
                                                if !bi.is_empty() {
                                                    v += if bi.len() == 1 { bi[0] } else { bi[k % bi.len()] };
                                                }
                                            }
                                            *op.add(k) = v;
                                            k += 1;
                                        }
                                    }
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                let sm: f32 = row.iter().sum();
                                mean = sm / norm as f32;
                                let vm: f32 = row
                                    .iter()
                                    .map(|&v| {
                                        let d = v - mean;
                                        d * d
                                    })
                                    .sum();
                                var = vm / norm as f32;
                                let inv = 1.0 / (var + *eps).sqrt();
                                for i in 0..norm {
                                    let mut v = (row[i] - mean) * inv;
                                    if let Some(sc) = scale {
                                        if !sc.is_empty() {
                                            v *= if sc.len() == 1 { sc[0] } else { sc[i % sc.len()] };
                                        }
                                    }
                                    if let Some(bi) = bias {
                                        if !bi.is_empty() {
                                            v += if bi.len() == 1 { bi[0] } else { bi[i % bi.len()] };
                                        }
                                    }
                                    out[base + i] = v;
                                }
                            }
                            let _ = (mean, var);
                        }
                        out
                    }
                    CpuOp::Identity => {
                        let can_move = generic_guard
                            .as_ref()
                            .map(|p| p.move_inputs.contains(&layer.inputs[0]))
                            .unwrap_or(false);
                        if can_move {
                            if let Some(t) = slots[in_slots[0]].take() {
                                t.data
                            } else {
                                return Err(err("missing input"));
                            }
                        } else {
                            let x = tget!(0);
                            x.data.clone()
                        }
                    }
                    CpuOp::Pad { pads } => {
                        let x = tget!(0);
                        cpu_kernels::pad_zero_f32(&x.data, &x.dims, pads, &out_dims)
                    }
                    CpuOp::Slice { starts, steps, rev } => {
                        let x = tget!(0);
                        let rank = x.dims.len();
                        let mut src_strides = vec![1usize; rank];
                        for i in (0..rank.saturating_sub(1)).rev() {
                            src_strides[i] = src_strides[i + 1] * x.dims[i + 1];
                        }
                        let total: usize = out_dims.iter().product();
                        let mut out = Vec::with_capacity(total);
                        if rank == 0 {
                            out.extend_from_slice(&x.data);
                        } else {
                            let inner_len = out_dims[rank - 1];
                            let inner_start = starts[rank - 1];
                            let inner_step = steps[rank - 1];
                            let inner_rev = rev[rank - 1];
                            let outer_total: usize = out_dims[..rank - 1].iter().product();
                            let mut cnt = vec![0usize; rank - 1];
                            for _ in 0..outer_total {
                                let mut base = 0usize;
                                for d in 0..rank - 1 {
                                    let pos = if rev[d] {
                                        starts[d].saturating_sub(cnt[d] * steps[d])
                                    } else {
                                        starts[d] + cnt[d] * steps[d]
                                    };
                                    base += pos * src_strides[d];
                                }
                                if inner_step == 1 && !inner_rev {
                                    out.extend_from_slice(
                                        &x.data[base + inner_start..base + inner_start + inner_len],
                                    );
                                } else {
                                    for i in 0..inner_len {
                                        let pos = if inner_rev {
                                            inner_start.saturating_sub(i * inner_step)
                                        } else {
                                            inner_start + i * inner_step
                                        };
                                        out.push(x.data[base + pos]);
                                    }
                                }
                                for d in (0..rank - 1).rev() {
                                    cnt[d] += 1;
                                    if cnt[d] < out_dims[d] {
                                        break;
                                    }
                                    cnt[d] = 0;
                                }
                            }
                        }
                        out
                    }
                    CpuOp::Gather { axis, indices, idx_dims } => {
                        let x = tget!(0);
                        let axis_len = x.dims[*axis];
                        let outer: usize = x.dims[..*axis].iter().product();
                        let inner: usize = x.dims[*axis + 1..].iter().product();
                        let idx_total: usize = idx_dims.iter().product();
                        let mut out = Vec::with_capacity(outer * idx_total * inner);
                        for o in 0..outer {
                            for j in 0..idx_total {
                                let mut ii = indices[j];
                                if ii < 0 {
                                    ii += axis_len as i64;
                                }
                                let ii = ii.clamp(0, axis_len as i64 - 1) as usize;
                                let src = (o * axis_len + ii) * inner;
                                out.extend_from_slice(&x.data[src..src + inner]);
                            }
                        }
                        out
                    }
                    CpuOp::GatherDyn { axis } => {
                        let x = tget!(0);
                        let idx_t = tget!(1);
                        let axis_len = x.dims[*axis];
                        let outer: usize = x.dims[..*axis].iter().product();
                        let inner: usize = x.dims[*axis + 1..].iter().product();
                        let idx_total = idx_t.data.len();
                        let mut out = Vec::with_capacity(outer * idx_total * inner);
                        for o in 0..outer {
                            for &iv in &idx_t.data {
                                let mut ii = if iv >= 0.0 {
                                    (iv + 0.5) as i64
                                } else {
                                    (iv - 0.5) as i64
                                };
                                if ii < 0 {
                                    ii += axis_len as i64;
                                }
                                if ii < 0 || ii >= axis_len as i64 {
                                    return Err(err("GatherDyn index out of range"));
                                }
                                let src = (o * axis_len + ii as usize) * inner;
                                out.extend_from_slice(&x.data[src..src + inner]);
                            }
                        }
                        out
                    }
                    CpuOp::GatherConst { axis, dims, table } => {
                        let idx_t = tget!(0);
                        let axis_len = dims[*axis];
                        let outer: usize = dims[..*axis].iter().product();
                        let inner: usize = dims[*axis + 1..].iter().product();
                        let idx_total = idx_t.data.len();
                        let mut out = Vec::with_capacity(outer * idx_total * inner);
                        for o in 0..outer {
                            for &iv in &idx_t.data {
                                let mut ii = if iv >= 0.0 {
                                    (iv + 0.5) as i64
                                } else {
                                    (iv - 0.5) as i64
                                };
                                if ii < 0 {
                                    ii += axis_len as i64;
                                }
                                if ii < 0 || ii >= axis_len as i64 {
                                    return Err(err("Gather index out of range"));
                                }
                                let src = (o * axis_len + ii as usize) * inner;
                                out.extend_from_slice(&table[src..src + inner]);
                            }
                        }
                        out
                    }
                    CpuOp::GatherElements { axis } => {
                        let x = tget!(0);
                        let idx_t = tget!(1);
                        let rank = x.dims.len();
                        if rank == 2 && *axis == 1 {
                            let rows = idx_t.dims[0].min(x.dims[0]);
                            let cols = idx_t.dims[1];
                            let xcols = x.dims[1];
                            let mut out = Vec::with_capacity(rows * cols);
                            for r in 0..rows {
                                let ib = r * xcols;
                                let ob = r * cols;
                                for c in 0..cols {
                                    let iv = idx_t.data[ob + c];
                                    let gi = if iv >= 0.0 {
                                        (iv + 0.5) as i64
                                    } else {
                                        (iv - 0.5) as i64
                                    };
                                    let gi = if gi < 0 { gi + xcols as i64 } else { gi };
                                    let gi = gi.clamp(0, xcols.saturating_sub(1) as i64) as usize;
                                    out.push(x.data[ib + gi]);
                                }
                            }
                            return Ok(out);
                        }
                        let mut dst_st = vec![1usize; rank];
                        let mut src_st = vec![1usize; rank];
                        for i in (0..rank.saturating_sub(1)).rev() {
                            dst_st[i] = dst_st[i + 1] * idx_t.dims[i + 1];
                            src_st[i] = src_st[i + 1] * x.dims[i + 1];
                        }
                        let total = idx_t.data.len();
                        let mut out = Vec::with_capacity(total);
                        for idx in 0..total {
                            let rem0 = idx;
                            let mut src_off = 0usize;
                            let mut rem = rem0;
                            let mut coords = vec![0usize; rank];
                            for d in (0..rank).rev() {
                                coords[d] = rem % idx_t.dims[d].max(1);
                                rem /= idx_t.dims[d].max(1);
                            }
                            let mut gi = idx_t.data[idx].round() as i64;
                            if gi < 0 {
                                gi += x.dims[*axis] as i64;
                            }
                            let gi = gi.clamp(0, x.dims[*axis].saturating_sub(1) as i64) as usize;
                            for d in 0..rank {
                                let c = if d == *axis { gi } else { coords[d].min(x.dims[d].saturating_sub(1)) };
                                src_off += c * src_st[d];
                            }
                            out.push(x.data[src_off]);
                        }
                        let _ = dst_st;
                        out
                    }
                    CpuOp::InstanceNorm { scale, bias, eps } => {
                        let x = tget!(0);
                        let n = x.dims[0];
                        let c = x.dims[1];
                        let plane: usize = x.dims[2..].iter().product();
                        let mut out = vec![0f32; x.data.len()];
                        for ni in 0..n {
                            for ci in 0..c {
                                let base = (ni * c + ci) * plane;
                                let row = &x.data[base..base + plane];
                                let mean = row.iter().sum::<f32>() / plane.max(1) as f32;
                                let var = row
                                    .iter()
                                    .map(|&v| {
                                        let d = v - mean;
                                        d * d
                                    })
                                    .sum::<f32>()
                                    / plane.max(1) as f32;
                                let inv = 1.0 / (var + *eps).sqrt();
                                let sc = if scale.len() == 1 { scale[0] } else { scale[ci % scale.len()] };
                                let bi = if bias.len() == 1 { bias[0] } else { bias[ci % bias.len()] };
                                for i in 0..plane {
                                    out[base + i] = (row[i] - mean) * inv * sc + bi;
                                }
                            }
                        }
                        out
                    }
                    CpuOp::ArgMax { axis, keepdims } => {
                        let x = tget!(0);
                        let outer: usize = x.dims[..*axis].iter().product();
                        let n = x.dims[*axis];
                        let inner: usize = x.dims[*axis + 1..].iter().product();
                        let mut out = vec![0f32; outer * inner];
                        for o in 0..outer {
                            for i in 0..inner {
                                let mut best_i = 0usize;
                                let mut best_v = f32::NEG_INFINITY;
                                for j in 0..n {
                                    let v = x.data[(o * n + j) * inner + i];
                                    if v > best_v {
                                        best_v = v;
                                        best_i = j;
                                    }
                                }
                                out[o * inner + i] = best_i as f32;
                            }
                        }
                        let _ = keepdims;
                        out
                    }
                    CpuOp::Less | CpuOp::Greater | CpuOp::GreaterOrEqual => {
                        let a = tget!(0);
                        let b = tget!(1);
                        let ast = broadcast_strides_of(&a.dims, &out_dims);
                        let bst = broadcast_strides_of(&b.dims, &out_dims);
                        let total: usize = out_dims.iter().product();
                        let mut out = Vec::with_capacity(total);
                        for idx in 0..total {
                            let av = a.data[broadcast_offset(idx, &out_dims, &ast)];
                            let bv = b.data[broadcast_offset(idx, &out_dims, &bst)];
                            let r = match kind {
                                CpuOp::Less => av < bv,
                                CpuOp::Greater => av > bv,
                                _ => av >= bv,
                            };
                            out.push(if r { 1.0 } else { 0.0 });
                        }
                        out
                    }
                    CpuOp::Softplus => {
                        let x = tget!(0);
                        x.data
                            .iter()
                            .map(|&v| if v > 20.0 { v } else { v.exp().ln_1p() })
                            .collect()
                    }
                    CpuOp::CumSum { axis, exclusive, reverse } => {
                        let x = tget!(0);
                        let outer: usize = x.dims[..*axis].iter().product();
                        let n = x.dims[*axis];
                        let inner: usize = x.dims[*axis + 1..].iter().product();
                        let mut out = vec![0f32; x.data.len()];
                        for o in 0..outer {
                            for i in 0..inner {
                                let mut acc = 0f32;
                                for step in 0..n {
                                    let j = if *reverse { n - 1 - step } else { step };
                                    let v = x.data[(o * n + j) * inner + i];
                                    if *exclusive {
                                        out[(o * n + j) * inner + i] = acc;
                                        acc += v;
                                    } else {
                                        acc += v;
                                        out[(o * n + j) * inner + i] = acc;
                                    }
                                }
                            }
                        }
                        out
                    }
                    CpuOp::RandomNormal { mean, scale, seed } => {
                        let total: usize = out_dims.iter().product();
                        let mut state = if *seed == 0 { 0x9e37_79b9_7f4a_7c15u64 } else { *seed };
                        let mut out = Vec::with_capacity(total);
                        let mut i = 0usize;
                        while i < total {
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            let u1 = ((state >> 11) as f64 + 1.0) / ((1u64 << 53) as f64);
                            state ^= state << 13;
                            state ^= state >> 7;
                            state ^= state << 17;
                            let u2 = ((state >> 11) as f64 + 1.0) / ((1u64 << 53) as f64);
                            let r = (-2.0 * u1.ln()).sqrt();
                            let z0 = (r * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
                            let z1 = (r * (2.0 * std::f64::consts::PI * u2).sin()) as f32;
                            out.push(mean + scale * z0);
                            i += 1;
                            if i < total {
                                out.push(mean + scale * z1);
                                i += 1;
                            }
                        }
                        out
                    }
                    CpuOp::TopK { axis, k, largest, indices } => {
                        let x = tget!(0);
                        let outer: usize = x.dims[..*axis].iter().product();
                        let n = x.dims[*axis];
                        let inner: usize = x.dims[*axis + 1..].iter().product();
                        let kk = (*k).min(n);
                        let mut out = Vec::with_capacity(outer * kk * inner);
                        for o in 0..outer {
                            for i in 0..inner {
                                let mut pairs: Vec<(f32, usize)> = (0..n)
                                    .map(|j| (x.data[(o * n + j) * inner + i], j))
                                    .collect();
                                if *largest {
                                    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                                } else {
                                    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                                }
                                for j in 0..kk {
                                    out.push(if *indices { pairs[j].1 as f32 } else { pairs[j].0 });
                                }
                            }
                        }
                        out
                    }
                    CpuOp::Mod { fmod } => {
                        let a = tget!(0);
                        let b = tget!(1);
                        let ast = broadcast_strides_of(&a.dims, &out_dims);
                        let bst = broadcast_strides_of(&b.dims, &out_dims);
                        let total: usize = out_dims.iter().product();
                        let mut out = Vec::with_capacity(total);
                        for idx in 0..total {
                            let av = a.data[broadcast_offset(idx, &out_dims, &ast)];
                            let bv = b.data[broadcast_offset(idx, &out_dims, &bst)];
                            out.push(if *fmod { av % bv } else { av - (av / bv).trunc() * bv });
                        }
                        out
                    }
                    CpuOp::Einsum { equation } => {
                        if equation == "bchw,bkc->bkhw" {
                            let a = tget!(0);
                            let b = tget!(1);
                            if a.dims.len() == 4 && b.dims.len() == 3 {
                                let (bb, cc, hh, ww) =
                                    (a.dims[0], a.dims[1], a.dims[2], a.dims[3]);
                                let kk = b.dims[1];
                                if b.dims[0] == bb && b.dims[2] == cc {
                                    let p = hh * ww;
                                    let mut out = vec![0f32; bb * kk * p];
                                    for bi in 0..bb {
                                        let bm = &b.data[bi * kk * cc..(bi + 1) * kk * cc];
                                        let xs = &a.data[bi * cc * p..(bi + 1) * cc * p];
                                        let os = &mut out[bi * kk * p..(bi + 1) * kk * p];
                                        cpu_kernels::matmul_f32_add(bm, xs, os, kk, cc, p);
                                    }
                                    return Ok(out);
                                }
                            }
                        } else if equation == "bmchw,bnmc->bmhwn" {
                            let a = tget!(0);
                            let b = tget!(1);
                            if a.dims.len() == 5 && b.dims.len() == 4 {
                                let (bb, mm, cc, hh, ww) = (
                                    a.dims[0],
                                    a.dims[1],
                                    a.dims[2],
                                    a.dims[3],
                                    a.dims[4],
                                );
                                let nn = b.dims[1];
                                if b.dims[0] == bb && b.dims[2] == mm && b.dims[3] == cc {
                                    let p = hh * ww;
                                    let mut out = vec![0f32; bb * mm * p * nn];
                                    let mut bm_buf = vec![0f32; nn * cc];
                                    for bi in 0..bb {
                                        for mi in 0..mm {
                                            for ni in 0..nn {
                                                let src = ((bi * nn + ni) * mm + mi) * cc;
                                                bm_buf[ni * cc..(ni + 1) * cc]
                                                    .copy_from_slice(&b.data[src..src + cc]);
                                            }
                                            let xs = &a.data
                                                [(bi * mm + mi) * cc * p..((bi * mm + mi) + 1) * cc * p];
                                            let y = cpu_kernels::matmul_f32(
                                                &bm_buf,
                                                xs,
                                                nn,
                                                cc,
                                                p,
                                            );
                                            let os = &mut out
                                                [(bi * mm + mi) * p * nn..((bi * mm + mi) + 1) * p * nn];
                                            for pi in 0..p {
                                                for ni in 0..nn {
                                                    os[pi * nn + ni] = y[ni * p + pi];
                                                }
                                            }
                                        }
                                    }
                                    return Ok(out);
                                }
                            }
                        }
                        let (pats, rhs) = parse_einsum_eq(equation)?;
                        if pats.len() != layer.inputs.len() {
                            return Err(err("Einsum runtime input mismatch"));
                        }
                        let mut ts: Vec<&Tensor> = Vec::with_capacity(pats.len());
                        let mut sizes: [usize; 256] = [1; 256];
                        let mut present = [false; 256];
                        for (p, inp) in pats.iter().zip(layer.inputs.iter()) {
                            let t = tget_name!(inp)?;
                            if t.dims.len() != p.chars().count() {
                                return Err(err("Einsum rank mismatch"));
                            }
                            for (c, &d) in p.chars().zip(t.dims.iter()) {
                                let idx = c as usize;
                                if present[idx] && sizes[idx] != d && sizes[idx] != 1 && d != 1 {
                                    return Err(err("Einsum dim mismatch"));
                                }
                                if d > sizes[idx] {
                                    sizes[idx] = d;
                                }
                                present[idx] = true;
                            }
                            ts.push(t);
                        }
                        let rhs_chars: Vec<char> = rhs.chars().collect();
                        let mut in_rhs = [false; 256];
                        for &c in &rhs_chars {
                            in_rhs[c as usize] = true;
                        }
                        let mut out_letters: Vec<char> = Vec::new();
                        for c in 0..256usize {
                            if present[c] && !in_rhs[c] {
                                out_letters.push(c as u8 as char);
                            }
                        }
                        let out_dims_v: Vec<usize> = rhs_chars.iter().map(|&c| sizes[c as usize]).collect();
                        let total_out: usize = out_dims_v.iter().product();
                        let contract_cnt: usize = out_letters.iter().map(|&c| sizes[c as usize]).product();
                        let mut strides: Vec<Vec<usize>> = Vec::with_capacity(pats.len());
                        for t in &ts {
                            let rank = t.dims.len();
                            let mut st = vec![1usize; rank];
                            for i in (0..rank.saturating_sub(1)).rev() {
                                st[i] = st[i + 1] * t.dims[i + 1];
                            }
                            strides.push(st);
                        }
                        let pat_chars: Vec<Vec<char>> = pats.iter().map(|p| p.chars().collect()).collect();
                        let mut out = Vec::with_capacity(total_out);
                        for oidx in 0..total_out {
                            let mut coord = [0usize; 256];
                            let mut rem = oidx;
                            for d in (0..rhs_chars.len()).rev() {
                                let dim = out_dims_v[d];
                                let c = rem % dim.max(1);
                                rem /= dim.max(1);
                                coord[rhs_chars[d] as usize] = c;
                            }
                            let mut acc = 0f32;
                            for cidx in 0..contract_cnt {
                                let mut rem = cidx;
                                for d in (0..out_letters.len()).rev() {
                                    let c = out_letters[d] as usize;
                                    let dim = sizes[c];
                                    coord[c] = rem % dim.max(1);
                                    rem /= dim.max(1);
                                }
                                let mut prod = 1f32;
                                for (ti, t) in ts.iter().enumerate() {
                                    let mut off = 0usize;
                                    for (pi, &c) in pat_chars[ti].iter().enumerate() {
                                        off += coord[c as usize] * strides[ti][pi];
                                    }
                                    prod *= t.data[off];
                                }
                                acc += prod;
                            }
                            out.push(acc);
                        }
                        out
                    }
                    CpuOp::ScatterND { reduction_add } => {
                        let data = tget!(0);
                        let indices = tget!(1);
                        let updates = tget!(2);
                        let out_shape = &data.dims;
                        let idx_rank = indices.dims.len();
                        if idx_rank == 0 {
                            return Err(err("ScatterND: bad indices rank"));
                        }
                        let k = indices.dims[idx_rank - 1];
                        let n_idx: usize = indices.dims[..idx_rank - 1].iter().product();
                        let slice_size: usize = out_shape[k..].iter().product();
                        let mut out = data.data.clone();
                        let strides = {
                            let rank = out_shape.len();
                            let mut st = vec![1usize; rank];
                            for i in (0..rank.saturating_sub(1)).rev() {
                                st[i] = st[i + 1] * out_shape[i + 1];
                            }
                            st
                        };
                        for ii in 0..n_idx {
                            let mut off = 0usize;
                            for d in 0..k {
                                let mut v = indices.data[ii * k + d].round() as i64;
                                if v < 0 {
                                    v += out_shape[d] as i64;
                                }
                                if v < 0 || v >= out_shape[d] as i64 {
                                    return Err(err("ScatterND index out of range"));
                                }
                                off += v as usize * strides[d];
                            }
                            let u0 = ii * slice_size;
                            if u0 + slice_size > updates.data.len() {
                                return Err(err("ScatterND updates too short"));
                            }
                            if *reduction_add {
                                for j in 0..slice_size {
                                    out[off + j] += updates.data[u0 + j];
                                }
                            } else {
                                out[off..off + slice_size]
                                    .copy_from_slice(&updates.data[u0..u0 + slice_size]);
                            }
                        }
                        out
                    }
                    CpuOp::ResizeNearest { fy, fx } => {
                        let (fy, fx) = (*fy, *fx);
                        let x = tget!(0);
                        let n = x.dims[0];
                        let c = x.dims[1];
                        let h = x.dims[2];
                        let w = x.dims[3];
                        let (nh, nw) = (h * fy, w * fx);
                        let mut out = vec![0f32; n * c * nh * nw];
                        let planes = n * c;
                        for plane in 0..planes {
                            let ib = plane * h * w;
                            let ob = plane * nh * nw;
                            for y in 0..h {
                                let srow = &x.data[ib + y * w..ib + (y + 1) * w];
                                let row0 = y * fy;
                                let dbase = ob + row0 * nw;
                                if fx == 1 && nw == w {
                                    out[dbase..dbase + nw].copy_from_slice(srow);
                                } else if fx == 2 && nw == 2 * w {
                                    for i in 0..w {
                                        let v = srow[i];
                                        out[dbase + 2 * i] = v;
                                        out[dbase + 2 * i + 1] = v;
                                    }
                                } else {
                                    for xx in 0..nw {
                                        out[dbase + xx] = srow[xx / fx];
                                    }
                                }
                                for ky in 1..fy {
                                    let src = dbase;
                                    let dst = ob + (row0 + ky) * nw;
                                    let (left, right) = out.split_at_mut(dst);
                                    right[..nw].copy_from_slice(&left[src..src + nw]);
                                }
                            }
                        }
                        out
                    }
                    CpuOp::ResizeNearestTo { out_h, out_w, half_pixel } => {
                        let x = tget!(0);
                        let n = x.dims[0];
                        let c = x.dims[1];
                        let h = x.dims[2];
                        let w = x.dims[3];
                        let mut out = vec![0f32; n * c * out_h * out_w];
                        for ni in 0..n {
                            for ch in 0..c {
                                let ib = (ni * c + ch) * h * w;
                                let ob = (ni * c + ch) * out_h * out_w;
                                for oy in 0..*out_h {
                                    let sy = if *half_pixel {
                                        (((oy as f64 + 0.5) * h as f64 / *out_h as f64).floor() as usize)
                                            .min(h - 1)
                                    } else {
                                        (oy * h / *out_h).min(h - 1)
                                    };
                                    for ox in 0..*out_w {
                                        let sx = if *half_pixel {
                                            (((ox as f64 + 0.5) * w as f64 / *out_w as f64).floor() as usize)
                                                .min(w - 1)
                                        } else {
                                            (ox * w / *out_w).min(w - 1)
                                        };
                                        out[ob + oy * out_w + ox] = x.data[ib + sy * w + sx];
                                    }
                                }
                            }
                        }
                        out
                    }
                    CpuOp::ResizeBilinear { out_h, out_w, half_pixel } => {
                        let x = tget!(0);
                        let (n, c, h, w) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
                        cpu_kernels::resize_bilinear(
                            &x.data, n, c, h, w, *out_h, *out_w, *half_pixel,
                        )
                    }
                    CpuOp::ConvTranspose {
                        weight,
                        bias,
                        groups,
                        kh,
                        kw,
                        stride_h,
                        stride_w,
                        pad_top,
                        pad_left,
                        out_h,
                        out_w,
                    } => {
                        let x = tget!(0);
                        let use_npu = x.dims.len() == 4
                            && x.dims[0] == 1
                            && generic_guard
                                .as_ref()
                                .and_then(|p| p.cvts.get(layer_idx))
                                .and_then(|c| c.as_ref())
                                .map(|c| {
                                    x.dims[1] == c.model.shape.in_c
                                        && x.dims[2] == c.in_h
                                        && x.dims[3] == c.in_w
                                })
                                .unwrap_or(false);
                        if use_npu {
                            let cvt = generic_guard
                                .as_mut()
                                .and_then(|p| p.cvts.get_mut(layer_idx))
                                .and_then(|c| c.as_mut())
                                .unwrap();
                            cvt.model
                                .fill_from_nchw_f32(&x.data, cvt.in_h, cvt.in_w, None)?;
                            cvt.model.submit_with_sync(dev, true)?;
                            cvt.model.read_out_f32_shuffle2x2(cvt.out_c)
                        } else {
                            cpu_kernels::conv_transpose_f32(
                                &x.data,
                                &x.dims,
                                weight,
                                bias.as_deref(),
                                *groups,
                                *kh,
                                *kw,
                                *stride_h,
                                *stride_w,
                                *pad_top,
                                *pad_left,
                                *out_h,
                                *out_w,
                                &out_dims,
                            )
                        }
                    }
                    CpuOp::MaxEl => {
                        let a = tget!(0);
                        let b = tget!(1);
                        cpu_kernels::binary_broadcast(
                            BinOp::Max,
                            &a.data,
                            &a.dims,
                            &b.data,
                            &b.dims,
                        )?
                    }
                    CpuOp::Square => {
                        let x = tget!(0);
                        cpu_kernels::square_slice(&x.data)
                    }
                    CpuOp::Pow | CpuOp::Div | CpuOp::IntDiv => {
                        let a = tget!(0);
                        let b = tget!(1);
                        if matches!(kind, CpuOp::Div) {
                            return Ok(cpu_kernels::binary_broadcast(
                                BinOp::Div,
                                &a.data,
                                &a.dims,
                                &b.data,
                                &b.dims,
                            )?);
                        }
                        let pow = matches!(kind, CpuOp::Pow);
                        let idiv = matches!(kind, CpuOp::IntDiv);
                        let div = |x: f32, y: f32| {
                            if pow {
                                x.powf(y)
                            } else if idiv {
                                // ONNX Div on integer tensors truncates toward zero.
                                (x / y).trunc()
                            } else {
                                x / y
                            }
                        };
                        if b.data.len() == 1 {
                            let bv = b.data[0];
                            a.data.iter().map(|&x| div(x, bv)).collect()
                        } else if a.data.len() == b.data.len() {
                            a.data
                                .iter()
                                .zip(b.data.iter())
                                .map(|(&x, &y)| div(x, y))
                                .collect()
                        } else {
                            // Right-aligned broadcast over out_dims.
                            let (od, ast, bst) = broadcast_dims(&a.dims, &b.dims)?;
                            let total: usize = od.iter().product();
                            let mut out = vec![0f32; total];
                            for idx in 0..total {
                                let mut rem = idx;
                                let mut ai = 0usize;
                                let mut bi = 0usize;
                                for d in (0..od.len()).rev() {
                                    let c = rem % od[d];
                                    rem /= od[d];
                                    ai += c * ast[d];
                                    bi += c * bst[d];
                                }
                                out[idx] = div(a.data[ai], b.data[bi]);
                            }
                            out
                        }
                    }
                    CpuOp::Log => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| v.ln()).collect()
                    }
                    CpuOp::Expand { out_dims } => {
                        let x = tget!(0);
                        let st = broadcast_strides_of(&x.dims, &out_dims);
                        let total: usize = out_dims.iter().product();
                        let mut out = Vec::with_capacity(total);
                        for idx in 0..total {
                            out.push(x.data[broadcast_offset(idx, &out_dims, &st)]);
                        }
                        out
                    }
                    CpuOp::Equal => {
                        let a = tget!(0);
                        let b = tget!(1);
                        let ast = broadcast_strides_of(&a.dims, &out_dims);
                        let bst = broadcast_strides_of(&b.dims, &out_dims);
                        let total: usize = out_dims.iter().product();
                        let mut out = Vec::with_capacity(total);
                        for idx in 0..total {
                            let av = a.data[broadcast_offset(idx, &out_dims, &ast)];
                            let bv = b.data[broadcast_offset(idx, &out_dims, &bst)];
                            out.push(if av == bv { 1.0 } else { 0.0 });
                        }
                        out
                    }
                    CpuOp::Not => {
                        let a = tget!(0);
                        a.data.iter().map(|&v| if v == 0.0 { 1.0 } else { 0.0 }).collect()
                    }
                    CpuOp::Where => {
                        let c = tget!(0);
                        let a = tget!(1);
                        let b = tget!(2);
                        let cst = broadcast_strides_of(&c.dims, &out_dims);
                        let ast = broadcast_strides_of(&a.dims, &out_dims);
                        let bst = broadcast_strides_of(&b.dims, &out_dims);
                        let total: usize = out_dims.iter().product();
                        let mut out = Vec::with_capacity(total);
                        for idx in 0..total {
                            let cv = c.data[broadcast_offset(idx, &out_dims, &cst)];
                            let av = a.data[broadcast_offset(idx, &out_dims, &ast)];
                            let bv = b.data[broadcast_offset(idx, &out_dims, &bst)];
                            out.push(if cv != 0.0 { av } else { bv });
                        }
                        out
                    }
                    CpuOp::OneHot { depth, axis, off, on } => {
                        let x = tget!(0);
                        let total: usize = out_dims.iter().product();
                        let mut out = vec![*off; total];
                        let inner_stride: usize = out_dims[*axis + 1..].iter().product();
                        let axis_stride = inner_stride * *depth;
                        let outer: usize = x.data.len();
                        for i in 0..outer {
                            let before = (i / inner_stride) * axis_stride;
                            let after = i % inner_stride;
                            let mut idx = x.data[i].round() as i64;
                            if idx < 0 {
                                idx += *depth as i64;
                            }
                            if idx >= 0 && (idx as usize) < *depth {
                                out[before + idx as usize * inner_stride + after] = *on;
                            }
                        }
                        out
                    }
                    CpuOp::FillConst { value } => {
                        let total: usize = out_dims.iter().product();
                        vec![*value; total]
                    }
                    CpuOp::Tile { repeats } => {
                        let x = tget!(0);
                        if repeats.iter().all(|&r| r == 1) {
                            return Ok(x.data.clone());
                        }
                        let rank = out_dims.len();
                        let mut src_st = vec![1usize; rank];
                        for i in (0..rank.saturating_sub(1)).rev() {
                            src_st[i] = src_st[i + 1] * x.dims[i + 1];
                        }
                        let total: usize = out_dims.iter().product();
                        let mut out = Vec::with_capacity(total);
                        for idx in 0..total {
                            let mut rem = idx;
                            let mut off = 0usize;
                            for d in (0..rank).rev() {
                                let c = rem % out_dims[d];
                                rem /= out_dims[d];
                                off += (c % x.dims[d].max(1)) * src_st[d];
                            }
                            out.push(x.data[off]);
                        }
                        let _ = repeats;
                        out
                    }
                    CpuOp::Floor => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| v.floor()).collect()
                    }
                    CpuOp::HardSwishAffine {
                        mul_in,
                        add_in,
                        shift,
                        lo,
                        hi,
                        div,
                        mul_out,
                        add_out,
                    } => {
                        let x = tget!(0);
                        cpu_kernels::hardswish_affine(
                            &x.data, *mul_in, *add_in, *shift, *lo, *hi, *div, *mul_out,
                            *add_out,
                        )
                    }
                    CpuOp::Reciprocal => {
                        let x = tget!(0);
                        x.data.iter().map(|&v| 1.0 / v).collect()
                    }
                    CpuOp::AvgPool { kh, kw, sh, sw, pads } => {
                        let x = tget!(0);
                        let (c, h, w) = (x.dims[1], x.dims[2], x.dims[3]);
                        let od = &out_dims;
                        let (oh, ow) = (od[2], od[3]);
                        cpu_kernels::avgpool_f32(
                            &x.data, c, h, w, oh, ow, *kh, *kw, *sh, *sw, pads[0], pads[1],
                        )
                    }
                    CpuOp::Transpose { perm } => {
                        let x = tget!(0);
                        let rank = x.dims.len();
                        let total: usize = x.dims.iter().product();
                        if perm.iter().enumerate().all(|(i, &p)| i == p) {
                            return Ok(x.data.clone());
                        }
                        // Moving only singleton dims (or preserving the order of
                        // all non-singleton dims) leaves the flat data unchanged.
                        let non_single: Vec<usize> = (0..rank)
                            .filter(|&i| x.dims[i] != 1)
                            .collect();
                        let out_strides_ok = {
                            let mut j = 0usize;
                            let mut ok = true;
                            for &p in perm {
                                if x.dims[p] != 1 {
                                    if j >= non_single.len() || non_single[j] != p {
                                        ok = false;
                                        break;
                                    }
                                    j += 1;
                                }
                            }
                            ok && j == non_single.len()
                        };
                        if out_strides_ok {
                            return Ok(x.data.clone());
                        }
                        if rank == 3 && (perm == &[1, 2, 0] || perm == &[2, 0, 1]) {
                            let mut out = vec![0f32; total];
                            if perm == &[2, 0, 1] {
                                let r = x.dims[0] * x.dims[1];
                                let c = x.dims[2];
                                cpu_kernels::transpose_2d_tiled(&x.data, &mut out, r, c);
                            } else {
                                let (d0, d1, d2) = (x.dims[0], x.dims[1], x.dims[2]);
                                // input [d0][d1][d2] -> out [d1][d2][d0]
                                for j in 0..d1 {
                                    for k in 0..d2 {
                                        let ob = (j * d2 + k) * d0;
                                        for i in 0..d0 {
                                            out[ob + i] = x.data[(i * d1 + j) * d2 + k];
                                        }
                                    }
                                }
                            }
                            return Ok(out);
                        }
                        if rank == 4 && perm == &[0, 2, 1, 3] {
                            let (d0, d1, d2, d3) =
                                (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
                            let mut out = vec![0f32; total];
                            const IBLK: usize = 32;
                            for o in 0..d0 {
                                let base = o * d1 * d2 * d3;
                                let mut i0 = 0usize;
                                while i0 < d1 {
                                    let imax = (i0 + IBLK).min(d1);
                                    for j in 0..d2 {
                                        for i in i0..imax {
                                            let sb = base + (i * d2 + j) * d3;
                                            let db = base + (j * d1 + i) * d3;
                                            out[db..db + d3]
                                                .copy_from_slice(&x.data[sb..sb + d3]);
                                        }
                                    }
                                    i0 = imax;
                                }
                            }
                            return Ok(out);
                        }
                        if rank == 4 && perm == &[0, 3, 2, 1] {
                            let (n, c, h, w) =
                                (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
                            let mut out = vec![0f32; total];
                            cpu_kernels::transpose_nchw_to_whc(
                                &x.data, &mut out, n, c, h, w,
                            );
                            return Ok(out);
                        }
                        if rank == 4 && perm == &[0, 2, 3, 1] {
                            let (d0, d1, d2, d3) =
                                (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
                            let mut out = vec![0f32; total];
                            let cols = d2 * d3;
                            for o in 0..d0 {
                                let sb = o * d1 * cols;
                                let db = o * cols * d1;
                                cpu_kernels::transpose_2d_tiled(
                                    &x.data[sb..sb + d1 * cols],
                                    &mut out[db..db + cols * d1],
                                    d1,
                                    cols,
                                );
                            }
                            return Ok(out);
                        }
                        if rank == 3 && perm[0] == 1 && perm[1] == 0 && perm[2] == 2 {
                            let d0 = x.dims[0];
                            let d1 = x.dims[1];
                            let d2 = x.dims[2];
                            let mut out = vec![0f32; total];
                            for i in 0..d0 {
                                for j in 0..d1 {
                                    let sb = (i * d1 + j) * d2;
                                    let db = (j * d0 + i) * d2;
                                    out[db..db + d2]
                                        .copy_from_slice(&x.data[sb..sb + d2]);
                                }
                            }
                            return Ok(out);
                        }
                        if rank >= 2
                            && perm[..rank - 2].iter().enumerate().all(|(i, &p)| i == p)
                            && perm[rank - 2] == rank - 1
                            && perm[rank - 1] == rank - 2
                        {
                            let outer: usize = x.dims[..rank - 2].iter().product();
                            let r = x.dims[rank - 2];
                            let c = x.dims[rank - 1];
                            if r == 1 || c == 1 {
                                return Ok(x.data.clone());
                            }
                            let mut out = vec![0f32; total];
                            for o in 0..outer {
                                let ib = o * r * c;
                                let ob = o * c * r;
                                cpu_kernels::transpose_2d_tiled(
                                    &x.data[ib..ib + r * c],
                                    &mut out[ob..ob + c * r],
                                    r,
                                    c,
                                );
                            }
                            return Ok(out);
                        }
                        let mut out = vec![0f32; total];
                        let mut in_st = vec![1usize; rank];
                        for i in (0..rank.saturating_sub(1)).rev() {
                            in_st[i] = in_st[i + 1] * x.dims[i + 1];
                        }
                        let step: Vec<usize> = (0..rank).map(|d| in_st[perm[d]]).collect();
                        let mut cnt = vec![0usize; rank];
                        let mut src = 0usize;
                        for dst in 0..total {
                            out[dst] = x.data[src];
                            for d in (0..rank).rev() {
                                cnt[d] += 1;
                                src += step[d];
                                if cnt[d] < out_dims[d] {
                                    break;
                                }
                                cnt[d] = 0;
                                src -= out_dims[d] * step[d];
                            }
                        }
                        out
                    }
                    CpuOp::ReduceMean { axes, keepdims }
                    | CpuOp::ReduceSum { axes, keepdims }
                    | CpuOp::ReduceMax { axes, keepdims }
                    | CpuOp::ReduceL2 { axes, keepdims } => {
                        let x = tget!(0);
                        let mean = matches!(kind, CpuOp::ReduceMean { .. });
                        let is_max = matches!(kind, CpuOp::ReduceMax { .. });
                        let is_l2 = matches!(kind, CpuOp::ReduceL2 { .. });
                        let mut axes_norm = axes.clone();
                        axes_norm.sort();
                        if axes_norm.len() == 1
                            && axes_norm[0] == 1
                            && *keepdims
                            && x.dims.len() >= 2
                            && x.dims[0] == 1
                            && !is_l2
                        {
                            let n = x.dims[1];
                            let inner: usize = x.dims[2..].iter().product();
                            let mut out = vec![
                                if is_max { f32::NEG_INFINITY } else { 0.0 };
                                inner
                            ];
                            #[cfg(target_arch = "aarch64")]
                            unsafe {
                                use std::arch::aarch64::*;
                                let mut p = 0usize;
                                while p + 4 <= inner {
                                    let mut acc = if is_max {
                                        vdupq_n_f32(f32::NEG_INFINITY)
                                    } else {
                                        vdupq_n_f32(0.0)
                                    };
                                    for j in 0..n {
                                        let v = vld1q_f32(
                                            x.data.as_ptr().add(j * inner + p),
                                        );
                                        acc = if is_max {
                                            vmaxq_f32(acc, v)
                                        } else {
                                            vaddq_f32(acc, v)
                                        };
                                    }
                                    if mean && n > 0 {
                                        acc = vmulq_f32(
                                            acc,
                                            vdupq_n_f32(1.0 / n as f32),
                                        );
                                    }
                                    vst1q_f32(out.as_mut_ptr().add(p), acc);
                                    p += 4;
                                }
                                while p < inner {
                                    let mut acc = if is_max {
                                        f32::NEG_INFINITY
                                    } else {
                                        0.0
                                    };
                                    for j in 0..n {
                                        let v = x.data[j * inner + p];
                                        acc = if is_max { acc.max(v) } else { acc + v };
                                    }
                                    if mean && n > 0 {
                                        acc /= n as f32;
                                    }
                                    out[p] = acc;
                                    p += 1;
                                }
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                for p in 0..inner {
                                    let mut acc = if is_max {
                                        f32::NEG_INFINITY
                                    } else {
                                        0.0
                                    };
                                    for j in 0..n {
                                        let v = x.data[j * inner + p];
                                        acc = if is_max { acc.max(v) } else { acc + v };
                                    }
                                    if mean && n > 0 {
                                        acc /= n as f32;
                                    }
                                    out[p] = acc;
                                }
                            }
                            return Ok(out);
                        }
                        if axes_norm.len() == 1 {
                            let a = axes_norm[0];
                            let outer: usize = x.dims[..a].iter().product();
                            let n = x.dims[a];
                            let inner: usize = x.dims[a + 1..].iter().product();
                            if inner == 1 {
                                let mode = if is_max {
                                    2
                                } else if is_l2 {
                                    3
                                } else if mean {
                                    0
                                } else {
                                    1
                                };
                                return Ok(cpu_kernels::reduce_last(&x.data, outer, n, mode));
                            }
                        }
                        if !*keepdims
                            && axes_norm.len() == x.dims.len()
                            && axes_norm.iter().enumerate().all(|(i, &a)| i == a)
                        {
                            let mode = if is_max {
                                2
                            } else if is_l2 {
                                3
                            } else if mean {
                                0
                            } else {
                                1
                            };
                            return Ok(cpu_kernels::reduce_last(
                                &x.data,
                                1,
                                x.data.len(),
                                mode,
                            ));
                        }
                        let mut cur = if is_l2 {
                            x.data.iter().map(|&v| v * v).collect()
                        } else {
                            x.data.clone()
                        };
                        let mut cur_dims = x.dims.clone();
                        let mut axes = axes.clone();
                        axes.sort();
                        for (step, &a) in axes.iter().enumerate() {
                            // keepdims reinserts a unit axis, so later axes keep
                            // their original indices; without keepdims the
                            // already-reduced axes shift later ones down.
                            let a = if *keepdims { a } else { a - step };
                            let outer: usize = cur_dims[..a].iter().product();
                            let n: usize = cur_dims[a];
                            let inner: usize = cur_dims[a + 1..].iter().product();
                            let mut out = vec![0f32; outer * inner];
                            for o in 0..outer {
                                for i in 0..inner {
                                    let base = o * n * inner + i;
                                    if is_max {
                                        let mut m = f32::NEG_INFINITY;
                                        for j in 0..n {
                                            m = m.max(cur[base + j * inner]);
                                        }
                                        out[o * inner + i] = m;
                                    } else {
                                        let mut sum = 0f32;
                                        for j in 0..n {
                                            sum += cur[base + j * inner];
                                        }
                                        out[o * inner + i] = if mean { sum / n as f32 } else { sum };
                                    }
                                }
                            }
                            cur = out;
                            cur_dims.remove(a);
                            if *keepdims {
                                cur_dims.insert(a, 1);
                            }
                        }
                        if is_l2 {
                            for v in cur.iter_mut() {
                                *v = v.sqrt();
                            }
                        }
                        cur
                    }
                    CpuOp::MatMulW { b, k, n, bias } => {
                        let a = tget!(0);
                        let ad = &a.dims;
                        let rank = ad.len();
                        let m = ad[rank - 2];
                        let kk = *k;
                        let nn = *n;
                        let batch: usize = ad[..rank - 2].iter().product();
                        assert_eq!(kk, ad[rank - 1]);
                        let total_m = batch * m;
                        let mut out = vec![0f32; total_m * nn];
                        cpu_kernels::matmul_f32_add(
                            &a.data[..total_m * kk],
                            &b[..kk * nn],
                            &mut out[..total_m * nn],
                            total_m,
                            kk,
                            nn,
                        );
                        if let Some(bs) = bias {
                            for r in 0..total_m {
                                let row = &mut out[r * nn..(r + 1) * nn];
                                for (o, &bv) in row.iter_mut().zip(bs.iter()) {
                                    *o += bv;
                                }
                            }
                        }
                        out
                    }
                    CpuOp::MatMul => {
                        let a = tget!(0);
                        let b = tget!(1);
                        let ad = a.dims.clone();
                        let bd = b.dims.clone();
                        let ra = ad.len();
                        let rb = bd.len();
                        let m = ad[ra - 2];
                        let k = ad[ra - 1];
                        let n = bd[rb - 1];
                        let abatch = ad[..ra - 2].to_vec();
                        let bbatch = bd[..rb - 2].to_vec();
                        let brank = abatch.len().max(bbatch.len());
                        let mut ab = vec![1usize; brank];
                        let mut bb = vec![1usize; brank];
                        ab[brank - abatch.len()..].copy_from_slice(&abatch);
                        bb[brank - bbatch.len()..].copy_from_slice(&bbatch);
                        let mut out_batch = vec![1usize; brank];
                        for i in 0..brank {
                            out_batch[i] = ab[i].max(bb[i]);
                        }
                        let batch: usize = out_batch.iter().product();
                        if rb == 2 {
                            let total_m = batch * m;
                            let mut out = vec![0f32; total_m * n];
                            cpu_kernels::matmul_f32_add(
                                &a.data[..total_m * k],
                                &b.data[..k * n],
                                &mut out[..total_m * n],
                                total_m,
                                k,
                                n,
                            );
                            out
                        } else if batch == 1 {
                            let mut out = vec![0f32; m * n];
                            cpu_kernels::matmul_f32_add(
                                &a.data[..m * k],
                                &b.data[..k * n],
                                &mut out,
                                m,
                                k,
                                n,
                            );
                            out
                        } else if ab == bb && ab == out_batch {
                            let mut out = vec![0f32; batch * m * n];
                            for bi in 0..batch {
                                let abase = bi * m * k;
                                let bbase = bi * k * n;
                                let obase = bi * m * n;
                                cpu_kernels::matmul_f32_add(
                                    &a.data[abase..abase + m * k],
                                    &b.data[bbase..bbase + k * n],
                                    &mut out[obase..obase + m * n],
                                    m,
                                    k,
                                    n,
                                );
                            }
                            out
                        } else {
                            let mut a_str = vec![0usize; brank];
                            let mut b_str = vec![0usize; brank];
                            let mut sa = 1usize;
                            let mut sb = 1usize;
                            for i in (0..brank).rev() {
                                a_str[i] = if ab[i] == 1 { 0 } else { sa };
                                b_str[i] = if bb[i] == 1 { 0 } else { sb };
                                sa *= ab[i];
                                sb *= bb[i];
                            }
                            let mut out = vec![0f32; batch * m * n];
                            let mut cnt = vec![0usize; brank];
                            for bi in 0..batch {
                                let mut aoff = 0usize;
                                let mut boff = 0usize;
                                for d in 0..brank {
                                    aoff += cnt[d] * a_str[d];
                                    boff += cnt[d] * b_str[d];
                                }
                                let abase = aoff * m * k;
                                let bbase = boff * k * n;
                                let obase = bi * m * n;
                                cpu_kernels::matmul_f32_add(
                                    &a.data[abase..abase + m * k],
                                    &b.data[bbase..bbase + k * n],
                                    &mut out[obase..obase + m * n],
                                    m,
                                    k,
                                    n,
                                );
                                for d in (0..brank).rev() {
                                    cnt[d] += 1;
                                    if cnt[d] < out_batch[d] {
                                        break;
                                    }
                                    cnt[d] = 0;
                                }
                            }
                            out
                        }
                    }
                    CpuOp::MatMulQ8 { bq, scales, k, n, bias, head_layout } => {
                        let a = tget!(0);
                        let m = a.data.len() / *k;
                        let merged = generic_guard
                            .as_ref()
                            .and_then(|p| p.merged_ref.get(layer_idx))
                            .copied()
                            .flatten();
                        if let Some(mr) = merged {
                            if mr.first {
                                let p = generic_guard.as_mut().unwrap();
                                let mut outs: Vec<Vec<f32>>;
                                let (part_layers, m_total);
                                {
                                    let g = &mut p.merged_mm[mr.group];
                                    if g.m != m || g.k != *k {
                                        return Err(io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            "merged npu matmul shape mismatch",
                                        ));
                                    }
                                    let gm = g.m;
                                    let gk = g.k;
                                    outs = g
                                        .parts
                                        .iter()
                                        .map(|pt| {
                                            let mut v = Vec::with_capacity(gm * pt.n);
                                            unsafe {
                                                v.set_len(gm * pt.n);
                                            }
                                            v
                                        })
                                        .collect();
                                    for tile in g.tiles.iter_mut() {
                                        tile.model.fill_from_rows_f32(
                                            &a.data, gm, gk, tile.row0, tile.rows,
                                        )?;
                                        tile.model.submit_with_sync(dev, true)?;
                                        for (pi, part) in g.parts.iter().enumerate() {
                                            if let Some((hh, dd)) = part.head_layout {
                                                tile.model.read_out_head_layout_f32_into(
                                                    &mut outs[pi],
                                                    gm,
                                                    tile.row0,
                                                    part.col_offset,
                                                    part.n,
                                                    hh,
                                                    dd,
                                                )?;
                                            } else {
                                                tile.model.read_out_col_slice_f32_into(
                                                    &mut outs[pi],
                                                    part.n,
                                                    tile.row0,
                                                    0,
                                                    part.col_offset,
                                                    part.n,
                                                )?;
                                            }
                                        }
                                    }
                                    part_layers =
                                        g.parts.iter().map(|pt| pt.layer).collect::<Vec<_>>();
                                    m_total = gm;
                                }
                                let _ = m_total;
                                for (li, data) in part_layers.into_iter().zip(outs) {
                                    p.merged_results[li] = Some(data);
                                }
                                p.merged_results[layer_idx].take().ok_or_else(|| {
                                    io::Error::new(
                                        io::ErrorKind::InvalidData,
                                        "missing merged npu matmul result",
                                    )
                                })?
                            } else {
                                generic_guard
                                    .as_mut()
                                    .unwrap()
                                    .merged_results[layer_idx]
                                    .take()
                                    .ok_or_else(|| {
                                        io::Error::new(
                                            io::ErrorKind::InvalidData,
                                            "missing merged npu matmul result",
                                        )
                                    })?
                            }
                        } else {
                            let use_npu = generic_guard
                                .as_ref()
                                .and_then(|p| p.npu_mm.get(layer_idx))
                                .and_then(|m| m.as_ref())
                                .map(|mm| mm.m == m && mm.k == *k && mm.n == *n)
                                .unwrap_or(false);
                            if use_npu {
                                let mm = generic_guard
                                    .as_mut()
                                    .and_then(|p| p.npu_mm.get_mut(layer_idx))
                                    .and_then(|m| m.as_mut())
                                    .unwrap();
                                let mut out = vec![0f32; mm.m * mm.n];
                                let direct_head = mm
                                    .tiles
                                    .first()
                                    .map(|t| {
                                        mm.tiles.len() == 1
                                            && t.col0 == 0
                                            && t.model.out_c == mm.n
                                    })
                                    .unwrap_or(false);
                                for tile in mm.tiles.iter_mut() {
                                    tile.model.fill_from_rows_f32(
                                        &a.data, mm.m, mm.k, tile.row0, tile.rows,
                                    )?;
                                    tile.model.submit_with_sync(dev, true)?;
                                    if let Some((hh, dd)) = mm.head_layout {
                                        if direct_head {
                                            tile.model.read_out_head_layout_f32_into(
                                                &mut out,
                                                mm.m,
                                                tile.row0,
                                                tile.col0,
                                                mm.n,
                                                hh,
                                                dd,
                                            )?;
                                        } else {
                                            tile.model.read_out_rows_f32_into(
                                                &mut out[tile.row0 * mm.n..],
                                                mm.n,
                                                tile.col0,
                                            )?;
                                        }
                                    } else {
                                        tile.model.read_out_rows_f32_into(
                                            &mut out[tile.row0 * mm.n..],
                                            mm.n,
                                            tile.col0,
                                        )?;
                                    }
                                }
                                if let Some((hh, dd)) = mm.head_layout {
                                    if !direct_head {
                                        let mut perm = Vec::with_capacity(mm.m * mm.n);
                                        unsafe {
                                            perm.set_len(mm.m * mm.n);
                                        }
                                        for hh_i in 0..hh {
                                            for row in 0..mm.m {
                                                let src = &out[row * mm.n + hh_i * dd..];
                                                let dst = &mut perm[(hh_i * mm.m + row) * dd
                                                    ..(hh_i * mm.m + row + 1) * dd];
                                                dst.copy_from_slice(&src[..dd]);
                                            }
                                        }
                                        out = perm;
                                    }
                                }
                                out
                            } else {
                                let b = bias.as_deref().unwrap_or(&[]);
                                let mut out =
                                    cpu_kernels::matmul_q8(&a.data, m, bq, scales, *k, *n, b);
                                if let Some((hh, dd)) = *head_layout {
                                    let mut perm = Vec::with_capacity(m * *n);
                                    unsafe {
                                        perm.set_len(m * *n);
                                    }
                                    for hh_i in 0..hh {
                                        for row in 0..m {
                                            let src = &out[row * *n + hh_i * dd..];
                                            let dst = &mut perm
                                                [(hh_i * m + row) * dd..(hh_i * m + row + 1) * dd];
                                            dst.copy_from_slice(&src[..dd]);
                                        }
                                    }
                                    out = perm;
                                }
                                out
                            }
                        }
                    }
                    CpuOp::MatMulConstLeft { a, m, k, n } => {
                        let x = tget!(0);
                        if x.data.len() != *k * *n {
                            return Err(err("MatMulConstLeft input size mismatch"));
                        }
                        let use_npu = generic_guard
                            .as_ref()
                            .and_then(|p| p.npu_mm_left.get(layer_idx))
                            .and_then(|mm| mm.as_ref())
                            .map(|mm| mm.rows == *n && mm.k == *k && mm.out_rows == *m)
                            .unwrap_or(false);
                        if use_npu {
                            let mm = generic_guard
                                .as_mut()
                                .and_then(|p| p.npu_mm_left.get_mut(layer_idx))
                                .and_then(|mm| mm.as_mut())
                                .unwrap();
                            let mut bt = vec![0f32; *n * *k];
                            cpu_kernels::transpose_2d_tiled(&x.data, &mut bt, *k, *n);
                            let mut out_t = vec![0f32; *n * *m];
                            for tile in mm.tiles.iter_mut() {
                                tile.model.fill_from_rows_f32(
                                    &bt, *n, *k, tile.row0, tile.rows,
                                )?;
                                tile.model.submit_with_sync(dev, true)?;
                                tile.model.read_out_rows_f32_into(
                                    &mut out_t[tile.row0 * *m..],
                                    *m,
                                    tile.col0,
                                )?;
                            }
                            let mut out = vec![0f32; *m * *n];
                            cpu_kernels::transpose_2d_tiled(&out_t, &mut out, *n, *m);
                            out
                        } else {
                            let mut out = vec![0f32; *m * *n];
                            cpu_kernels::matmul_f32_add(
                                &a[..*m * *k],
                                &x.data[..*k * *n],
                                &mut out,
                                *m,
                                *k,
                                *n,
                            );
                            out
                        }
                    }
                    CpuOp::Attention { heads, head_dim, scale, head_major } => {
                        let q = tget!(0);
                        let k = tget!(1);
                        let v = tget!(2);
                        let hidden = *heads * *head_dim;
                        if q.dims.len() != 3
                            || k.dims.len() != 3
                            || v.dims.len() != 3
                            || q.dims[2] != hidden
                            || k.dims[2] != hidden
                            || v.dims[2] != hidden
                            || k.dims[0] != q.dims[0]
                            || v.dims[0] != q.dims[0]
                            || v.dims[1] != k.dims[1]
                        {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "attention: bad input shapes",
                            ));
                        }
                        let batch = q.dims[0];
                        let sq = q.dims[1];
                        let sk = k.dims[1];
                        let total = batch * sq * hidden;
                        let mut out: Vec<f32> = Vec::with_capacity(total);
                        unsafe {
                            out.set_len(total);
                        }
                        if *head_major && batch != 1 {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "attention: head-major layout requires batch 1",
                            ));
                        }
                        cpu_kernels::attention_f32(
                            &q.data, &k.data, &v.data, &mut out, batch, sq, sk, *heads,
                            *head_dim, *scale, *head_major,
                        );
                        out
                    }
                    CpuOp::MatMulBiasW { b, k, n, bias, alpha, beta } => {
                        let a = tget!(0);
                        let m = a.data.len() / *k;
                        let mut out = vec![0f32; m * *n];
                        cpu_kernels::matmul_f32_add(
                            &a.data[..m * *k],
                            &b[..*k * *n],
                            &mut out[..m * *n],
                            m,
                            *k,
                            *n,
                        );
                        for i in 0..m {
                            let orow = &mut out[i * *n..(i + 1) * *n];
                            for j in 0..*n {
                                let mut v = orow[j] * *alpha;
                                if let Some(bs) = bias {
                                    let bv = if bs.len() == 1 {
                                        bs[0]
                                    } else {
                                        bs.get(j).copied().unwrap_or(0.0)
                                    };
                                    v += *beta * bv;
                                }
                                orow[j] = v;
                            }
                        }
                        out
                    }
                },
                LayerOp::Reshape { dims: _ } => {
                    let can_move = generic_guard
                        .as_ref()
                        .map(|p| p.move_inputs.contains(&layer.inputs[0]))
                        .unwrap_or(false);
                    if can_move {
                        if let Some(t) = slots[in_slots[0]].take() {
                            t.data
                        } else {
                            return Err(err("missing input"));
                        }
                    } else {
                        let x = tget!(0);
                        x.data.clone()
                    }
                }
            })})()
            .map_err(|e| {
                io::Error::new(
                    e.kind(),
                    format!("layer {} ({} {}): {e}", layer_idx, layer.output, self.shapes.get(&layer.output).map(|d| format!("{d:?}")).unwrap_or_default()),
                )
            })?;
            let tensor = Tensor {
                dims: out_dims,
                data,
            };
            observe(layer_idx, layer, &tensor);
            slots[out_slot] = Some(tensor);
            for &slot in in_slots {
                if uses[slot] > 0 {
                    uses[slot] -= 1;
                }
                if uses[slot] == 0 && !keep[slot] && slot != out_slot && slots[slot].is_some() {
                    slots[slot] = None;
                }
            }
            if uses[out_slot] == 0 && !keep[out_slot] {
                slots[out_slot] = None;
            }
            layer_idx += 1;
        }
        let mut outs = Vec::with_capacity(self.outputs.len());
        for (i, (name, _dims)) in self.outputs.iter().enumerate() {
            let slot = self.layout.output_slots[i];
            let t = slots[slot]
                .take()
                .ok_or_else(|| err(format!("output {name} was never produced")))?;
            outs.push(t);
        }
        Ok(outs)
    }
}
