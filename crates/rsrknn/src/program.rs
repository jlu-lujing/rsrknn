//! ONNX graph compiler and runtime: turns an ONNX `Model` into a list of NPU
//! layers (fp16 activations, fp32 accumulation between NPU ops) and runs it.

use std::collections::HashMap;
use std::io;

use crate::device::Device;
use crate::half::{from_f32, to_f32};
use crate::onnx::{Attr, Model, Tensor as OnnxTensor, ValueInfo};
use crate::ops::conv::{conv2d_f16, Conv2dShape};
use crate::ops::eltwise::EltwiseOp;
use crate::ops::pool::{pool_f16, PoolMethod};
use crate::ops::gemm::gemm_f16;
use crate::ops::pool::PoolShape;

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
#[derive(Debug, Clone)]
pub enum CpuOp {
    Sigmoid,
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
    Identity,
    Pad { pads: [usize; 4] },
    ResizeNearest { fy: usize, fx: usize },
    Transpose { perm: Vec<usize> },
    ReduceMean { axes: Vec<usize>, keepdims: bool },
    ReduceSum { axes: Vec<usize>, keepdims: bool },
    MatMul,
    MatMulW { b: Vec<f32>, k: usize, n: usize },
    Pow,
    Div,
    Log,
    ReduceMax { axes: Vec<usize>, keepdims: bool },
    AvgPool {
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        pads: [usize; 4],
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
    pub fast: std::sync::Mutex<crate::fast::FastCache>,
}

fn err(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

#[derive(Debug, Clone)]
struct ConstVal {
    dims: Vec<usize>,
    vals: Vec<i64>,
}

struct Compiler<'a> {
    graph: &'a crate::onnx::Graph,
    shapes: HashMap<String, Vec<usize>>,
    consts: HashMap<String, ConstVal>,
    layers: Vec<Layer>,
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
            s *= target[i];
        }
        st
    };
    let a_st = strides(&ad, &out);
    let b_st = strides(&bd, &out);
    Ok((out, a_st, b_st))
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
            return Ok(ConstVal {
                dims: t.dims.clone(),
                vals: t.as_i64().map_err(err)?,
            });
        }
        Err(err(format!("{name} is not a constant")))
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
                let data = self.const_val(&node.inputs[0])?;
                let idx = self.const_val(&node.inputs[1])?;
                let axis = node.attr_int("axis").unwrap_or(0) as usize;
                let mut out = Vec::new();
                for &i in &idx.vals {
                    let i = if i < 0 { data.dims[axis] as i64 + i } else { i } as usize;
                    out.push(data.vals[i]);
                }
                let mut dims = data.dims.clone();
                dims[axis] = 1;
                if idx.dims.is_empty() {
                    dims.remove(axis);
                }
                self.consts.insert(
                    out0.clone(),
                    ConstVal {
                        dims: dims.clone(),
                        vals: out,
                    },
                );
                self.shapes.insert(out0, dims);
            }
            "Unsqueeze" => {
                let data = self.const_val(&node.inputs[0])?;
                let axes: Vec<i64> = if let Some(a) = node.attr_ints("axes") {
                    a.to_vec()
                } else if node.inputs.len() > 1 {
                    self.const_val(&node.inputs[1])?.vals
                } else {
                    Vec::new()
                };
                let mut dims = data.dims.clone();
                let out_rank = dims.len() + axes.len();
                let mut sorted: Vec<usize> = axes
                    .iter()
                    .map(|&a| if a < 0 { (out_rank as i64 + a) as usize } else { a as usize })
                    .collect();
                sorted.sort_unstable();
                for a in sorted {
                    dims.insert(a.min(dims.len()), 1);
                }
                self.consts.insert(
                    out0.clone(),
                    ConstVal {
                        dims: dims.clone(),
                        vals: data.vals,
                    },
                );
                self.shapes.insert(out0, dims);
            }
            "Concat"
                if node
                    .inputs
                    .iter()
                    .all(|n| self.consts.contains_key(n) || self.graph.initializers.contains_key(n)) =>
            {
                let axis = node.attr_int("axis").unwrap_or(0) as usize;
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
                self.emit(
                    LayerOp::Reshape { dims: dims.clone() },
                    vec![node.inputs[0].clone()],
                    out0,
                    dims,
                );
            }
            "Conv" => {
                let xd = self.dims(&node.inputs[0])?;
                if xd.len() != 4 || xd[0] != 1 {
                    return Err(err(format!("Conv {}: bad input dims {:?}", node.name, xd)));
                }
                let in_c = xd[1];
                let in_h = xd[2];
                let in_w = xd[3];
                let w = self
                    .graph
                    .initializers
                    .get(&node.inputs[1])
                    .ok_or_else(|| err(format!("Conv {}: weight {} not initializer", node.name, node.inputs[1])))?
                    .clone();
                if w.dims.len() != 4 {
                    return Err(err(format!("Conv {}: bad weight dims {:?}", node.name, w.dims)));
                }
                let out_c = w.dims[0];
                let kh = w.dims[2];
                let kw = w.dims[3];
                let group = node.attr_int("group").unwrap_or(1) as usize;
                let pads: Vec<usize> = node
                    .attr_ints("pads")
                    .map(|p| p.iter().map(|&x| x as usize).collect())
                    .unwrap_or_else(|| vec![0, 0, 0, 0]);
                let strides: Vec<usize> = node
                    .attr_ints("strides")
                    .map(|p| p.iter().map(|&x| x as usize).collect())
                    .unwrap_or_else(|| vec![1, 1]);
                if node.attr_ints("dilations").map(|d| d != [1, 1]).unwrap_or(false) {
                    return Err(err(format!("Conv {}: dilations unsupported", node.name)));
                }
                if let Some(auto_pad) = node.attrs.get("auto_pad") {
                    if let Attr::Bytes(b) = auto_pad {
                        let s = String::from_utf8_lossy(b);
                        if s != "NOTSET" {
                            return Err(err(format!("Conv {}: auto_pad {s} unsupported", node.name)));
                        }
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
                let weight = f32_tensor_to_u16(&w)?;
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    let b = self
                        .graph
                        .initializers
                        .get(&node.inputs[2])
                        .ok_or_else(|| err(format!("Conv {}: bias not initializer", node.name)))?;
                    Some(b.as_f32().map_err(err)?)
                } else {
                    None
                };
                self.emit(
                    LayerOp::Conv { shape, weight, bias },
                    vec![node.inputs[0].clone()],
                    out0,
                    vec![1, out_c, out_h, out_w],
                );
            }
            "Cast" => {
                let d = self.dims(&node.inputs[0])?;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Identity },
                    vec![node.inputs[0].clone()],
                    out0,
                    d,
                );
            }
            "Pow" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let (od, _, _) = broadcast_dims(&da, &db)?;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Pow },
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    od,
                );
            }
            "Div" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                let (od, _, _) = broadcast_dims(&da, &db)?;
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Div },
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    od,
                );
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
                    min = scalar_f32(self.graph, &node.inputs[1])?;
                }
                if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    max = scalar_f32(self.graph, &node.inputs[2])?;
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
                if da != db {
                    return Err(err(format!(
                        "{} {}: broadcast {:?} vs {:?} unsupported",
                        node.op_type, node.name, da, db
                    )));
                }
                let op = match node.op_type.as_str() {
                    "Add" => EltwiseOp::Add,
                    "Sub" => EltwiseOp::Sub,
                    _ => EltwiseOp::Mul,
                };
                self.emit(
                    LayerOp::Eltwise { op },
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    da,
                );
            }
            "Max" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                if da != db {
                    return Err(err(format!(
                        "Max {}: broadcast {:?} vs {:?} unsupported",
                        node.name, da, db
                    )));
                }
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::MaxEl },
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    da,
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
            "Sigmoid" | "Sqrt" | "Exp" | "Abs" | "Neg" => {
                let d = self.dims(&node.inputs[0])?;
                let kind = match node.op_type.as_str() {
                    "Sigmoid" => CpuOp::Sigmoid,
                    "Sqrt" => CpuOp::Sqrt,
                    "Exp" => CpuOp::Exp,
                    "Abs" => CpuOp::Abs,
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
                self.emit(
                    LayerOp::MaxPool { shape },
                    vec![node.inputs[0].clone()],
                    out0,
                    vec![1, xd[1], shape.out_h, shape.out_w],
                );
            }
            "Concat" => {
                let axis = node.attr_int("axis").unwrap_or(0) as usize;
                let mut dims: Option<Vec<usize>> = None;
                for inp in &node.inputs {
                    let d = self.dims(inp)?;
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
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::Transpose { perm },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    out_dims,
                );
            }
            "ReduceMean" | "ReduceSum" | "ReduceMax" => {
                let d = self.dims(&node.inputs[0])?;
                let axes: Vec<usize> = match node.attr_ints("axes") {
                    Some(a) => a.iter().map(|&x| x as usize).collect(),
                    None if node.inputs.len() > 1 && !node.inputs[1].is_empty() => {
                        let c = self.const_val(&node.inputs[1])?;
                        c.vals
                            .iter()
                            .map(|&x| {
                                if x < 0 {
                                    (d.len() as i64 + x) as usize
                                } else {
                                    x as usize
                                }
                            })
                            .collect()
                    }
                    None => (0..d.len()).collect(),
                };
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
                let kind = match node.op_type.as_str() {
                    "ReduceMean" => CpuOp::ReduceMean { axes, keepdims },
                    "ReduceSum" => CpuOp::ReduceSum { axes, keepdims },
                    _ => CpuOp::ReduceMax { axes, keepdims },
                };
                self.emit(
                    LayerOp::Cpu { kind },
                    vec![node.inputs[0].clone()],
                    out0,
                    out_dims,
                );
            }
            "MatMul" => {
                let ad = self.dims(&node.inputs[0])?;
                let bd = self.dims(&node.inputs[1])?;
                if ad.len() == 2 && bd.len() == 2 && ad[0] == 1 && ad[1] == bd[0] {
                    let b = self
                        .graph
                        .initializers
                        .get(&node.inputs[1])
                        .ok_or_else(|| err(format!("MatMul {}: B not initializer", node.name)))?
                        .clone();
                    let bf = b.as_f32().map_err(err)?;
                    let k = ad[1];
                    let n = bd[1];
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
                } else if let Some(b) = self.graph.initializers.get(&node.inputs[1]) {
                    let bf = b.as_f32().map_err(err)?;
                    let last = ad.len() - 1;
                    let k = ad[last];
                    let n = bd[bd.len() - 1];
                    let mut out_dims = ad.clone();
                    out_dims[last] = n;
                    self.emit(
                        LayerOp::Cpu {
                            kind: CpuOp::MatMulW {
                                b: bf,
                                k,
                                n,
                            },
                        },
                        vec![node.inputs[0].clone()],
                        out0,
                        out_dims,
                    );
                } else {
                    let last = ad.len() - 1;
                    let n_cols = bd[bd.len() - 1];
                    let mut out_dims = ad.clone();
                    out_dims[last] = n_cols;
                    self.emit(
                        LayerOp::Cpu { kind: CpuOp::MatMul },
                        vec![node.inputs[0].clone(), node.inputs[1].clone()],
                        out0,
                        out_dims,
                    );
                }
            }
            "BatchNormalization" => {
                // Fold constant BatchNorm into the producing Conv.
                let x = &node.inputs[0];
                let eps = node.attr_float("epsilon").unwrap_or(1e-5);
                let get = |idx: usize| -> Option<Vec<f32>> {
                    if idx < node.inputs.len() && !node.inputs[idx].is_empty() {
                        self.graph
                            .initializers
                            .get(&node.inputs[idx])
                            .and_then(|t| t.as_f32().ok())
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
            "Pad" => {
                let d = self.dims(&node.inputs[0])?;
                let pads: Vec<i64> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                    self.const_val(&node.inputs[1])?.vals
                } else {
                    node.attr_ints("pads").map(|p| p.to_vec()).unwrap_or_default()
                };
                // 4D NCHW: pads = [n1,c1,h1,w1, n2,c2,h2,w2]
                let (pt, pl, pb, pr) = (
                    pads[2] as usize,
                    pads[3] as usize,
                    pads[6] as usize,
                    pads[7] as usize,
                );
                let mode = node
                    .attr_ints("mode")
                    .and_then(|m| m.first().copied())
                    .unwrap_or(0);
                if mode != 0 {
                    return Err(err(format!("Pad {}: mode != constant unsupported", node.name)));
                }
                let out_dims = vec![d[0], d[1], d[2] + pt + pb, d[3] + pl + pr];
                self.emit(
                    LayerOp::Cpu {
                        kind: CpuOp::Pad { pads: [pt, pl, pb, pr] },
                    },
                    vec![node.inputs[0].clone()],
                    out0,
                    out_dims,
                );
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
                // scales/sizes input
                let mut fy = 1usize;
                let mut fx = 1usize;
                // inputs: [X, roi, scales(f32), sizes(i64)]
                if node.inputs.len() > 3 && !node.inputs[3].is_empty() {
                    let sizes = self.const_val(&node.inputs[3])?.vals;
                    if sizes.len() == 4 {
                        fy = (sizes[2] as usize) / d[2];
                        fx = (sizes[3] as usize) / d[3];
                    }
                } else if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    let sc = self.const_val(&node.inputs[2])?.vals;
                    if sc.len() == 4 {
                        fy = sc[2].max(1) as usize;
                        fx = sc[3].max(1) as usize;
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
            "Flatten" => {
                let d = self.dims(&node.inputs[0])?;
                let axis = node.attr_int("axis").unwrap_or(1).clamp(0, d.len() as i64) as usize;
                let outer: usize = d[..axis].iter().product();
                let inner: usize = d[axis..].iter().product();
                let out_dims = vec![outer, inner];
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Identity },
                    vec![node.inputs[0].clone()],
                    out0,
                    out_dims,
                );
            }
            "Identity" | "Dropout" | "Squeeze" => {
                let d = self.dims(&node.inputs[0])?;
                let mut out_dims = d.clone();
                if node.op_type == "Squeeze" {
                    let axes: Vec<usize> = if node.inputs.len() > 1 && !node.inputs[1].is_empty() {
                        self.const_val(&node.inputs[1])?.vals.iter().map(|&x| x as usize).collect()
                    } else {
                        node.attr_ints("axes").map(|a| a.iter().map(|&x| x as usize).collect()).unwrap_or_default()
                    };
                    for a in axes {
                        out_dims[a] = 1;
                    }
                    out_dims.retain(|&x| x != 1 || d.contains(&1));
                }
                self.emit(
                    LayerOp::Cpu { kind: CpuOp::Identity },
                    vec![node.inputs[0].clone()],
                    out0,
                    out_dims,
                );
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
                    vec![1, d[1], 1, 1],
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
                        vec![1, d[1], 1, 1],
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
                let b = self
                    .graph
                    .initializers
                    .get(&node.inputs[1])
                    .ok_or_else(|| err(format!("Gemm {}: B not initializer", node.name)))?
                    .clone();
                let alpha = node.attr_float("alpha").unwrap_or(1.0);
                let beta = node.attr_float("beta").unwrap_or(1.0);
                let trans_a = node.attr_int("transA").unwrap_or(0);
                let trans_b = node.attr_int("transB").unwrap_or(0);
                if trans_a != 0 {
                    return Err(err(format!("Gemm {}: transA unsupported", node.name)));
                }
                if ad.len() != 2 || ad[0] != 1 {
                    return Err(err(format!("Gemm {}: bad A dims {:?}", node.name, ad)));
                }
                let k = ad[1];
                let bf = b.as_f32().map_err(err)?;
                let (n, weight_t) = if trans_b == 1 {
                    // B is [n, k]
                    let n = b.dims[0];
                    if b.dims[1] != k {
                        return Err(err(format!("Gemm {}: B {:?} vs k={}", node.name, b.dims, k)));
                    }
                    let mut wt = vec![0u16; k * n];
                    for o in 0..n {
                        for i in 0..k {
                            wt[i * n + o] = from_f32(bf[o * k + i]);
                        }
                    }
                    (n, wt)
                } else {
                    let n = b.dims[1];
                    if b.dims[0] != k {
                        return Err(err(format!("Gemm {}: B {:?} vs k={}", node.name, b.dims, k)));
                    }
                    let mut wt = vec![0u16; k * n];
                    for i in 0..k {
                        for o in 0..n {
                            wt[i * n + o] = from_f32(bf[i * n + o]);
                        }
                    }
                    (n, wt)
                };
                let bias = if node.inputs.len() > 2 && !node.inputs[2].is_empty() {
                    Some(scalar_f32_vec(self.graph, &node.inputs[2])?)
                } else {
                    None
                };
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

/// Compile an ONNX model into an executable program.
pub fn compile(model: &Model) -> io::Result<Program> {
    let g = &model.graph;
    let input: &ValueInfo = g
        .inputs
        .iter()
        .find(|i| !g.initializers.contains_key(&i.name))
        .ok_or_else(|| err("graph has no runtime input"))?;
    // Allow a dynamic batch dimension (treated as batch 1); other dynamic
    // spatial/channel dims are not supported yet.
    if input.dims.iter().enumerate().any(|(i, d)| d.is_none() && i != 0) {
        return Err(err(format!("input {} has dynamic dims {:?}", input.name, input.dims)));
    }
    let input_dims: Vec<usize> = input
        .dims
        .iter()
        .enumerate()
        .map(|(i, d)| d.unwrap_or(if i == 0 { 1 } else { 0 }) as usize)
        .collect();
    let mut c = Compiler {
        graph: g,
        shapes: HashMap::new(),
        consts: HashMap::new(),
        layers: Vec::new(),
    };
    let mut inputs: Vec<(String, Vec<usize>)> = Vec::new();
    for vi in &g.inputs {
        let dims: Vec<usize> = vi.dims.iter().map(|d| d.unwrap_or(1) as usize).collect();
        c.shapes.insert(vi.name.clone(), dims.clone());
        // Some ONNX exports also list initializers in graph.input; only
        // genuine runtime inputs belong to Program.inputs.
        if !g.initializers.contains_key(&vi.name) {
            inputs.push((vi.name.clone(), dims));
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
    Ok(Program {
        layers: c.layers,
        input_name: input.name.clone(),
        input_dims,
        output_name,
        output_dims,
        outputs,
        shapes: c.shapes,
        initializers: g.initializers.clone(),
        inputs,
        fast: std::sync::Mutex::new(crate::fast::FastCache::Unbuilt),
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
        // run_observed_map (run_map would call back into run for single-input
        // graphs and recurse).
        let mut map = HashMap::new();
        map.insert(self.input_name.clone(), input.clone());
        Ok(self.run_observed_map(dev, &map, |_, _, _| {})?.remove(0))
    }

    fn ensure_plans(&self, dev: &Device, input: &[f32]) {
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
        self.run_observed_map(dev, &map, |_, _, _| {})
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
        let res = self.run_observed_map(dev, &map, |_, _, _| {})?;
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
        self.run_observed_map(dev, inputs, |_, _, _| {})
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
        let res = self.run_observed_map(dev, inputs, |_, _, _| {})?;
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
    fn run_observed_map(
        &self,
        dev: &Device,
        inputs: &HashMap<String, Tensor>,
        mut observe: impl FnMut(usize, &Layer, &Tensor),
    ) -> io::Result<Vec<Tensor>> {
        let mut vals: HashMap<String, Tensor> = HashMap::new();
        for (name, dims) in &self.inputs {
            match inputs.get(name) {
                Some(t) => {
                    if &t.dims != dims {
                        return Err(err(format!(
                            "input {name} dims {:?} != expected {:?}",
                            t.dims, dims
                        )));
                    }
                    vals.insert(name.clone(), t.clone());
                }
                None => {
                    let n: usize = dims.iter().product();
                    vals.insert(
                        name.clone(),
                        Tensor {
                            dims: dims.clone(),
                            data: vec![0.0; n],
                        },
                    );
                }
            }
        }
        // Seed constant tensors so binary ops can reference initializers.
        for (name, t) in &self.initializers {
            if vals.contains_key(name) {
                continue;
            }
            let data = match t.as_f32() {
                Ok(v) => v,
                Err(_) => continue,
            };
            vals.insert(
                name.clone(),
                Tensor {
                    dims: t.dims.clone(),
                    data,
                },
            );
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let out_dims = self
                .shapes
                .get(&layer.output)
                .cloned()
                .ok_or_else(|| err(format!("missing shape for {}", layer.output)))?;
            let data: Vec<f32> = (|| -> io::Result<Vec<f32>> { Ok(match &layer.op {
                LayerOp::Conv { shape, weight, bias } => {
                    let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    let inp16 = to_u16(&x.data);
                    let mut out = conv2d_f16(dev, *shape, &inp16, weight)?;
                    if let Some(b) = bias {
                        let out_c = shape.out_c;
                        let atoms = out.len() / out_c;
                        for c in 0..out_c {
                            let bv = b[c];
                            for a in 0..atoms {
                                out[c * atoms + a] += bv;
                            }
                        }
                    }
                    out
                }
                LayerOp::Clip { min, max } => {
                    let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    x.data.iter().map(|&v| v.clamp(*min, *max)).collect()
                }
                LayerOp::Eltwise { op } => {
                    // Small elementwise ops run on the CPU: switching the NPU
                    // between CNA and DPU-EW families needs a ~107 ms reset.
                    let a = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    let b = vals.get(&layer.inputs[1]).ok_or_else(|| err("missing input"))?;
                    a.data
                        .iter()
                        .zip(b.data.iter())
                        .map(|(x, y)| match op {
                            EltwiseOp::Add => x + y,
                            EltwiseOp::Sub => x - y,
                            EltwiseOp::Mul => x * y,
                            EltwiseOp::Max => x.max(*y),
                        })
                        .collect()
                }
                LayerOp::GlobalAveragePool => {
                    // CPU: global average is a cheap reduction; the NPU path
                    // would need one submit per 8-channel block.
                    let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    let (c, h, w) = (out_dims[1], x.dims[2], x.dims[3]);
                    let plane = h * w;
                    let mut out = vec![0f32; c];
                    for ch in 0..c {
                        let mut sum = 0f64;
                        for v in &x.data[ch * plane..(ch + 1) * plane] {
                            sum += *v as f64;
                        }
                        out[ch] = (sum / plane as f64) as f32;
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
                    let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    if x.data.len() != *k {
                        return Err(err(format!(
                            "Gemm input len {} != k {}",
                            x.data.len(),
                            k
                        )));
                    }
                    let a16 = to_u16(&x.data);
                    let mut out = gemm_f16(dev, 1, *n, *k, &a16, weight_t)?;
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
                    let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    let (c, h, w) = (x.dims[1], x.dims[2], x.dims[3]);
                    let (oh, ow) = (shape.out_h, shape.out_w);
                    let (pt, _pr, _pb, pl) = shape.padding;
                    let (kh, kw) = (shape.kernel_h, shape.kernel_w);
                    let (sh, sw) = (shape.stride_h, shape.stride_w);
                    let mut out = vec![f32::NEG_INFINITY; c * oh * ow];
                    for ch in 0..c {
                        for oy in 0..oh {
                            for ox in 0..ow {
                                let mut best = f32::NEG_INFINITY;
                                for ky in 0..kh {
                                    let iy = (oy * sh + ky) as isize - pt as isize;
                                    if iy < 0 || iy >= h as isize {
                                        continue;
                                    }
                                    for kx in 0..kw {
                                        let ix = (ox * sw + kx) as isize - pl as isize;
                                        if ix < 0 || ix >= w as isize {
                                            continue;
                                        }
                                        let v = x.data[ch * h * w
                                            + iy as usize * w
                                            + ix as usize];
                                        if v > best {
                                            best = v;
                                        }
                                    }
                                }
                                out[(ch * oh + oy) * ow + ox] = best;
                            }
                        }
                    }
                    out
                }
                LayerOp::Concat { axis } => {
                    let tens: Vec<&Tensor> = layer
                        .inputs
                        .iter()
                        .map(|n| vals.get(n).ok_or_else(|| err("missing input")))
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut out = vec![0f32; out_dims.iter().product()];
                    let rank = out_dims.len();
                    let mut offset = [0usize; 8];
                    for t in &tens {
                        // iterate row-major over t.dims
                        let mut counters = vec![0usize; rank];
                        let total: usize = t.dims.iter().product();
                        for _ in 0..total {
                            let src = counters
                                .iter()
                                .enumerate()
                                .fold(0usize, |acc, (i, &c)| acc * t.dims[i] + c);
                            let mut dst = 0usize;
                            for i in 0..rank {
                                let ci = if i == *axis {
                                    offset[i] + counters[i]
                                } else {
                                    counters[i]
                                };
                                dst = dst * out_dims[i] + ci;
                            }
                            out[dst] = t.data[src];
                            // increment counters
                            for i in (0..rank).rev() {
                                counters[i] += 1;
                                if counters[i] < t.dims[i] {
                                    break;
                                }
                                counters[i] = 0;
                            }
                        }
                        for i in 0..rank {
                            offset[i] += t.dims[i];
                        }
                    }
                    out
                }
                LayerOp::Cpu { kind } => match kind {
                    CpuOp::Sigmoid => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
                    }
                    CpuOp::Sqrt => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data.iter().map(|&v| v.sqrt()).collect()
                    }
                    CpuOp::Exp => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data.iter().map(|&v| v.exp()).collect()
                    }
                    CpuOp::Abs => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data.iter().map(|&v| v.abs()).collect()
                    }
                    CpuOp::Neg => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data.iter().map(|&v| -v).collect()
                    }
                    CpuOp::LeakyRelu { alpha } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data
                            .iter()
                            .map(|&v| if v < 0.0 { *alpha * v } else { v })
                            .collect()
                    }
                    CpuOp::Softmax { axis } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let outer: usize = x.dims[..*axis].iter().product();
                        let n: usize = x.dims[*axis];
                        let inner: usize = x.dims[*axis + 1..].iter().product();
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
                                    let e = (x.data[base + j * inner] - m).exp();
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
                    CpuOp::BatchNorm { g, b, m, v, eps } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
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
                    CpuOp::Identity => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data.clone()
                    }
                    CpuOp::Pad { pads } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let (pt, pl, pb, pr) = (pads[0], pads[1], pads[2], pads[3]);
                        let (c, h, w) = (x.dims[1], x.dims[2], x.dims[3]);
                        let (nh, nw) = (h + pt + pb, w + pl + pr);
                        let mut out = vec![0f32; c * nh * nw];
                        for ch in 0..c {
                            for y in 0..h {
                                for xx in 0..w {
                                    out[ch * nh * nw + (y + pt) * nw + (xx + pl)] =
                                        x.data[ch * h * w + y * w + xx];
                                }
                            }
                        }
                        out
                    }
                    CpuOp::ResizeNearest { fy, fx } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let (c, h, w) = (x.dims[1], x.dims[2], x.dims[3]);
                        let (nh, nw) = (h * fy, w * fx);
                        let mut out = vec![0f32; c * nh * nw];
                        for ch in 0..c {
                            for y in 0..nh {
                                for xx in 0..nw {
                                    out[ch * nh * nw + y * nw + xx] =
                                        x.data[ch * h * w + (y / fy) * w + (xx / fx)];
                                }
                            }
                        }
                        out
                    }
                    CpuOp::MaxEl => {
                        let a = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let b = vals.get(&layer.inputs[1]).ok_or_else(|| err("missing input"))?;
                        a.data.iter().zip(b.data.iter()).map(|(x, y)| x.max(*y)).collect()
                    }
                    CpuOp::Pow | CpuOp::Div => {
                        let a = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let b = vals.get(&layer.inputs[1]).ok_or_else(|| err("missing input"))?;
                        let pow = matches!(kind, CpuOp::Pow);
                        if b.data.len() == 1 {
                            let bv = b.data[0];
                            a.data
                                .iter()
                                .map(|&x| if pow { x.powf(bv) } else { x / bv })
                                .collect()
                        } else if a.data.len() == b.data.len() {
                            a.data
                                .iter()
                                .zip(b.data.iter())
                                .map(|(&x, &y)| if pow { x.powf(y) } else { x / y })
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
                                let x = a.data[ai];
                                let y = b.data[bi];
                                out[idx] = if pow { x.powf(y) } else { x / y };
                            }
                            out
                        }
                    }
                    CpuOp::Log => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        x.data.iter().map(|&v| v.ln()).collect()
                    }
                    CpuOp::AvgPool { kh, kw, sh, sw, pads } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let (c, h, w) = (x.dims[1], x.dims[2], x.dims[3]);
                        let od = &out_dims;
                        let (oh, ow) = (od[2], od[3]);
                        let (pt, pl) = (pads[0], pads[1]);
                        let mut out = vec![0f32; c * oh * ow];
                        for ch in 0..c {
                            for oy in 0..oh {
                                for ox in 0..ow {
                                    let mut sum = 0f32;
                                    let mut cnt = 0f32;
                                    for ky in 0..*kh {
                                        let iy = (oy * *sh + ky) as isize - pt as isize;
                                        if iy < 0 || iy >= h as isize { continue; }
                                        for kx in 0..*kw {
                                            let ix = (ox * *sw + kx) as isize - pl as isize;
                                            if ix < 0 || ix >= w as isize { continue; }
                                            sum += x.data[ch * h * w + iy as usize * w + ix as usize];
                                            cnt += 1.0;
                                        }
                                    }
                                    out[ch * oh * ow + oy * ow + ox] = sum / cnt.max(1.0);
                                }
                            }
                        }
                        out
                    }
                    CpuOp::Transpose { perm } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let rank = x.dims.len();
                        let mut out = vec![0f32; x.data.len()];
                        let mut counters = vec![0usize; rank];
                        let total: usize = x.dims.iter().product();
                        for _ in 0..total {
                            let src = counters
                                .iter()
                                .enumerate()
                                .fold(0usize, |acc, (i, &c)| acc * x.dims[i] + c);
                            let mut dst = 0usize;
                            for i in 0..rank {
                                dst = dst * out_dims[i] + counters[perm[i]];
                            }
                            out[dst] = x.data[src];
                            for i in (0..rank).rev() {
                                counters[i] += 1;
                                if counters[i] < x.dims[i] {
                                    break;
                                }
                                counters[i] = 0;
                            }
                        }
                        out
                    }
                    CpuOp::ReduceMean { axes, keepdims }
                    | CpuOp::ReduceSum { axes, keepdims }
                    | CpuOp::ReduceMax { axes, keepdims } => {
                        let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let mean = matches!(kind, CpuOp::ReduceMean { .. });
                        let is_max = matches!(kind, CpuOp::ReduceMax { .. });
                        let mut cur = x.data.clone();
                        let mut cur_dims = x.dims.clone();
                        let mut axes = axes.clone();
                        axes.sort();
                        for (step, &a) in axes.iter().enumerate() {
                            let a = a - step;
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
                        cur
                    }
                    CpuOp::MatMulW { b, k, n } => {
                        let a = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let ad = &a.dims;
                        let rank = ad.len();
                        let m = ad[rank - 2];
                        let kk = *k;
                        let nn = *n;
                        let batch: usize = ad[..rank - 2].iter().product();
                        assert_eq!(kk, ad[rank - 1]);
                        let mut out = vec![0f32; batch * m * nn];
                        for bi in 0..batch {
                            let ab = bi * m * kk;
                            let ob = bi * m * nn;
                            for i in 0..m {
                                for j in 0..nn {
                                    let mut acc = 0f32;
                                    for t in 0..kk {
                                        acc += a.data[ab + i * kk + t] * b[t * nn + j];
                                    }
                                    out[ob + i * nn + j] = acc;
                                }
                            }
                        }
                        out
                    }
                    CpuOp::MatMul => {
                        let a = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                        let b = vals.get(&layer.inputs[1]).ok_or_else(|| err("missing input"))?;
                        // a: [..., m, k], b: [..., k, n] with same leading dims
                        let ad = a.dims.clone();
                        let bd = b.dims.clone();
                        let rank = ad.len();
                        let m = ad[rank - 2];
                        let k = ad[rank - 1];
                        let n = bd[rank - 1];
                        let batch: usize = ad[..rank - 2].iter().product();
                        let mut out = vec![0f32; batch * m * n];
                        for bi in 0..batch {
                            let ab = bi * m * k;
                            let bb = bi * k * n;
                            let ob = bi * m * n;
                            for i in 0..m {
                                for j in 0..n {
                                    let mut acc = 0f32;
                                    for t in 0..k {
                                        acc += a.data[ab + i * k + t] * b.data[bb + t * n + j];
                                    }
                                    out[ob + i * n + j] = acc;
                                }
                            }
                        }
                        out
                    }
                },
                LayerOp::Reshape { dims: _ } => {
                    let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    x.data.clone()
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
            vals.insert(layer.output.clone(), tensor);
        }
        let mut outs = Vec::with_capacity(self.outputs.len());
        for (name, _dims) in &self.outputs {
            let t = vals
                .remove(name)
                .ok_or_else(|| err(format!("output {name} was never produced")))?;
            outs.push(t);
        }
        Ok(outs)
    }
}
