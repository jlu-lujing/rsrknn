//! ONNX graph compiler and runtime: turns an ONNX `Model` into a list of NPU
//! layers (fp16 activations, fp32 accumulation between NPU ops) and runs it.

use std::collections::HashMap;
use std::io;

use crate::device::Device;
use crate::half::{from_f32, to_f32};
use crate::onnx::{Attr, Model, Tensor as OnnxTensor, ValueInfo};
use crate::ops::conv::{conv2d_f16, Conv2dShape};
use crate::ops::eltwise::{eltwise_f16, EltwiseOp};
use crate::ops::gemm::gemm_f16;
use crate::ops::pool::{pool_f16, PoolMethod, PoolShape};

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
    Add,
    GlobalAveragePool,
    Gemm {
        k: usize,
        n: usize,
        weight_t: Vec<u16>,
        bias: Option<Vec<f32>>,
        alpha: f32,
        beta: f32,
    },
    Reshape {
        dims: Vec<usize>,
    },
}

#[derive(Debug, Clone)]
pub struct Layer {
    pub op: LayerOp,
    pub inputs: Vec<String>,
    pub output: String,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub layers: Vec<Layer>,
    pub input_name: String,
    pub input_dims: Vec<usize>,
    pub output_name: String,
    pub output_dims: Vec<usize>,
    pub shapes: HashMap<String, Vec<usize>>,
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
                let vals = t.as_i64().map_err(err)?;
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
            "Concat" => {
                let axis = node.attr_int("axis").unwrap_or(0) as usize;
                let mut vals = Vec::new();
                let mut dims: Option<Vec<usize>> = None;
                for inp in &node.inputs {
                    let c = self.const_val(inp)?;
                    vals.extend(c.vals);
                    let d = dims.get_or_insert_with(|| c.dims.clone());
                    d[axis] += c.dims[axis];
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
            "Add" | "Sub" | "Mul" | "Max" => {
                let da = self.dims(&node.inputs[0])?;
                let db = self.dims(&node.inputs[1])?;
                if da != db {
                    return Err(err(format!(
                        "{} {}: broadcast {:?} vs {:?} unsupported",
                        node.op_type, node.name, da, db
                    )));
                }
                let op = match node.op_type.as_str() {
                    "Add" => LayerOp::Add,
                    other => {
                        return Err(err(format!("{other} {}: unsupported", node.name)));
                    }
                };
                self.emit(
                    op,
                    vec![node.inputs[0].clone(), node.inputs[1].clone()],
                    out0,
                    da,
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
    if input.dims.iter().any(|d| d.is_none()) {
        return Err(err(format!("input {} has dynamic dims {:?}", input.name, input.dims)));
    }
    let input_dims: Vec<usize> = input.dims.iter().map(|d| d.unwrap() as usize).collect();
    let mut c = Compiler {
        graph: g,
        shapes: HashMap::new(),
        consts: HashMap::new(),
        layers: Vec::new(),
    };
    c.shapes.insert(input.name.clone(), input_dims.clone());
    for node in &g.nodes {
        c.compile_node(node)?;
    }
    let output = g
        .outputs
        .first()
        .ok_or_else(|| err("graph has no output"))?;
    let output_dims = c.dims(&output.name)?;
    Ok(Program {
        layers: c.layers,
        input_name: input.name.clone(),
        input_dims,
        output_name: output.name.clone(),
        output_dims,
        shapes: c.shapes,
    })
}

fn to_u16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| from_f32(x)).collect()
}

fn to_f32s(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| to_f32(x)).collect()
}

impl Program {
    /// Run the program on `input` (must match the graph input dims).
    pub fn run(&self, dev: &Device, input: &Tensor) -> io::Result<Tensor> {
        self.run_observed(dev, input, |_, _, _| {})
    }

    /// Like [`run`](Self::run) but calls `observe` after every layer with the
    /// produced tensor.
    pub fn run_observed(
        &self,
        dev: &Device,
        input: &Tensor,
        mut observe: impl FnMut(usize, &Layer, &Tensor),
    ) -> io::Result<Tensor> {
        if input.dims != self.input_dims {
            return Err(err(format!(
                "input dims {:?} != expected {:?}",
                input.dims, self.input_dims
            )));
        }
        let mut vals: HashMap<String, Tensor> = HashMap::new();
        vals.insert(self.input_name.clone(), input.clone());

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
                LayerOp::Add => {
                    let a = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    let b = vals.get(&layer.inputs[1]).ok_or_else(|| err("missing input"))?;
                    let a16 = to_u16(&a.data);
                    let b16 = to_u16(&b.data);
                    let sum = eltwise_f16(dev, EltwiseOp::Add, &a16, &b16)?;
                    to_f32s(&sum)
                }
                LayerOp::GlobalAveragePool => {
                    let x = vals.get(&layer.inputs[0]).ok_or_else(|| err("missing input"))?;
                    let (c, h, w) = (out_dims[1], x.dims[2], x.dims[3]);
                    let x16 = to_u16(&x.data);
                    let mut out = vec![0f32; c];
                    let mut c0 = 0usize;
                    while c0 < c {
                        let mut atoms = vec![0u16; h * w * 8];
                        for l in 0..8 {
                            if c0 + l < c {
                                for a in 0..h * w {
                                    atoms[a * 8 + l] = x16[(c0 + l) * h * w + a];
                                }
                            }
                        }
                        let shape = PoolShape {
                            in_h: h,
                            in_w: w,
                            channels: 8,
                            out_h: 1,
                            out_w: 1,
                            kernel_h: h,
                            kernel_w: w,
                            stride_h: h,
                            stride_w: w,
                            padding: (0, 0, 0, 0),
                        };
                        let pooled = pool_f16(dev, shape, PoolMethod::Average, &atoms)?;
                        for l in 0..8 {
                            if c0 + l < c {
                                out[c0 + l] = to_f32(pooled[l]);
                            }
                        }
                        c0 += 8;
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
        vals.remove(&self.output_name)
            .ok_or_else(|| err(format!("output {} was never produced", self.output_name)))
    }
}
