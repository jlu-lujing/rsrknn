//! Minimal ONNX protobuf reader (no external dependencies).
//!
//! Parses the subset of ONNX used for inference graphs: `ModelProto.graph`,
//! nodes with attributes, initializers (tensors) and value infos with shapes.

use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Float32 = 1,
    Uint8 = 2,
    Int8 = 3,
    Uint16 = 4,
    Int16 = 5,
    Int32 = 6,
    Int64 = 7,
    String = 8,
    Bool = 9,
    Float16 = 10,
    Double = 11,
    Uint32 = 12,
    Uint64 = 13,
    Unknown,
}

impl DType {
    pub fn from_i32(v: i32) -> DType {
        match v {
            1 => DType::Float32,
            2 => DType::Uint8,
            3 => DType::Int8,
            4 => DType::Uint16,
            5 => DType::Int16,
            6 => DType::Int32,
            7 => DType::Int64,
            8 => DType::String,
            9 => DType::Bool,
            10 => DType::Float16,
            11 => DType::Double,
            12 => DType::Uint32,
            13 => DType::Uint64,
            _ => DType::Unknown,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub dtype: DType,
    /// Little-endian element bytes in row-major order.
    pub raw: Vec<u8>,
}

impl Tensor {
    pub fn as_f32(&self) -> Result<Vec<f32>, String> {
        match self.dtype {
            DType::Float32 => Ok(self
                .raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect()),
            _ => Err(format!("tensor {} is {:?}, not float32", self.name, self.dtype)),
        }
    }

    pub fn as_i64(&self) -> Result<Vec<i64>, String> {
        match self.dtype {
            DType::Int64 => Ok(self
                .raw
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                .collect()),
            DType::Int32 => Ok(self
                .raw
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64)
                .collect()),
            _ => Err(format!("tensor {} is {:?}, not int", self.name, self.dtype)),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Attr {
    Float(f32),
    Int(i64),
    Bytes(Vec<u8>),
    Tensor(Tensor),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strings(Vec<Vec<u8>>),
    None,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub op_type: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, Attr>,
}

impl Node {
    pub fn attr_int(&self, name: &str) -> Option<i64> {
        match self.attrs.get(name) {
            Some(Attr::Int(v)) => Some(*v),
            _ => None,
        }
    }
    pub fn attr_ints(&self, name: &str) -> Option<&[i64]> {
        match self.attrs.get(name) {
            Some(Attr::Ints(v)) => Some(v),
            _ => None,
        }
    }
    pub fn attr_float(&self, name: &str) -> Option<f32> {
        match self.attrs.get(name) {
            Some(Attr::Float(v)) => Some(*v),
            _ => None,
        }
    }
    pub fn attr_tensor(&self, name: &str) -> Option<&Tensor> {
        match self.attrs.get(name) {
            Some(Attr::Tensor(t)) => Some(t),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ValueInfo {
    pub name: String,
    pub elem_type: DType,
    pub dims: Vec<Option<i64>>,
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
    pub value_info: Vec<ValueInfo>,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub graph: Graph,
}

// ---------------------------------------------------------------------------
// protobuf wire reader
// ---------------------------------------------------------------------------

pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Reader { data, pos: 0 }
    }

    pub fn eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn varint(&mut self) -> Result<u64, String> {
        let mut result = 0u64;
        let mut shift = 0;
        loop {
            if self.pos >= self.data.len() {
                return Err("truncated varint".into());
            }
            let b = self.data[self.pos];
            self.pos += 1;
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(result);
            }
            shift += 7;
            if shift > 70 {
                return Err("varint too long".into());
            }
        }
    }

    fn tag(&mut self) -> Result<(u32, u32), String> {
        let v = self.varint()?;
        Ok(((v >> 3) as u32, (v & 7) as u32))
    }

    fn float(&mut self) -> Result<f32, String> {
        if self.pos + 4 > self.data.len() {
            return Err("truncated fixed32".into());
        }
        let b = &self.data[self.pos..self.pos + 4];
        self.pos += 4;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn bytes(&mut self) -> Result<&'a [u8], String> {
        let len = self.varint()? as usize;
        if self.pos + len > self.data.len() {
            return Err("truncated bytes field".into());
        }
        let out = &self.data[self.pos..self.pos + len];
        self.pos += len;
        Ok(out)
    }

    fn skip(&mut self, wire: u32) -> Result<(), String> {
        match wire {
            0 => {
                self.varint()?;
            }
            1 => {
                if self.pos + 8 > self.data.len() {
                    return Err("truncated fixed64".into());
                }
                self.pos += 8;
            }
            2 => {
                let len = self.varint()? as usize;
                if self.pos + len > self.data.len() {
                    return Err("truncated bytes".into());
                }
                self.pos += len;
            }
            5 => {
                if self.pos + 4 > self.data.len() {
                    return Err("truncated fixed32".into());
                }
                self.pos += 4;
            }
            _ => return Err(format!("unsupported wire type {wire}")),
        }
        Ok(())
    }
}

fn read_varint_slice(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0;
    loop {
        if *pos >= data.len() {
            return Err("truncated packed varint".into());
        }
        let b = data[*pos];
        *pos += 1;
        result |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift > 70 {
            return Err("packed varint too long".into());
        }
    }
}

fn parse_packed_i64(data: &[u8]) -> Result<Vec<i64>, String> {
    let mut pos = 0;
    let mut out = Vec::new();
    while pos < data.len() {
        out.push(read_varint_slice(data, &mut pos)? as i64);
    }
    Ok(out)
}

fn parse_packed_f32(data: &[u8]) -> Result<Vec<f32>, String> {
    if data.len() % 4 != 0 {
        return Err("bad packed float length".into());
    }
    Ok(data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

// ---------------------------------------------------------------------------
// message parsers
// ---------------------------------------------------------------------------

pub fn parse_model(data: &[u8]) -> Result<Model, String> {
    let mut r = Reader::new(data);
    let mut graph = None;
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (7, 2) => graph = Some(parse_graph(r.bytes()?)?),
            _ => r.skip(wire)?,
        }
    }
    Ok(Model {
        graph: graph.ok_or_else(|| "model has no graph".to_string())?,
    })
}

fn parse_graph(data: &[u8]) -> Result<Graph, String> {
    let mut r = Reader::new(data);
    let mut nodes = Vec::new();
    let mut initializers = HashMap::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut value_info = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => nodes.push(parse_node(r.bytes()?)?),
            (5, 2) => {
                let t = parse_tensor(r.bytes()?)?;
                initializers.insert(t.name.clone(), t);
            }
            (11, 2) => inputs.push(parse_value_info(r.bytes()?)?),
            (12, 2) => outputs.push(parse_value_info(r.bytes()?)?),
            (13, 2) => value_info.push(parse_value_info(r.bytes()?)?),
            _ => r.skip(wire)?,
        }
    }
    Ok(Graph {
        nodes,
        initializers,
        inputs,
        outputs,
        value_info,
    })
}

fn parse_node(data: &[u8]) -> Result<Node, String> {
    let mut r = Reader::new(data);
    let mut op_type = String::new();
    let mut name = String::new();
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut attrs = HashMap::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => inputs.push(String::from_utf8_lossy(r.bytes()?).into_owned()),
            (2, 2) => outputs.push(String::from_utf8_lossy(r.bytes()?).into_owned()),
            (3, 2) => name = String::from_utf8_lossy(r.bytes()?).into_owned(),
            (4, 2) => op_type = String::from_utf8_lossy(r.bytes()?).into_owned(),
            (5, 2) => {
                let (an, av) = parse_attribute(r.bytes()?)?;
                attrs.insert(an, av);
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(Node {
        op_type,
        name,
        inputs,
        outputs,
        attrs,
    })
}

fn parse_attribute(data: &[u8]) -> Result<(String, Attr), String> {
    let mut r = Reader::new(data);
    let mut name = String::new();
    let mut f: Option<f32> = None;
    let mut i: Option<i64> = None;
    let mut s: Option<Vec<u8>> = None;
    let mut t: Option<Tensor> = None;
    let mut floats: Vec<f32> = Vec::new();
    let mut ints: Vec<i64> = Vec::new();
    let mut strings: Vec<Vec<u8>> = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => name = String::from_utf8_lossy(r.bytes()?).into_owned(),
            (2, 5) => f = Some(r.float()?),
            (3, 0) => i = Some(r.varint()? as i64),
            (4, 2) => s = Some(r.bytes()?.to_vec()),
            (5, 2) => t = Some(parse_tensor(r.bytes()?)?),
            (7, 2) => floats.extend(parse_packed_f32(r.bytes()?)?),
            (7, 5) => floats.push(r.float()?),
            (8, 2) => ints.extend(parse_packed_i64(r.bytes()?)?),
            (8, 0) => ints.push(r.varint()? as i64),
            (9, 2) => strings.push(r.bytes()?.to_vec()),
            _ => r.skip(wire)?,
        }
    }
    let value = if let Some(t) = t {
        Attr::Tensor(t)
    } else if let Some(s) = s {
        Attr::Bytes(s)
    } else if !ints.is_empty() {
        Attr::Ints(ints)
    } else if !floats.is_empty() {
        Attr::Floats(floats)
    } else if !strings.is_empty() {
        Attr::Strings(strings)
    } else if let Some(i) = i {
        Attr::Int(i)
    } else if let Some(f) = f {
        Attr::Float(f)
    } else {
        Attr::None
    };
    Ok((name, value))
}

fn parse_tensor(data: &[u8]) -> Result<Tensor, String> {
    let mut r = Reader::new(data);
    let mut name = String::new();
    let mut dims: Vec<i64> = Vec::new();
    let mut dtype = DType::Unknown;
    let mut raw_data: Vec<u8> = Vec::new();
    let mut float_data: Vec<f32> = Vec::new();
    let mut int64_data: Vec<i64> = Vec::new();
    let mut int32_data: Vec<i64> = Vec::new();
    let mut double_data: Vec<f64> = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => dims.extend(parse_packed_i64(r.bytes()?)?),
            (1, 0) => dims.push(r.varint()? as i64),
            (2, 0) => dtype = DType::from_i32(r.varint()? as i32),
            (4, 2) => float_data.extend(parse_packed_f32(r.bytes()?)?),
            (4, 5) => float_data.push(r.float()?),
            (5, 2) => {
                for v in parse_packed_i64(r.bytes()?)? {
                    int32_data.push(v as i32 as i64);
                }
            }
            (5, 0) => int32_data.push(r.varint()? as i32 as i64),
            (7, 2) => int64_data.extend(parse_packed_i64(r.bytes()?)?),
            (7, 0) => int64_data.push(r.varint()? as i64),
            (8, 2) => name = String::from_utf8_lossy(r.bytes()?).into_owned(),
            (9, 2) => raw_data = r.bytes()?.to_vec(),
            (10, 2) => {
                let b = r.bytes()?;
                if b.len() % 8 != 0 {
                    return Err("bad double_data".into());
                }
                double_data.extend(b.chunks_exact(8).map(|c| {
                    f64::from_le_bytes(c.try_into().unwrap())
                }));
            }
            _ => r.skip(wire)?,
        }
    }
    let raw = if !raw_data.is_empty() {
        raw_data
    } else {
        match dtype {
            DType::Float32 => {
                let mut out = Vec::with_capacity(float_data.len() * 4);
                for v in &float_data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            DType::Int64 => {
                let mut out = Vec::with_capacity(int64_data.len() * 8);
                for v in &int64_data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            DType::Int32 | DType::Uint32 => {
                let src: Vec<i64> = if !int32_data.is_empty() { int32_data } else { int64_data };
                let mut out = Vec::with_capacity(src.len() * 4);
                for v in &src {
                    out.extend_from_slice(&(*v as i32).to_le_bytes());
                }
                out
            }
            DType::Double => {
                let mut out = Vec::with_capacity(double_data.len() * 8);
                for v in &double_data {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                out
            }
            _ => Vec::new(),
        }
    };
    Ok(Tensor {
        name,
        dims: dims.into_iter().map(|d| d as usize).collect(),
        dtype,
        raw,
    })
}

fn parse_value_info(data: &[u8]) -> Result<ValueInfo, String> {
    let mut r = Reader::new(data);
    let mut name = String::new();
    let mut elem_type = DType::Unknown;
    let mut dims = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => name = String::from_utf8_lossy(r.bytes()?).into_owned(),
            (2, 2) => {
                let (et, ds) = parse_type(r.bytes()?)?;
                elem_type = et;
                dims = ds;
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(ValueInfo {
        name,
        elem_type,
        dims,
    })
}

fn parse_type(data: &[u8]) -> Result<(DType, Vec<Option<i64>>), String> {
    let mut r = Reader::new(data);
    let mut elem_type = DType::Unknown;
    let mut dims = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => {
                let (et, ds) = parse_tensor_type(r.bytes()?)?;
                elem_type = et;
                dims = ds;
            }
            _ => r.skip(wire)?,
        }
    }
    Ok((elem_type, dims))
}

fn parse_tensor_type(data: &[u8]) -> Result<(DType, Vec<Option<i64>>), String> {
    let mut r = Reader::new(data);
    let mut elem_type = DType::Unknown;
    let mut dims = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 0) => elem_type = DType::from_i32(r.varint()? as i32),
            (2, 2) => dims = parse_shape(r.bytes()?)?,
            _ => r.skip(wire)?,
        }
    }
    Ok((elem_type, dims))
}

fn parse_shape(data: &[u8]) -> Result<Vec<Option<i64>>, String> {
    let mut r = Reader::new(data);
    let mut dims = Vec::new();
    while !r.eof() {
        let (field, wire) = r.tag()?;
        match (field, wire) {
            (1, 2) => {
                let mut dr = Reader::new(r.bytes()?);
                let mut val = None;
                while !dr.eof() {
                    let (f, w) = dr.tag()?;
                    match (f, w) {
                        (1, 0) => val = Some(dr.varint()? as i64),
                        (2, 2) => {
                            dr.bytes()?;
                        }
                        _ => dr.skip(w)?,
                    }
                }
                dims.push(val);
            }
            _ => r.skip(wire)?,
        }
    }
    Ok(dims)
}
