//! Minimal GGUF (v2/v3) reader: metadata, tensor index, and tensor data for F32 / F16 / BF16 / Q8_0.
//! Tensors are read on demand with positioned reads (the file is not loaded as a whole).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Debug)]
pub enum Val {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    Arr(Vec<Val>),
}
impl Val {
    pub fn as_f64(&self) -> f64 {
        match self {
            Val::U(v) => *v as f64,
            Val::I(v) => *v as f64,
            Val::F(v) => *v,
            Val::B(b) => *b as u8 as f64,
            _ => panic!("not numeric: {self:?}"),
        }
    }
}

pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_BF16: u32 = 30;

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF order: ne[0] = innermost (columns)
    pub ne: Vec<u64>,
    pub ty: u32,
    pub offset: u64,
}
impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.ne.iter().product::<u64>() as usize
    }
    /// (rows, cols) in the numpy (out, in) convention
    pub fn rows_cols(&self) -> (usize, usize) {
        let cols = self.ne[0] as usize;
        (self.numel() / cols, cols)
    }
    pub fn nbytes(&self) -> usize {
        let n = self.numel();
        match self.ty {
            GGML_F32 => 4 * n,
            GGML_F16 | GGML_BF16 => 2 * n,
            GGML_Q8_0 => n / 32 * 34,
            t => panic!("{}: unsupported ggml type {t}", self.name),
        }
    }
}

pub struct Gguf {
    pub path: String,
    pub kv: BTreeMap<String, Val>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub data_start: u64,
    file: std::sync::Mutex<File>,
}

struct R<'a> {
    f: &'a mut std::io::BufReader<File>,
}
impl R<'_> {
    fn u32(&mut self) -> std::io::Result<u32> {
        let mut b = [0u8; 4];
        self.f.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> std::io::Result<u64> {
        let mut b = [0u8; 8];
        self.f.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn bytes(&mut self, n: usize) -> std::io::Result<Vec<u8>> {
        let mut b = vec![0u8; n];
        self.f.read_exact(&mut b)?;
        Ok(b)
    }
    fn string(&mut self) -> std::io::Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(&self.bytes(n)?).into_owned())
    }
    fn val(&mut self, ty: u32) -> std::io::Result<Val> {
        Ok(match ty {
            0 => Val::U(self.bytes(1)?[0] as u64),
            1 => Val::I(self.bytes(1)?[0] as i8 as i64),
            2 => Val::U(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as u64),
            3 => Val::I(i16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            4 => Val::U(self.u32()? as u64),
            5 => Val::I(self.u32()? as i32 as i64),
            6 => Val::F(f32::from_bits(self.u32()?) as f64),
            7 => Val::B(self.bytes(1)?[0] != 0),
            8 => Val::S(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.val(et)?);
                }
                Val::Arr(v)
            }
            10 => Val::U(self.u64()?),
            11 => Val::I(self.u64()? as i64),
            12 => Val::F(f64::from_bits(self.u64()?)),
            t => return Err(std::io::Error::other(format!("bad gguf value type {t}"))),
        })
    }
}

impl Gguf {
    pub fn open(path: &str) -> std::io::Result<Gguf> {
        let f = File::open(path)?;
        let mut br = std::io::BufReader::with_capacity(1 << 20, f.try_clone()?);
        let mut r = R { f: &mut br };
        if r.bytes(4)? != b"GGUF" {
            return Err(std::io::Error::other("not a GGUF file"));
        }
        let ver = r.u32()?;
        if ver < 2 {
            return Err(std::io::Error::other("GGUF v1 unsupported"));
        }
        let nt = r.u64()? as usize;
        let nkv = r.u64()? as usize;
        let mut kv = BTreeMap::new();
        for _ in 0..nkv {
            let k = r.string()?;
            let ty = r.u32()?;
            kv.insert(k, r.val(ty)?);
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..nt {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut ne = Vec::with_capacity(nd);
            for _ in 0..nd {
                ne.push(r.u64()?);
            }
            let ty = r.u32()?;
            let offset = r.u64()?;
            tensors.insert(name.clone(), TensorInfo { name, ne, ty, offset });
        }
        let pos = br.stream_position()?;
        let align = kv.get("general.alignment").map(|v| v.as_f64() as u64).unwrap_or(32);
        let data_start = pos.div_ceil(align) * align;
        Ok(Gguf { path: path.to_string(), kv, tensors, data_start, file: std::sync::Mutex::new(f) })
    }

    pub fn get_f64(&self, k: &str) -> Option<f64> {
        self.kv.get(k).map(|v| v.as_f64())
    }
    pub fn get_str(&self, k: &str) -> Option<&str> {
        match self.kv.get(k) {
            Some(Val::S(s)) => Some(s),
            _ => None,
        }
    }
    pub fn arch(&self) -> String {
        self.get_str("general.architecture").unwrap_or("qwen3").to_string()
    }
    pub fn vocab(&self) -> Vec<Vec<u8>> {
        match self.kv.get("tokenizer.ggml.tokens") {
            Some(Val::Arr(v)) => v
                .iter()
                .map(|t| match t {
                    Val::S(s) => s.as_bytes().to_vec(),
                    _ => Vec::new(),
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn raw(&self, name: &str) -> std::io::Result<Vec<u8>> {
        let t = self.tensors.get(name).ok_or_else(|| std::io::Error::other(format!("tensor {name} not found")))?;
        let mut f = self.file.lock().unwrap();
        f.seek(SeekFrom::Start(self.data_start + t.offset))?;
        let mut b = vec![0u8; t.nbytes()];
        f.read_exact(&mut b)?;
        Ok(b)
    }

    /// Tensor as f32 (any supported type, dequantized).
    pub fn f32(&self, name: &str) -> std::io::Result<Vec<f32>> {
        let t = self.tensors[name].clone();
        let b = self.raw(name)?;
        Ok(match t.ty {
            GGML_F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            GGML_F16 => b.chunks_exact(2).map(|c| crate::formats::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            GGML_BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            GGML_Q8_0 => {
                let mut o = Vec::with_capacity(t.numel());
                for blk in b.chunks_exact(34) {
                    let d = crate::formats::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    o.extend(blk[2..].iter().map(|&q| q as i8 as f32 * d));
                }
                o
            }
            ty => return Err(std::io::Error::other(format!("{name}: unsupported type {ty}"))),
        })
    }

    /// Q8_0 tensor split into (int8 weights, f32 scale per 32) without requantization.
    pub fn q8_0(&self, name: &str) -> std::io::Result<(Vec<i8>, Vec<f32>)> {
        let t = &self.tensors[name];
        assert_eq!(t.ty, GGML_Q8_0, "{name} is not Q8_0");
        let b = self.raw(name)?;
        let n = t.numel();
        let mut w = Vec::with_capacity(n);
        let mut d = Vec::with_capacity(n / 32);
        for blk in b.chunks_exact(34) {
            d.push(crate::formats::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            w.extend(blk[2..].iter().map(|&q| q as i8));
        }
        Ok((w, d))
    }
}
