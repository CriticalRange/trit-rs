//! Minimal safetensors reader: the whole file in memory, tensors read out as f32 / bf16 bits / i64.

use crate::json::Json;
use std::collections::BTreeMap;

pub struct StFile {
    data: Vec<u8>,
    base: usize,
    /// name -> (dtype, shape, start, end) with offsets into the data section
    pub tensors: BTreeMap<String, (String, Vec<usize>, usize, usize)>,
}

impl StFile {
    pub fn open(path: &str) -> Result<StFile, String> {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if data.len() < 8 {
            return Err(format!("{path}: too short"));
        }
        let n = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let head = std::str::from_utf8(data.get(8..8 + n).ok_or("bad header length")?).map_err(|e| e.to_string())?;
        let j = std::panic::catch_unwind(|| Json::parse(head)).map_err(|_| "malformed safetensors header".to_string())??;
        let mut tensors = BTreeMap::new();
        for (name, v) in j.obj() {
            if name == "__metadata__" {
                continue;
            }
            let dtype = v.at("dtype").str().to_string();
            let shape = v.at("shape").arr().iter().map(|x| x.usize()).collect();
            let off = v.at("data_offsets").arr();
            tensors.insert(name.clone(), (dtype, shape, off[0].usize(), off[1].usize()));
        }
        Ok(StFile { data, base: 8 + n, tensors })
    }

    fn entry(&self, name: &str) -> Result<&(String, Vec<usize>, usize, usize), String> {
        self.tensors.get(name).ok_or_else(|| format!("tensor {name} not found"))
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        Ok(self.entry(name)?.1.clone())
    }

    fn bytes(&self, name: &str) -> Result<(&str, &[u8]), String> {
        let (dt, _, a, b) = self.entry(name)?;
        Ok((dt.as_str(), self.data.get(self.base + a..self.base + b).ok_or("tensor out of range")?))
    }

    /// bf16 tensors as their raw 16 bits
    pub fn bf16_bits(&self, name: &str) -> Result<Vec<u16>, String> {
        let (dt, b) = self.bytes(name)?;
        if dt != "BF16" {
            return Err(format!("{name}: expected BF16, found {dt}"));
        }
        Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// any float tensor as f32
    pub fn f32s(&self, name: &str) -> Result<Vec<f32>, String> {
        let (dt, b) = self.bytes(name)?;
        match dt {
            "BF16" => Ok(b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()),
            "F32" => Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
            _ => Err(format!("{name}: unsupported dtype {dt}")),
        }
    }

    pub fn i64s(&self, name: &str) -> Result<Vec<i64>, String> {
        let (dt, b) = self.bytes(name)?;
        if dt != "I64" {
            return Err(format!("{name}: expected I64, found {dt}"));
        }
        Ok(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
}
