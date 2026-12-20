//! Model loaders: `.trit` files (engine/trit-rs/FORMAT.md) and llama.cpp GGUF (F32/F16/BF16/Q8_0 tensors).

use crate::formats::{f16_to_f32, F32Mat, Q8};
use crate::gguf::{Gguf, GGML_Q8_0};
use crate::had::HadDown;
use crate::head::Q4;
use crate::json::Json;
use crate::mixed::{grid_affine, Mixed2};
use crate::model::*;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

type Res<T> = Result<T, String>;
fn e<E: std::fmt::Display>(x: E) -> String {
    x.to_string()
}

const MAGIC: &[u8; 8] = b"TRITMDL1";

pub struct TritFile {
    pub header: Json,
    f: File,
    pub data_start: u64,
    pub path: String,
}
impl TritFile {
    pub fn open(path: &str) -> Res<TritFile> {
        let mut f = File::open(path).map_err(|x| format!("{path}: {x}"))?;
        let mut m = [0u8; 8];
        f.read_exact(&mut m).map_err(e)?;
        if &m != MAGIC {
            return Err(format!("{path}: not a .trit file"));
        }
        let mut l = [0u8; 8];
        f.read_exact(&mut l).map_err(e)?;
        let hl = u64::from_le_bytes(l);
        let mut h = vec![0u8; hl as usize];
        f.read_exact(&mut h).map_err(e)?;
        let header = Json::parse(std::str::from_utf8(&h).map_err(e)?.trim_end())?;
        Ok(TritFile { header, f, data_start: 16 + hl, path: path.to_string() })
    }
    pub fn tensor(&self, name: &str) -> Option<&Json> {
        self.header.at("tensors").get(name)
    }
    /// (absolute file offset, byte length) of an array
    pub fn array_loc(&self, name: &str, arr: &str) -> Res<(u64, usize)> {
        let t = self.tensor(name).ok_or_else(|| format!("tensor {name} missing"))?;
        let a = t.at("arrays").get(arr).ok_or_else(|| format!("{name}: array {arr} missing"))?.arr();
        Ok((self.data_start + a[0].f64() as u64, a[1].usize()))
    }
    pub fn array(&mut self, name: &str, arr: &str) -> Res<Vec<u8>> {
        let t = self.tensor(name).ok_or_else(|| format!("tensor {name} missing"))?;
        let a = t.at("arrays").get(arr).ok_or_else(|| format!("{name}: array {arr} missing"))?.arr();
        let (off, n) = (a[0].f64() as u64, a[1].usize());
        self.f.seek(SeekFrom::Start(self.data_start + off)).map_err(e)?;
        let mut b = vec![0u8; n];
        self.f.read_exact(&mut b).map_err(e)?;
        Ok(b)
    }
    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.tensor(name).unwrap().at("shape").arr().iter().map(|v| v.usize()).collect()
    }
    pub fn ty(&self, name: &str) -> String {
        self.tensor(name).map(|t| t.at("type").str().to_string()).unwrap_or_default()
    }
}

pub fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}
pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
pub fn i8s(b: Vec<u8>) -> Vec<i8> {
    let mut b = std::mem::ManuallyDrop::new(b);
    unsafe { Vec::from_raw_parts(b.as_mut_ptr() as *mut i8, b.len(), b.capacity()) }
}

/// Two-bit codes of a mixed2 tensor, expanding the 5-trits-per-byte packing (FORMAT.md "pack t5") if present:
/// groups in row-major order; a `sym` group is 13 bytes of base-3 digits, any other group its 16 two-bit bytes.
pub fn mixed2_codes(tf: &mut TritFile, name: &str) -> Res<Vec<u8>> {
    let t = tf.tensor(name).ok_or_else(|| format!("tensor {name} missing"))?;
    let Some(pack) = t.get("pack") else { return tf.array(name, "codes") };
    if pack.str() != "t5" {
        return Err(format!("{name}: unsupported code packing {}", pack.str()));
    }
    let sym: Vec<bool> = t.at("grids").arr().iter().map(|g| g.str() == "sym").collect();
    let s = tf.shape(name);
    let groups = s[0] * s[1] / 64;
    let types = tf.array(name, "types")?;
    let packed = tf.array(name, "codes_t5")?;
    // byte -> its 5 trits as 2-bit codes (10 bits)
    let lut: [u16; 243] = std::array::from_fn(|b| (0..5).map(|i| ((b / 3usize.pow(i) % 3) as u16) << (2 * i)).sum());
    let bad = || format!("{name}: corrupt codes_t5");
    let mut out = Vec::with_capacity(groups * 16);
    let mut p = 0;
    for g in 0..groups {
        if sym[(types[g / 8] >> (g % 8)) as usize & 1] {
            let b = packed.get(p..p + 13).ok_or_else(bad)?;
            let mut acc = 0u128;
            for (k, &v) in b.iter().enumerate() {
                let v = *lut.get(v as usize).ok_or_else(bad)? as u128;
                acc |= v << (10 * k); // the 5th digit of the last byte (zero) falls off the top
            }
            out.extend_from_slice(&acc.to_le_bytes());
            p += 13;
        } else {
            out.extend_from_slice(packed.get(p..p + 16).ok_or_else(bad)?);
            p += 16;
        }
    }
    if p != packed.len() {
        return Err(bad());
    }
    Ok(out)
}

pub fn trit_q8(tf: &mut TritFile, name: &str) -> Res<Q8> {
    let s = tf.shape(name);
    let qs = i8s(tf.array(name, "qs")?);
    let d: Vec<f32> = u16s(&tf.array(name, "d")?).into_iter().map(f16_to_f32).collect();
    Ok(Q8::new(s[0], s[1], qs, d))
}

fn trit_linear(tf: &mut TritFile, name: &str) -> Res<Linear> {
    let s = tf.shape(name);
    let (rows, cols) = (s[0], s[1]);
    let kind = match tf.ty(name).as_str() {
        "mixed2" => {
            let grids: Vec<String> = tf.tensor(name).unwrap().at("grids").arr().iter().map(|g| g.str().to_string()).collect();
            let aff0 = grid_affine(&grids[0]).ok_or_else(|| format!("{name}: unsupported grid {}", grids[0]))?;
            let aff1 = grids.get(1).map(|g| grid_affine(g).ok_or_else(|| format!("{name}: unsupported grid {g}"))).transpose()?.unwrap_or(aff0);
            let codes = mixed2_codes(tf, name)?;
            let theta = u16s(&tf.array(name, "theta")?);
            let types = tf.array(name, "types")?;
            LinKind::Mixed2(Mixed2::new(rows, cols, codes, theta, types, [aff0, aff1]))
        }
        "q8_0" => LinKind::Q8(trit_q8(tf, name)?),
        "q4_0" => {
            let qs = tf.array(name, "qs")?;
            let d = u16s(&tf.array(name, "d")?);
            LinKind::Q4(Q4::new(rows, cols, qs, d, None))
        }
        "f32" => LinKind::F32(F32Mat::new(rows, cols, f32s(&tf.array(name, "data")?))),
        t => return Err(format!("{name}: unsupported tensor type {t}")),
    };
    Ok(Linear::new(name, kind))
}

fn cfg_from_json(c: &Json) -> Config {
    let eos = c.get("eos_id").map(|v| v.f64()).filter(|&v| v >= 0.0).map(|v| v as u32);
    Config {
        n_layer: c.at("n_layer").usize(),
        d_model: c.at("d_model").usize(),
        n_head: c.at("n_head").usize(),
        n_kv: c.at("n_head_kv").usize(),
        head_dim: c.at("head_dim").usize(),
        d_ff: c.at("d_ff").usize(),
        vocab: c.at("vocab").usize(),
        eps: c.at("rms_eps").f64() as f32,
        rope_base: c.at("rope_base").f64(),
        eos,
        eos_ids: Vec::new(),
        kv_dims: Vec::new(),
    }
}

pub fn load_trit(path: &str) -> Res<Model> {
    let mut tf = TritFile::open(path)?;
    let version = tf.header.get("version").map(|v| v.usize()).unwrap_or(1);
    let arch = tf.header.get("arch").map(|v| v.str().to_string()).unwrap_or_else(|| "qwen3".into());
    match (version, arch.as_str()) {
        (1, "qwen3") => {}
        (2, "gemma4") => return crate::gemma4::load(tf),
        _ => return Err(format!("{path}: .trit version {version} arch {arch} is not supported by this engine")),
    }
    let cfg = cfg_from_json(tf.header.at("config"));
    let flags = tf.header.at("flags").clone();
    let mut layers = Vec::with_capacity(cfg.n_layer);
    let f32v = |tf: &mut TritFile, n: &str| -> Res<Vec<f32>> { Ok(f32s(&tf.array(n, "data")?)) };
    for i in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{i}.{n}.weight");
        layers.push(Layer {
            attn_norm: f32v(&mut tf, &p("attn_norm"))?,
            ffn_norm: f32v(&mut tf, &p("ffn_norm"))?,
            q_norm: f32v(&mut tf, &p("attn_q_norm"))?,
            k_norm: f32v(&mut tf, &p("attn_k_norm"))?,
            q: trit_linear(&mut tf, &p("attn_q"))?,
            k: trit_linear(&mut tf, &p("attn_k"))?,
            v: trit_linear(&mut tf, &p("attn_v"))?,
            o: trit_linear(&mut tf, &p("attn_output"))?,
            gate: trit_linear(&mut tf, &p("ffn_gate"))?,
            up: trit_linear(&mut tf, &p("ffn_up"))?,
            down: trit_linear(&mut tf, &p("ffn_down"))?,
        });
    }
    let output_norm = f32v(&mut tf, "output_norm.weight")?;
    let embd = match tf.ty("token_embd.weight").as_str() {
        "q8_0" => Embedding::Q8(Arc::new(trit_q8(&mut tf, "token_embd.weight")?)),
        "f32" => {
            let s = tf.shape("token_embd.weight");
            Embedding::F32(F32Mat::new(s[0], s[1], f32v(&mut tf, "token_embd.weight")?))
        }
        t => return Err(format!("token_embd: unsupported type {t}")),
    };
    let q8 = Arc::new(trit_q8(&mut tf, "output.weight")?);
    let screen = if tf.tensor("output.weight.q4").is_some() {
        let s = tf.shape("output.weight.q4");
        Some(Q4::new(s[0], s[1], tf.array("output.weight.q4", "qs")?, u16s(&tf.array("output.weight.q4", "d")?), None))
    } else {
        None
    };
    let had = if flags.get("had_down").map(|v| v.bool()).unwrap_or(false) {
        let s: Vec<i8> = i8s(tf.array("had_down.signs", "data")?);
        Some(HadDown::new(&s))
    } else {
        None
    };
    for l in &layers {
        let hd_on = tf.tensor(&l.down.name).and_then(|t| t.get("had_down")).map(|v| v.bool()).unwrap_or(false);
        if hd_on != had.is_some() {
            return Err(format!("{}: had_down flag mismatch", l.down.name));
        }
    }
    let vocab = if tf.tensor("vocab").is_some() {
        let offs: Vec<u32> = tf.array("vocab", "offsets")?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let bytes = tf.array("vocab", "bytes")?;
        offs.windows(2).map(|w| bytes[w[0] as usize..w[1] as usize].to_vec()).collect()
    } else {
        Vec::new()
    };
    let tok = tf.header.get("tokenizer_gguf").map(|v| v.str().to_string());
    let fl = format!("rotated={}", flags.get("rotated").map(|v| v.bool()).unwrap_or(false));
    Ok(Model {
        name: path.to_string(),
        cfg,
        embd,
        layers,
        output_norm,
        head: Head { q8, screen },
        had,
        vocab,
        tokenizer_gguf: tok,
        flags: fl,
        g4: None,
        tokenizer_json: None,
        bos: None,
    })
}

// ------------------------------------------------------------------------------------------ GGUF
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinFmt {
    /// Q8_0 tensors as-is, anything else requantized to Q8_0
    Q8,
    /// requantize to Q4_0 (RTN)
    Q4,
    /// dequantize to f32 (reference / debugging)
    F32,
}

pub fn quant_q8(w: &[f32], rows: usize, cols: usize) -> Q8 {
    let mut q = vec![0i8; w.len()];
    let mut d = vec![0f32; w.len() / 32];
    for (b, (xs, qs)) in w.chunks_exact(32).zip(q.chunks_exact_mut(32)).enumerate() {
        let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = f16_to_f32(f32_to_f16(amax / 127.0));
        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
        for (o, &v) in qs.iter_mut().zip(xs) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        d[b] = s;
    }
    Q8::new(rows, cols, q, d)
}

/// The Q4_0 head screen of a Q8_0 matrix (`quant_q4` of its dequantized rows), for files that do not store one.
pub fn q4_from_q8(q: &Q8) -> Q4 {
    let (rows, cols) = (q.rows, q.cols);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let step = rows.div_ceil(threads).max(1);
    let parts: Vec<Q4> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..rows)
            .step_by(step)
            .map(|r0| {
                s.spawn(move || {
                    let r1 = (r0 + step).min(rows);
                    // 256 rows at a time keeps the temporary small
                    let mut qs = Vec::with_capacity((r1 - r0) * cols / 2);
                    let mut d = Vec::with_capacity((r1 - r0) * cols / 32);
                    for a in (r0..r1).step_by(256) {
                        let n = (r1 - a).min(256);
                        let w: Vec<f32> = (a * cols..(a + n) * cols).map(|i| q.w[i] as f32 * q.d[i / 32]).collect();
                        let p = quant_q4(&w, n, cols);
                        qs.extend_from_slice(&p.qs);
                        d.extend_from_slice(&p.d);
                    }
                    Q4::new(r1 - r0, cols, qs, d, None)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("q4 screen")).collect()
    });
    let (mut qs, mut d) = (Vec::with_capacity(rows * cols / 2), Vec::with_capacity(rows * cols / 32));
    for p in parts {
        qs.extend_from_slice(&p.qs);
        d.extend_from_slice(&p.d);
    }
    Q4::new(rows, cols, qs, d, None)
}

/// llama.cpp Q4_0 RTN
pub fn quant_q4(w: &[f32], rows: usize, cols: usize) -> Q4 {
    let mut u = vec![0u8; w.len()];
    let mut d = vec![0u16; w.len() / 32];
    for (b, (xs, us)) in w.chunks_exact(32).zip(u.chunks_exact_mut(32)).enumerate() {
        let mut mx = 0f32;
        for &v in xs {
            if v.abs() > mx.abs() {
                mx = v;
            }
        }
        let dh = f32_to_f16(mx / -8.0);
        let df = f16_to_f32(dh);
        let inv = if df != 0.0 { 1.0 / df } else { 0.0 };
        for (o, &v) in us.iter_mut().zip(xs) {
            *o = ((v * inv + 8.5).floor()).clamp(0.0, 15.0) as u8;
        }
        d[b] = dh;
    }
    Q4::new(rows, cols, Q4::pack(rows, cols, &u), d, None)
}

pub fn f32_to_f16(x: f32) -> u16 {
    // round-to-nearest-even via the F16C-free bit method
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return sign | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e16 = e - 127 + 15;
    if e16 >= 31 {
        return sign | 0x7c00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e16) as u32;
        let half = 1u32 << (shift - 1);
        let mut r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        if rem > half || (rem == half && (r & 1) == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let mut r = ((e16 as u32) << 10) | (m >> 13);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) {
        r += 1;
    }
    sign | r as u16
}

fn gguf_linear(g: &Gguf, name: &str, fmt: LinFmt) -> Res<Linear> {
    let t = g.info(name).ok_or_else(|| format!("{name} missing"))?.clone();
    let (rows, cols) = t.rows_cols();
    let kind = match fmt {
        LinFmt::Q8 if t.ty == GGML_Q8_0 => {
            let (w, d) = g.q8_0(name).map_err(e)?;
            LinKind::Q8(Q8::new(rows, cols, w, d))
        }
        LinFmt::Q8 => LinKind::Q8(quant_q8(&g.f32(name).map_err(e)?, rows, cols)),
        LinFmt::Q4 => LinKind::Q4(quant_q4(&g.f32(name).map_err(e)?, rows, cols)),
        LinFmt::F32 => LinKind::F32(F32Mat::new(rows, cols, g.f32(name).map_err(e)?)),
    };
    Ok(Linear::new(name, kind))
}

/// Load a Qwen3 GGUF. `lin` = format for the block linears; `head_screen` adds a Q4_0 RTN screen for the
/// two-stage head (the head/embedding themselves are kept/requantized as Q8_0).
pub fn load_gguf(path: &str, lin: LinFmt, head_screen: bool) -> Res<Model> {
    let g = Gguf::open(path).map_err(|x| format!("{path}: {x}"))?;
    let a = g.arch();
    let k = |s: &str| g.get_f64(&format!("{a}.{s}"));
    let d_model = k("embedding_length").ok_or("no embedding_length")? as usize;
    let n_head = k("attention.head_count").ok_or("no head_count")? as usize;
    let vocab = g.vocab();
    let cfg = Config {
        n_layer: k("block_count").ok_or("no block_count")? as usize,
        d_model,
        n_head,
        n_kv: k("attention.head_count_kv").unwrap_or(n_head as f64) as usize,
        head_dim: k("attention.key_length").map(|v| v as usize).unwrap_or(d_model / n_head),
        d_ff: k("feed_forward_length").ok_or("no ffn length")? as usize,
        vocab: g.info("token_embd.weight").unwrap().rows_cols().0,
        eps: k("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
        rope_base: k("rope.freq_base").unwrap_or(1e6),
        eos: g.get_f64("tokenizer.ggml.eos_token_id").map(|v| v as u32),
        eos_ids: Vec::new(),
        kv_dims: Vec::new(),
    };
    let f32v = |n: &str| g.f32(n).map_err(e);
    let mut layers = Vec::new();
    for i in 0..cfg.n_layer {
        let p = |n: &str| format!("blk.{i}.{n}.weight");
        layers.push(Layer {
            attn_norm: f32v(&p("attn_norm"))?,
            ffn_norm: f32v(&p("ffn_norm"))?,
            q_norm: f32v(&p("attn_q_norm"))?,
            k_norm: f32v(&p("attn_k_norm"))?,
            q: gguf_linear(&g, &p("attn_q"), lin)?,
            k: gguf_linear(&g, &p("attn_k"), lin)?,
            v: gguf_linear(&g, &p("attn_v"), lin)?,
            o: gguf_linear(&g, &p("attn_output"), lin)?,
            gate: gguf_linear(&g, &p("ffn_gate"), lin)?,
            up: gguf_linear(&g, &p("ffn_up"), lin)?,
            down: gguf_linear(&g, &p("ffn_down"), lin)?,
        });
    }
    let q8_of = |n: &str| -> Res<Q8> {
        let t = g.info(n).unwrap();
        let (r, c) = t.rows_cols();
        if t.ty == GGML_Q8_0 {
            let (w, d) = g.q8_0(n).map_err(e)?;
            Ok(Q8::new(r, c, w, d))
        } else {
            Ok(quant_q8(&g.f32(n).map_err(e)?, r, c))
        }
    };
    let emb = Arc::new(q8_of("token_embd.weight")?);
    let tied = g.info("output.weight").is_none();
    let hq8 = if tied { emb.clone() } else { Arc::new(q8_of("output.weight")?) };
    let screen = if head_screen {
        let n = if tied { "token_embd.weight" } else { "output.weight" };
        let (r, c) = g.info(n).unwrap().rows_cols();
        Some(quant_q4(&g.f32(n).map_err(e)?, r, c))
    } else {
        None
    };
    Ok(Model {
        name: path.to_string(),
        cfg,
        embd: Embedding::Q8(emb),
        layers,
        output_norm: f32v("output_norm.weight")?,
        head: Head { q8: hq8, screen },
        had: None,
        vocab,
        tokenizer_gguf: Some(path.to_string()),
        flags: format!("gguf lin={lin:?} tied={tied}"),
        g4: None,
        tokenizer_json: None,
        bos: None,
    })
}

/// `.trit` or `.gguf` by extension.
pub fn load_any(path: &str, lin: LinFmt, head_screen: bool) -> Res<Model> {
    if path.ends_with(".trit") {
        load_trit(path)
    } else {
        load_gguf(path, lin, head_screen)
    }
}
