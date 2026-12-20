//! Gemma 4 text decoder (`.trit` version 2, arch "gemma4"; spec: FORMAT.md "Gemma 4", reference reader
//! converter/pipeline/trit_ref_gemma4.py).
//!
//! Per token: h = embed[id] * embed_scale; PLE inputs (L x P) from the per-layer table (rows read from the
//! file on demand, never loaded to RAM/VRAM as a whole) and a projection of h; per layer: sandwich-normed
//! attention (q/k RMSNorm with weight, v RMSNorm without, NEOX RoPE with per-type theta / partial rotation,
//! softmax scale 1, sliding window or full causal mask, 1 KV head, KV sharing for the last layers), sandwich-
//! normed GELU-tanh MLP, PLE gate/projection, layer_scalar; final norm, tied two-stage head, logit softcap.
//! Every quantized (mixed2) linear has an online Hadamard on its input (`had::Had`).
//!
//! Matrices whose column count is not a multiple of 256 (only tiny test models) are zero-padded at load time;
//! the forward pads its activations accordingly (`prep`).

use crate::formats::{f16_to_f32, F32Mat, Q8, BLOCK, GROUP};
use crate::had::Had;
use crate::head::Q4;
use crate::loader::{f32s, i8s, mixed2_codes, u16s, TritFile};
use crate::mixed::{grid_affine, Mixed2};
use crate::model::*;
use crate::pool::{Pool, SyncPtr};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

type Res<T> = Result<T, String>;

pub struct G4Layer {
    pub full: bool,
    pub hd: usize,
    pub nkv: usize,
    pub ff: usize,
    /// KV-shared layer: no k/v projections, attends to the cache of `kv_src`
    pub reuse: bool,
    pub kv_src: usize,
    pub in_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub pre_ff_norm: Vec<f32>,
    pub post_ff_norm: Vec<f32>,
    pub post_ple_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Option<Vec<f32>>,
    pub q: Linear,
    pub k: Option<Linear>,
    pub v: Option<Linear>,
    pub o: Linear,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub ple_gate: Linear,
    pub ple_proj: Linear,
    pub scalar: f32,
    /// indices into `G4::hads` of the online Hadamard on the inputs of q/k/v, o, gate/up, down
    pub had_qkv: Option<usize>,
    pub had_o: Option<usize>,
    pub had_gu: Option<usize>,
    pub had_down: Option<usize>,
}

/// RoPE of one layer type: inv_freq[k] = theta^(-2k/hd) for k < n_rot, else 0 (f32, as HF).
#[derive(Clone)]
pub struct RopeT {
    pub theta: f64,
    pub hd: usize,
    pub n_rot: usize,
    pub inv: Vec<f32>,
}
impl RopeT {
    fn new(theta: f64, hd: usize, n_rot: usize) -> RopeT {
        let inv = (0..hd / 2).map(|k| if k < n_rot { (1.0 / theta.powf(2.0 * k as f64 / hd as f64)) as f32 } else { 0.0 }).collect();
        RopeT { theta, hd, n_rot, inv }
    }
    /// cos / sin for positions pos0..pos0+n (n x hd/2 each); angle = f32(pos) * f32 inv_freq like HF
    pub fn tables(&self, pos0: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        let h = self.hd / 2;
        let (mut c, mut s) = (vec![0f32; n * h], vec![0f32; n * h]);
        for t in 0..n {
            for k in 0..h {
                let a = ((pos0 + t) as f32 * self.inv[k]) as f64;
                c[t * h + k] = a.cos() as f32;
                s[t * h + k] = a.sin() as f32;
            }
        }
        (c, s)
    }
}

pub enum PleKind {
    Q8 { qs: u64, d: u64 },
    Q4 { qs: u64, d: u64 },
    F32(u64),
    Bf16(u64),
    F16(u64),
    /// QAT int2 / int4, one f32 scale per (row, layer block of cols / blocks values)
    Qat { w: u64, scale: u64, blocks: usize, bits: usize },
}
/// The Per-Layer-Embedding table (vocab x L*P), read row by row from the file (OS page cache = system RAM).
pub struct PleTable {
    file: std::fs::File,
    pub kind: PleKind,
    pub rows: usize,
    pub cols: usize,
}
fn read_at(f: &std::fs::File, mut off: u64, mut buf: &mut [u8]) -> Res<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let r = std::os::windows::fs::FileExt::seek_read(f, buf, off);
        #[cfg(unix)]
        let r = std::os::unix::fs::FileExt::read_at(f, buf, off);
        let k = r.map_err(|e| e.to_string())?;
        if k == 0 {
            return Err("PLE table: unexpected end of file".into());
        }
        off += k as u64;
        buf = &mut buf[k..];
    }
    Ok(())
}
impl PleTable {
    /// Dequantized row `id` (cols values) into out.
    pub fn row(&self, id: usize, out: &mut [f32]) -> Res<()> {
        let c = self.cols;
        assert!(id < self.rows && out.len() == c);
        match self.kind {
            PleKind::Q8 { qs, d } => {
                let mut q = vec![0u8; c];
                let mut db = vec![0u8; c / 32 * 2];
                read_at(&self.file, qs + (id * c) as u64, &mut q)?;
                read_at(&self.file, d + (id * c / 32 * 2) as u64, &mut db)?;
                for (j, o) in out.iter_mut().enumerate() {
                    let dd = f16_to_f32(u16::from_le_bytes([db[j / 32 * 2], db[j / 32 * 2 + 1]]));
                    *o = dd * (q[j] as i8) as f32;
                }
            }
            PleKind::Q4 { qs, d } => {
                let mut q = vec![0u8; c / 2];
                let mut db = vec![0u8; c / 32 * 2];
                read_at(&self.file, qs + (id * c / 2) as u64, &mut q)?;
                read_at(&self.file, d + (id * c / 32 * 2) as u64, &mut db)?;
                for b in 0..c / 32 {
                    let dd = f16_to_f32(u16::from_le_bytes([db[b * 2], db[b * 2 + 1]]));
                    for j in 0..16 {
                        let byte = q[b * 16 + j];
                        out[b * 32 + j] = dd * ((byte & 15) as f32 - 8.0);
                        out[b * 32 + j + 16] = dd * ((byte >> 4) as f32 - 8.0);
                    }
                }
            }
            PleKind::Qat { w, scale, blocks, bits } => {
                let per = 8 / bits; // values per byte, the first one in the low bits
                let mut q = vec![0u8; c / per];
                let mut sb = vec![0u8; blocks * 4];
                read_at(&self.file, w + (id * c / per) as u64, &mut q)?;
                read_at(&self.file, scale + (id * blocks * 4) as u64, &mut sb)?;
                let sc = f32s(&sb);
                let bl = c / blocks;
                for (j, o) in out.iter_mut().enumerate() {
                    let v = (q[j / per] >> (bits * (j % per))) as u32 & ((1u32 << bits) - 1);
                    *o = (v as i32 - (1 << (bits - 1))) as f32 * sc[j / bl];
                }
            }
            PleKind::F32(off) => {
                let mut b = vec![0u8; c * 4];
                read_at(&self.file, off + (id * c * 4) as u64, &mut b)?;
                out.copy_from_slice(&f32s(&b));
            }
            PleKind::Bf16(off) | PleKind::F16(off) => {
                let mut b = vec![0u8; c * 2];
                read_at(&self.file, off + (id * c * 2) as u64, &mut b)?;
                let bf = matches!(self.kind, PleKind::Bf16(_));
                for (o, h) in out.iter_mut().zip(u16s(&b)) {
                    *o = if bf { f32::from_bits((h as u32) << 16) } else { f16_to_f32(h) };
                }
            }
        }
        Ok(())
    }
    pub fn kind_name(&self) -> &'static str {
        match self.kind {
            PleKind::Q8 { .. } => "q8_0",
            PleKind::Q4 { .. } => "q4_0",
            PleKind::F32(_) => "f32",
            PleKind::Bf16(_) => "bf16",
            PleKind::F16(_) => "f16",
            PleKind::Qat { bits, .. } => if bits == 2 { "qat2" } else { "qat4" },
        }
    }
}

pub struct G4 {
    pub layers: Vec<G4Layer>,
    pub hads: Vec<Had>,
    pub d: usize,
    /// padded d (multiple of 256): width of the head / embedding rows
    pub dp: usize,
    pub nh: usize,
    pub nl: usize,
    /// hidden_size_per_layer_input
    pub p: usize,
    pub vocab: usize,
    pub eps: f32,
    pub embed_scale: f32,
    pub ple_embed_scale: f32,
    pub ple_proj_scale: f32,
    pub ple_input_scale: f32,
    pub softcap: Option<f32>,
    pub window: usize,
    pub rope_sliding: RopeT,
    pub rope_full: RopeT,
    pub ple_model_proj: Linear,
    pub ple_norm: Vec<f32>,
    pub ple: PleTable,
    /// QAT files: the tied head (int2 rows, f32 scales, no activation rounding) computed instead of `Model::head`
    pub qat_head: Option<Arc<crate::qat::QatMat>>,
}

// ------------------------------------------------------------------------------------------------- loading
fn pad_cols(cols: usize) -> usize {
    cols.next_multiple_of(BLOCK)
}

/// mixed2 matrix with cols % 64 == 0 -> zero-padded to cp columns (padding groups: theta 0, type 0, codes 0)
fn pad_mixed2(rows: usize, cols: usize, codes: Vec<u8>, theta: Vec<u16>, types: Vec<u8>, cp: usize) -> (Vec<u8>, Vec<u16>, Vec<u8>) {
    if cp == cols {
        return (codes, theta, types);
    }
    let (g, gp) = (cols / GROUP, cp / GROUP);
    let mut c2 = vec![0u8; rows * cp / 4];
    let mut t2 = vec![0u16; rows * gp];
    let mut y2 = vec![0u8; (rows * gp).div_ceil(8)];
    for r in 0..rows {
        c2[r * cp / 4..r * cp / 4 + cols / 4].copy_from_slice(&codes[r * cols / 4..(r + 1) * cols / 4]);
        t2[r * gp..r * gp + g].copy_from_slice(&theta[r * g..(r + 1) * g]);
        for k in 0..g {
            let gi = r * g + k;
            if (types[gi >> 3] >> (gi & 7)) & 1 == 1 {
                let go = r * gp + k;
                y2[go >> 3] |= 1 << (go & 7);
            }
        }
    }
    (c2, t2, y2)
}
fn pad_rows_t<T: Copy + Default>(v: &[T], rows: usize, c: usize, cp: usize) -> Vec<T> {
    if c == cp {
        return v.to_vec();
    }
    let mut o = vec![T::default(); rows * cp];
    for r in 0..rows {
        o[r * cp..r * cp + c].copy_from_slice(&v[r * c..(r + 1) * c]);
    }
    o
}

/// Any float-ish tensor (f32 / bf16 / f16) as f32 values.
fn float_data(tf: &mut TritFile, name: &str) -> Res<Vec<f32>> {
    match tf.ty(name).as_str() {
        "f32" => Ok(f32s(&tf.array(name, "data")?)),
        "bf16" => Ok(u16s(&tf.array(name, "data")?).into_iter().map(|h| f32::from_bits((h as u32) << 16)).collect()),
        "f16" => Ok(u16s(&tf.array(name, "data")?).into_iter().map(f16_to_f32).collect()),
        "q8_0" => {
            let s = tf.shape(name);
            let qs = tf.array(name, "qs")?;
            let d: Vec<f32> = u16s(&tf.array(name, "d")?).into_iter().map(f16_to_f32).collect();
            let _ = s;
            Ok(qs.iter().enumerate().map(|(i, &q)| q as i8 as f32 * d[i / 32]).collect())
        }
        t => Err(format!("{name}: unsupported type {t} for a float tensor")),
    }
}

fn q8_padded(tf: &mut TritFile, name: &str) -> Res<Q8> {
    let s = tf.shape(name);
    let (rows, cols) = (s[0], s[1]);
    let cp = pad_cols(cols);
    let qs = i8s(tf.array(name, "qs")?);
    let d: Vec<f32> = u16s(&tf.array(name, "d")?).into_iter().map(f16_to_f32).collect();
    Ok(Q8::new(rows, cp, pad_rows_t(&qs, rows, cols, cp), pad_rows_t(&d, rows, cols / 32, cp / 32)))
}

fn q4_padded(tf: &mut TritFile, name: &str) -> Res<Q4> {
    let s = tf.shape(name);
    let (rows, cols) = (s[0], s[1]);
    let cp = pad_cols(cols);
    let qs = tf.array(name, "qs")?;
    let d = u16s(&tf.array(name, "d")?);
    Ok(Q4::new(rows, cp, pad_rows_t(&qs, rows, cols / 2, cp / 2), pad_rows_t(&d, rows, cols / 32, cp / 32), None))
}

fn load_qat(tf: &mut TritFile, name: &str, s_in: f32, s_out: f32) -> Res<crate::qat::QatMat> {
    let s = tf.shape(name);
    let bits = tf.tensor(name).ok_or_else(|| format!("tensor {name} missing"))?.at("bits").usize() as u32;
    let w = tf.array(name, "w")?;
    let scale = f32s(&tf.array(name, "scale")?);
    crate::qat::QatMat::new(bits, s[0], s[1], w, scale, s_in, s_out).map_err(|e| format!("{name}: {e}"))
}

/// A linear (any supported type), columns zero-padded to a multiple of 256, plus its Hadamard info.
fn load_lin(tf: &mut TritFile, name: &str, hads: &mut Vec<Had>, hmap: &mut HashMap<String, usize>) -> Res<(Linear, Option<usize>)> {
    let t = tf.tensor(name).ok_or_else(|| format!("tensor {name} missing"))?.clone();
    let s = tf.shape(name);
    let (rows, cols) = (s[0], s[1]);
    let cp = pad_cols(cols);
    let kind = match tf.ty(name).as_str() {
        "mixed2" => {
            if cols % GROUP != 0 {
                return Err(format!("{name}: cols {cols} not a multiple of 64"));
            }
            let grids: Vec<String> = t.at("grids").arr().iter().map(|g| g.str().to_string()).collect();
            let aff0 = grid_affine(&grids[0]).ok_or_else(|| format!("{name}: unsupported grid {}", grids[0]))?;
            let aff1 = grids.get(1).map(|g| grid_affine(g).ok_or_else(|| format!("{name}: unsupported grid {g}"))).transpose()?.unwrap_or(aff0);
            let codes = mixed2_codes(tf, name)?;
            let theta = u16s(&tf.array(name, "theta")?);
            let types = tf.array(name, "types")?;
            let (c, th, ty) = pad_mixed2(rows, cols, codes, theta, types, cp);
            LinKind::Mixed2(Mixed2::new(rows, cp, c, th, ty, [aff0, aff1]))
        }
        "q8_0" => LinKind::Q8(q8_padded(tf, name)?),
        // hi_kinds (converter option): GPTQ-calibrated 4-bit linear in the Hadamard basis, llama.cpp Q4_0 layout
        // (w = d * (u - 8), fp16 d per 32): the same CPU / CUDA Q4 kernels as the head screen; int8 activations per 32.
        // Only the Hadamard-basis (`hi`) matrices are accepted: any other q4_0 linear is a format mismatch.
        "q4_0" => {
            if t.get("hi").is_none() {
                return Err(format!("{name}: q4_0 linear without the `hi` marker is not a converter-written tensor"));
            }
            if cols % 32 != 0 {
                return Err(format!("{name}: cols {cols} not a multiple of 32"));
            }
            LinKind::Q4(q4_padded(tf, name)?)
        }
        "f32" | "bf16" | "f16" => {
            let v = float_data(tf, name)?;
            LinKind::F32(F32Mat::new(rows, cp, pad_rows_t(&v, rows, cols, cp)))
        }
        "qat" => {
            let m = load_qat(tf, name, t.at("act_in").f64() as f32, t.at("act_out").f64() as f32)?;
            LinKind::Qat(m)
        }
        ty => return Err(format!("{name}: unsupported linear type {ty}")),
    };
    let had = match t.get("had") {
        Some(h) if !matches!(h, crate::json::Json::Null) => {
            let sname = h.at("signs").str().to_string();
            if let Some(&i) = hmap.get(&sname) {
                Some(i)
            } else {
                let n = h.at("n").usize();
                if n != cols {
                    return Err(format!("{name}: hadamard n {n} != cols {cols}"));
                }
                let signs = i8s(tf.array(&sname, "data")?);
                hads.push(Had::new(n, h.at("kind").str(), &signs)?);
                hmap.insert(sname, hads.len() - 1);
                Some(hads.len() - 1)
            }
        }
        _ => None,
    };
    Ok((Linear::new(name, kind), had))
}

pub fn load(mut tf: TritFile) -> Res<Model> {
    let c = tf.header.at("config").clone();
    let nl = c.at("n_layer").usize();
    let d = c.at("d_model").usize();
    let nh = c.at("n_head").usize();
    let vocab = c.at("vocab").usize();
    let p = c.at("hidden_size_per_layer_input").usize();
    let eps = c.at("rms_eps").f64() as f32;
    let ltypes: Vec<String> = c.at("layer_types").arr().iter().map(|v| v.str().to_string()).collect();
    let lhd: Vec<usize> = c.at("layer_head_dim").arr().iter().map(|v| v.usize()).collect();
    let lkv: Vec<usize> = c.at("layer_n_head_kv").arr().iter().map(|v| v.usize()).collect();
    let lff: Vec<usize> = c.at("layer_d_ff").arr().iter().map(|v| v.usize()).collect();
    let sharing: Vec<String> = c.at("kv_sharing").arr().iter().map(|v| v.str().to_string()).collect();
    let kv_src: Vec<usize> = c.at("kv_source").arr().iter().map(|v| v.usize()).collect();
    if c.get("attention_k_eq_v").map(|v| v.bool()).unwrap_or(false) {
        return Err("gemma4: attention_k_eq_v is not supported by the engine".into());
    }
    if c.get("attn_softcap").map(|v| !matches!(v, crate::json::Json::Null)).unwrap_or(false) {
        return Err("gemma4: attention softcap is not supported by the engine".into());
    }
    if c.get("attn_scale").map(|v| v.f64()).unwrap_or(1.0) != 1.0 {
        return Err("gemma4: attn_scale != 1 is not supported".into());
    }
    let act = c.get("activation").map(|v| v.str().to_string()).unwrap_or_default();
    if act != "gelu_pytorch_tanh" {
        return Err(format!("gemma4: activation {act} not supported"));
    }
    let rope = c.at("rope");
    let mk_rope = |t: &str| -> Res<RopeT> {
        let r = rope.get(t).ok_or_else(|| format!("rope for {t} missing"))?;
        if r.at("pairing").str() != "neox" {
            return Err("only NEOX rope pairing is supported".into());
        }
        Ok(RopeT::new(r.at("theta").f64(), r.at("head_dim").usize(), r.at("n_rot").usize()))
    };
    let rope_sliding = mk_rope("sliding_attention")?;
    let rope_full = if ltypes.iter().any(|t| t == "full_attention") { mk_rope("full_attention")? } else { rope_sliding.clone() };
    let mut hads: Vec<Had> = Vec::new();
    let mut hmap: HashMap<String, usize> = HashMap::new();
    let mut layers = Vec::with_capacity(nl);
    let f32v = |tf: &mut TritFile, n: &str| -> Res<Vec<f32>> { float_data(tf, n) };
    for i in 0..nl {
        let pn = |n: &str| format!("layers.{i}.{n}");
        let reuse = sharing[i] == "reuse";
        let (q, hq) = load_lin(&mut tf, &pn("self_attn.q_proj.weight"), &mut hads, &mut hmap)?;
        let (k, v, kn) = if reuse {
            (None, None, None)
        } else {
            let (k, hk) = load_lin(&mut tf, &pn("self_attn.k_proj.weight"), &mut hads, &mut hmap)?;
            let (v, hv) = load_lin(&mut tf, &pn("self_attn.v_proj.weight"), &mut hads, &mut hmap)?;
            if hk != hq || hv != hq {
                return Err(format!("layer {i}: q/k/v Hadamard transforms differ"));
            }
            (Some(k), Some(v), Some(f32v(&mut tf, &pn("self_attn.k_norm.weight"))?))
        };
        let (o, ho) = load_lin(&mut tf, &pn("self_attn.o_proj.weight"), &mut hads, &mut hmap)?;
        let (gate, hg) = load_lin(&mut tf, &pn("mlp.gate_proj.weight"), &mut hads, &mut hmap)?;
        let (up, hu) = load_lin(&mut tf, &pn("mlp.up_proj.weight"), &mut hads, &mut hmap)?;
        if hg != hu {
            return Err(format!("layer {i}: gate/up Hadamard transforms differ"));
        }
        let (down, hd_) = load_lin(&mut tf, &pn("mlp.down_proj.weight"), &mut hads, &mut hmap)?;
        let (ple_gate, h1) = load_lin(&mut tf, &pn("per_layer_input_gate.weight"), &mut hads, &mut hmap)?;
        let (ple_proj, h2) = load_lin(&mut tf, &pn("per_layer_projection.weight"), &mut hads, &mut hmap)?;
        if h1.is_some() || h2.is_some() {
            return Err("PLE gate/projection with a Hadamard transform are not supported".into());
        }
        let hd = lhd[i];
        if q.rows != nh * hd || k.as_ref().is_some_and(|k| k.rows != lkv[i] * hd) || down.rows != d || gate.rows != lff[i] {
            return Err(format!("layer {i}: unexpected matrix shapes"));
        }
        if reuse && lhd[kv_src[i]] != hd {
            return Err(format!("layer {i}: KV source {} has a different head_dim", kv_src[i]));
        }
        layers.push(G4Layer {
            full: ltypes[i] == "full_attention",
            hd,
            nkv: lkv[i],
            ff: lff[i],
            reuse,
            kv_src: if reuse { kv_src[i] } else { i },
            in_norm: f32v(&mut tf, &pn("input_layernorm.weight"))?,
            post_attn_norm: f32v(&mut tf, &pn("post_attention_layernorm.weight"))?,
            pre_ff_norm: f32v(&mut tf, &pn("pre_feedforward_layernorm.weight"))?,
            post_ff_norm: f32v(&mut tf, &pn("post_feedforward_layernorm.weight"))?,
            post_ple_norm: f32v(&mut tf, &pn("post_per_layer_input_norm.weight"))?,
            q_norm: f32v(&mut tf, &pn("self_attn.q_norm.weight"))?,
            k_norm: kn,
            q,
            k,
            v,
            o,
            gate,
            up,
            down,
            ple_gate,
            ple_proj,
            scalar: f32v(&mut tf, &pn("layer_scalar"))?[0],
            had_qkv: hq,
            had_o: ho,
            had_gu: hg,
            had_down: hd_,
        });
    }
    let (ple_model_proj, h3) = load_lin(&mut tf, "per_layer_model_projection.weight", &mut hads, &mut hmap)?;
    if h3.is_some() {
        return Err("per_layer_model_projection with a Hadamard transform is not supported".into());
    }
    let ple_norm = f32v(&mut tf, "per_layer_projection_norm.weight")?;
    let norm = f32v(&mut tf, "norm.weight")?;
    // embedding (+ tied head)
    let dp = pad_cols(d);
    let et = tf.ty("embed_tokens.weight");
    let mut qat_head = None;
    let (embd, emb_q8) = match et.as_str() {
        "qat" => {
            let m = Arc::new(load_qat(&mut tf, "embed_tokens.weight", 0.0, 0.0)?);
            if m.cols != dp || m.rows != vocab {
                return Err("embed_tokens: unexpected shape".into());
            }
            qat_head = Some(m.clone());
            // `Model::head` is unused for these files: a one-row placeholder
            (Embedding::Qat(m), Arc::new(Q8::new(1, dp, vec![0; dp], vec![0.0; dp / 32])))
        }
        "q8_0" => {
            let q = Arc::new(q8_padded(&mut tf, "embed_tokens.weight")?);
            (Embedding::Q8(q.clone()), q)
        }
        "f32" | "bf16" | "f16" => {
            let v = pad_rows_t(&float_data(&mut tf, "embed_tokens.weight")?, vocab, d, dp);
            let q = Arc::new(crate::loader::quant_q8(&v, vocab, dp));
            eprintln!("[gemma4] {et} embedding: exact lookup, head requantized to q8_0");
            (Embedding::F32(F32Mat::new(vocab, dp, v)), q)
        }
        t => return Err(format!("embed_tokens: unsupported type {t}")),
    };
    let head_q8 = if tf.tensor("lm_head.weight").is_some() { Arc::new(q8_padded(&mut tf, "lm_head.weight")?) } else { emb_q8 };
    // screen of the two-stage head: stored by older files, else rebuilt from the Q8 head
    let screen = if qat_head.is_some() { None } else { Some(if tf.tensor("lm_head.weight.q4").is_some() { q4_padded(&mut tf, "lm_head.weight.q4")? } else { crate::loader::q4_from_q8(&head_q8) }) };
    // PLE table: offsets only
    let pname = "embed_tokens_per_layer.weight";
    let ps = tf.shape(pname);
    if ps[1] != nl * p {
        return Err(format!("{pname}: {} columns, expected {}", ps[1], nl * p));
    }
    let kind = match tf.ty(pname).as_str() {
        "q8_0" => PleKind::Q8 { qs: tf.array_loc(pname, "qs")?.0, d: tf.array_loc(pname, "d")?.0 },
        "q4_0" => PleKind::Q4 { qs: tf.array_loc(pname, "qs")?.0, d: tf.array_loc(pname, "d")?.0 },
        "f32" => PleKind::F32(tf.array_loc(pname, "data")?.0),
        "bf16" => PleKind::Bf16(tf.array_loc(pname, "data")?.0),
        "f16" => PleKind::F16(tf.array_loc(pname, "data")?.0),
        "qat" => {
            let t = tf.tensor(pname).unwrap();
            let blocks = t.at("blocks").usize();
            let bits = t.at("bits").usize();
            if !matches!(bits, 2 | 4) || blocks != nl {
                return Err(format!("{pname}: expected int2 or int4 with {nl} blocks"));
            }
            PleKind::Qat { w: tf.array_loc(pname, "w")?.0, scale: tf.array_loc(pname, "scale")?.0, blocks, bits }
        }
        t => return Err(format!("{pname}: unsupported type {t}")),
    };
    let ple = PleTable { file: std::fs::File::open(&tf.path).map_err(|e| e.to_string())?, kind, rows: ps[0], cols: ps[1] };
    let vocab_strs: Vec<Vec<u8>> = if tf.tensor("vocab").is_some() {
        let offs: Vec<u32> = tf.array("vocab", "offsets")?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let bytes = tf.array("vocab", "bytes")?;
        offs.windows(2).map(|w| bytes[w[0] as usize..w[1] as usize].to_vec()).collect()
    } else {
        Vec::new()
    };
    let tok_name = tf.header.get("tokenizer").and_then(|t| t.get("tensor")).map(|v| v.str().to_string()).unwrap_or_else(|| "tokenizer.json".into());
    let tokenizer_json = if tf.tensor(&tok_name).is_some() { Some(tf.array(&tok_name, "data")?) } else { None };
    let eos_ids: Vec<u32> = c.get("eos_ids").map(|v| v.arr().iter().map(|x| x.usize() as u32).collect()).unwrap_or_default();
    let bos = if c.get("add_bos").map(|v| v.bool()).unwrap_or(false) { c.get("bos_id").map(|v| v.usize() as u32) } else { None };
    let kv_dims: Vec<usize> = layers.iter().map(|l| if l.reuse { 0 } else { l.nkv * l.hd }).collect();
    let cfg = Config {
        n_layer: nl,
        d_model: d,
        n_head: nh,
        n_kv: c.at("n_head_kv").usize(),
        head_dim: c.at("head_dim").usize(),
        d_ff: c.at("d_ff").usize(),
        vocab,
        eps,
        rope_base: rope_sliding.theta,
        eos: eos_ids.first().copied(),
        eos_ids,
        kv_dims,
    };
    let softcap = c.get("final_logit_softcapping").filter(|v| !matches!(v, crate::json::Json::Null)).map(|v| v.f64() as f32);
    let g = G4 {
        layers,
        hads,
        d,
        dp,
        nh,
        nl,
        p,
        vocab,
        eps,
        embed_scale: c.at("embed_scale").f64() as f32,
        ple_embed_scale: c.at("ple_embed_scale").f64() as f32,
        ple_proj_scale: c.at("ple_model_projection_scale").f64() as f32,
        ple_input_scale: c.at("ple_input_scale").f64() as f32,
        softcap,
        window: c.at("sliding_window").usize(),
        rope_sliding,
        rope_full,
        ple_model_proj,
        ple_norm,
        ple,
        qat_head,
    };
    Ok(Model {
        name: tf.path.clone(),
        cfg,
        embd,
        layers: Vec::new(),
        output_norm: norm,
        head: Head { q8: head_q8, screen },
        had: None,
        vocab: vocab_strs,
        tokenizer_gguf: None,
        flags: "gemma4".into(),
        g4: Some(Box::new(g)),
        tokenizer_json,
        bos,
    })
}

impl G4 {
    pub fn linears(&self) -> Vec<&Linear> {
        let mut v = Vec::new();
        for l in &self.layers {
            v.push(&l.q);
            if let Some(k) = &l.k {
                v.push(k);
            }
            if let Some(x) = &l.v {
                v.push(x);
            }
            v.extend([&l.o, &l.gate, &l.up, &l.down]);
        }
        v
    }
    pub fn body_bytes(&self) -> usize {
        self.linears().iter().map(|l| l.nbytes()).sum()
    }
    pub fn describe(&self, m: &Model) -> String {
        let small: usize = self.layers.iter().map(|l| l.ple_gate.nbytes() + l.ple_proj.nbytes()).sum::<usize>() + self.ple_model_proj.nbytes();
        let shared = self.layers.iter().filter(|l| l.reuse).count();
        let hs: Vec<String> = self.hads.iter().map(|h| format!("{}{}", h.n, if h.paley { "p" } else { "" })).collect();
        let (nq4, bq4) = self.linears().iter().filter(|l| matches!(l.kind, LinKind::Q4(_))).fold((0, 0), |a, l| (a.0 + 1, a.1 + l.nbytes()));
        let (nq8, bq8) = self.linears().iter().filter(|l| matches!(l.kind, LinKind::Q8(_))).fold((0, 0), |a, l| (a.0 + 1, a.1 + l.nbytes()));
        let qat = |b: u32| self.linears().iter().filter(|l| matches!(&l.kind, LinKind::Qat(m) if m.bits == b)).count();
        let body_txt = if self.qat_head.is_some() {
            format!("QAT linears int2/int4/int8 {}/{}/{}, body {:.1} MB, int2 head {:.1} MB", qat(2), qat(4), qat(8), self.body_bytes() as f64 / 1e6, self.qat_head.as_ref().unwrap().nbytes() as f64 / 1e6)
        } else if nq4 + nq8 > 0 {
            format!("mixed2 + {nq4} q4_0 + {nq8} q8_0 (hi) linears body {:.1} MB ({:.1} MB q4_0, {:.1} MB q8_0)",
                    self.body_bytes() as f64 / 1e6, bq4 as f64 / 1e6, bq8 as f64 / 1e6)
        } else {
            format!("mixed2 body {:.1} MB", self.body_bytes() as f64 / 1e6)
        };
        format!(
            "{}: gemma4 {} layers d={} heads {}/{} hd={}/{} ff={}..{} vocab={} | {} KV-shared, window {} | {}, PLE proj {:.1} MB, PLE table {} {}x{} (read from file), head {}{} softcap {:?} | hadamard {}",
            m.name,
            self.nl,
            self.d,
            self.nh,
            self.layers.first().map_or(1, |l| l.nkv),
            self.rope_sliding.hd,
            self.rope_full.hd,
            self.layers.iter().map(|l| l.ff).min().unwrap_or(0),
            self.layers.iter().map(|l| l.ff).max().unwrap_or(0),
            self.vocab,
            shared,
            self.window,
            body_txt,
            small as f64 / 1e6,
            self.ple.kind_name(),
            self.ple.rows,
            self.ple.cols,
            if self.qat_head.is_some() { "int2" } else { "q8" },
            if m.head.screen.is_some() { "+q4 screen" } else { "" },
            self.softcap,
            hs.join(",")
        )
    }

    /// n x cols input of a linear: per token copy x (n x c), optional Hadamard, zero padding to cp.
    pub fn prep(&self, x: &[f32], n: usize, c: usize, had: Option<usize>, cp: usize) -> Vec<f32> {
        let mut o = vec![0f32; n * cp];
        for t in 0..n {
            let r = &mut o[t * cp..t * cp + c];
            r.copy_from_slice(&x[t * c..(t + 1) * c]);
            if let Some(h) = had {
                self.hads[h].transform(r);
            }
        }
        o
    }

    /// Scaled embeddings (n x d).
    pub fn embed(&self, m: &Model, tokens: &[u32]) -> Vec<f32> {
        let d = self.d;
        let mut x = vec![0f32; tokens.len() * d];
        for (t, &tok) in tokens.iter().enumerate() {
            let r = tok as usize;
            let o = &mut x[t * d..(t + 1) * d];
            match &m.embd {
                Embedding::Q8(q) => {
                    for (j, v) in o.iter_mut().enumerate() {
                        *v = q.w[r * q.cols + j] as f32 * q.d[(r * q.cols + j) / 32];
                    }
                }
                Embedding::F32(f) => o.copy_from_slice(&f.w[r * f.cols..r * f.cols + d]),
                Embedding::Qat(q) => q.dequant_row(r, o),
            }
            o.iter_mut().for_each(|v| *v *= self.embed_scale);
        }
        x
    }

    /// PLE table rows of the tokens, times ple_embed_scale (n x L*P).
    pub fn ple_rows(&self, tokens: &[u32]) -> Vec<f32> {
        let w = self.nl * self.p;
        let mut out = vec![0f32; tokens.len() * w];
        for (t, &tok) in tokens.iter().enumerate() {
            let o = &mut out[t * w..(t + 1) * w];
            self.ple.row(tok as usize, o).unwrap_or_else(|e| panic!("{e}"));
            o.iter_mut().for_each(|v| *v *= self.ple_embed_scale);
        }
        out
    }

    /// PLE inputs from the projection ctx (n x L*P, raw product) and the scaled table rows: in place into ctx.
    pub fn ple_finish(&self, ctx: &mut [f32], rows: &[f32]) {
        let p = self.p;
        for (blk, r) in ctx.chunks_exact_mut(p).zip(rows.chunks_exact(p)) {
            blk.iter_mut().for_each(|v| *v *= self.ple_proj_scale);
            rmsnorm_inplace(blk, &self.ple_norm, self.eps);
            for (a, b) in blk.iter_mut().zip(r) {
                *a = (*a + b) * self.ple_input_scale;
            }
        }
    }

    /// Softcap logits in place (cap * tanh(l / cap)).
    pub fn softcap_logits(&self, l: &mut [f32]) {
        if let Some(cap) = self.softcap {
            let inv = 1.0 / cap;
            l.iter_mut().for_each(|v| *v = cap * (*v * inv).tanh());
        }
    }
}

/// first index of the maximum of every row
pub fn argmax_rows(data: &[f32], vocab: usize) -> Vec<u32> {
    data.chunks_exact(vocab)
        .map(|r| r.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32)
        .collect()
}

#[inline]
pub fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6; // sqrt(2/pi)
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

/// RMSNorm without weight, in place.
pub fn rmsnorm_noweight(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let r = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

fn rms_rows(x: &[f32], w: &[f32], eps: f32, out: &mut [f32], d: usize) {
    for (a, o) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        rmsnorm(a, w, eps, o);
    }
}
fn rms_rows_inplace(x: &mut [f32], w: &[f32], eps: f32, d: usize) {
    for a in x.chunks_exact_mut(d) {
        rmsnorm_inplace(a, w, eps);
    }
}

/// Causal attention, scale 1, GQA (q head h uses kv head h / (nh / nkv)), optional sliding window
/// (key j visible to query i iff i - window < j <= i). q: n x nh*hd; k, v: (pos0+n) x nkv*hd.
#[allow(clippy::too_many_arguments)]
pub fn attention(pool: &Pool, q: &[f32], n: usize, nh: usize, hd: usize, nkv: usize, pos0: usize, k: &[f32], v: &[f32], window: Option<usize>, out: &mut [f32]) {
    let (qd, kvd) = (nh * hd, nkv * hd);
    let rep = nh / nkv;
    assert!(k.len() >= (pos0 + n) * kvd && v.len() >= (pos0 + n) * kvd);
    let op = SyncPtr(out.as_mut_ptr());
    let jobs = n * nh;
    let next = AtomicUsize::new(0);
    let work = |_tid: usize| {
        let op = op;
        let mut sc: Vec<f32> = Vec::new();
        loop {
            let j = next.fetch_add(1, Relaxed);
            if j >= jobs {
                break;
            }
            let (t, h) = (j / nh, j % nh);
            let kh = h / rep;
            let i = pos0 + t;
            let lo = match window {
                Some(w) => (i + 1).saturating_sub(w),
                None => 0,
            };
            let qv = &q[t * qd + h * hd..t * qd + (h + 1) * hd];
            sc.clear();
            let mut mx = f32::NEG_INFINITY;
            for p in lo..=i {
                let kr = &k[p * kvd + kh * hd..p * kvd + (kh + 1) * hd];
                let mut acc = [0f32; 8];
                for (a, b) in qv.chunks_exact(8).zip(kr.chunks_exact(8)) {
                    for z in 0..8 {
                        acc[z] += a[z] * b[z];
                    }
                }
                let s: f32 = acc.iter().sum();
                mx = mx.max(s);
                sc.push(s);
            }
            let mut sum = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let o = unsafe { std::slice::from_raw_parts_mut(op.0.add(t * qd + h * hd), hd) };
            o.fill(0.0);
            for (pi, &w) in sc.iter().enumerate() {
                let p = lo + pi;
                let vr = &v[p * kvd + kh * hd..p * kvd + (kh + 1) * hd];
                let w = w * inv;
                for (a, b) in o.iter_mut().zip(vr) {
                    *a += w * b;
                }
            }
        }
    };
    if jobs * (pos0 + n) < 512 || pool.threads() == 1 {
        work(0)
    } else {
        pool.run(&work)
    }
}

fn norm_rope(x: &mut [f32], hd: usize, w: Option<&[f32]>, eps: f32, cs: &[f32], sn: &[f32]) {
    for hh in x.chunks_exact_mut(hd) {
        match w {
            Some(w) => rmsnorm_inplace(hh, w, eps),
            None => rmsnorm_noweight(hh, eps),
        }
        rope_apply(hh, cs, sn);
    }
}

/// Gemma 4 forward of a token batch (generic over the backend's matmul / head primitives; elementwise ops,
/// attention and Hadamard transforms on the host).
pub fn forward<B: Backend + ?Sized>(be: &B, m: &Model, kv: &mut KvCache, tokens: &[u32], from: usize, mode: HeadMode) -> Logits {
    let g = m.g4.as_deref().expect("not a gemma4 model");
    let pool = be.cpu_pool().unwrap_or_else(|| crate::pool::pool(crate::default_threads()));
    let n = tokens.len();
    assert!(n > 0 && from <= n);
    let (d, eps, nh, p) = (g.d, g.eps, g.nh, g.p);
    let pos0 = kv.len;
    let mut x = g.embed(m, tokens);
    // PLE inputs (n x L*P)
    let ple = {
        let xin = g.prep(&x, n, d, None, g.ple_model_proj.cols);
        let mut ctx = vec![0f32; n * g.nl * p];
        be.matmul(&[&g.ple_model_proj], &xin, n, &mut [&mut ctx]);
        g.ple_finish(&mut ctx, &g.ple_rows(tokens));
        ctx
    };
    let (cs_s, sn_s) = g.rope_sliding.tables(pos0, n);
    let (cs_f, sn_f) = g.rope_full.tables(pos0, n);
    let mut a = vec![0f32; n * d];
    let mut o = vec![0f32; n * d];
    for (li, l) in g.layers.iter().enumerate() {
        let hd = l.hd;
        let (qd, kvd, ff) = (nh * hd, l.nkv * hd, l.ff);
        let (cs, sn) = if l.full { (&cs_f, &sn_f) } else { (&cs_s, &sn_s) };
        let h2 = hd / 2;
        // attention
        rms_rows(&x, &l.in_norm, eps, &mut a, d);
        let xin = g.prep(&a, n, d, l.had_qkv, l.q.cols);
        let mut q = vec![0f32; n * qd];
        if l.reuse {
            be.matmul(&[&l.q], &xin, n, &mut [&mut q]);
        } else {
            let (kl, vl) = (l.k.as_ref().unwrap(), l.v.as_ref().unwrap());
            let mut kn = vec![0f32; n * kvd];
            let mut vn = vec![0f32; n * kvd];
            be.matmul(&[&l.q, kl, vl], &xin, n, &mut [&mut q, &mut kn, &mut vn]);
            for t in 0..n {
                let (c, s) = (&cs[t * h2..(t + 1) * h2], &sn[t * h2..(t + 1) * h2]);
                norm_rope(&mut kn[t * kvd..(t + 1) * kvd], hd, l.k_norm.as_deref(), eps, c, s);
                for hh in vn[t * kvd..(t + 1) * kvd].chunks_exact_mut(hd) {
                    rmsnorm_noweight(hh, eps);
                }
            }
            kv.k[li].extend_from_slice(&kn);
            kv.v[li].extend_from_slice(&vn);
        }
        for t in 0..n {
            let (c, s) = (&cs[t * h2..(t + 1) * h2], &sn[t * h2..(t + 1) * h2]);
            norm_rope(&mut q[t * qd..(t + 1) * qd], hd, Some(&l.q_norm), eps, c, s);
        }
        let mut att = vec![0f32; n * qd];
        let src = l.kv_src;
        attention(&pool, &q, n, nh, hd, l.nkv, pos0, &kv.k[src], &kv.v[src], if l.full { None } else { Some(g.window) }, &mut att);
        let oin = g.prep(&att, n, qd, l.had_o, l.o.cols);
        be.matmul(&[&l.o], &oin, n, &mut [&mut o]);
        rms_rows_inplace(&mut o, &l.post_attn_norm, eps, d);
        x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        // MLP
        rms_rows(&x, &l.pre_ff_norm, eps, &mut a, d);
        let min = g.prep(&a, n, d, l.had_gu, l.gate.cols);
        let mut gg = vec![0f32; n * ff];
        let mut uu = vec![0f32; n * ff];
        be.matmul(&[&l.gate, &l.up], &min, n, &mut [&mut gg, &mut uu]);
        gg.iter_mut().zip(&uu).for_each(|(a, b)| *a = gelu_tanh(*a) * b);
        let din = g.prep(&gg, n, ff, l.had_down, l.down.cols);
        be.matmul(&[&l.down], &din, n, &mut [&mut o]);
        rms_rows_inplace(&mut o, &l.post_ff_norm, eps, d);
        x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        // per-layer input
        let xp = g.prep(&x, n, d, None, l.ple_gate.cols);
        let mut pg = vec![0f32; n * p];
        be.matmul(&[&l.ple_gate], &xp, n, &mut [&mut pg]);
        for t in 0..n {
            let pr = &ple[t * g.nl * p + li * p..t * g.nl * p + (li + 1) * p];
            for (a, b) in pg[t * p..(t + 1) * p].iter_mut().zip(pr) {
                *a = gelu_tanh(*a) * b;
            }
        }
        let pin = g.prep(&pg, n, p, None, l.ple_proj.cols);
        be.matmul(&[&l.ple_proj], &pin, n, &mut [&mut o]);
        rms_rows_inplace(&mut o, &l.post_ple_norm, eps, d);
        let sc = l.scalar;
        x.iter_mut().zip(&o).for_each(|(a, b)| *a = (*a + b) * sc);
    }
    kv.len = pos0 + n;
    let nl = n - from;
    if nl == 0 {
        return Logits { vocab: g.vocab, data: Vec::new(), argmax: Vec::new(), hidden: Vec::new() };
    }
    let mut hf = vec![0f32; nl * d];
    rms_rows(&x[from * d..], &m.output_norm, eps, &mut hf, d);
    let hp = g.prep(&hf, nl, d, None, g.dp);
    let mut data = vec![0f32; nl * g.vocab];
    let argmax = match &g.qat_head {
        Some(h) => {
            h.matmul(&pool, &hp, nl, &mut data);
            argmax_rows(&data, g.vocab)
        }
        None => be.head(&m.head, &hp, nl, mode, &mut data),
    };
    g.softcap_logits(&mut data);
    Logits { vocab: g.vocab, data, argmax, hidden: Vec::new() }
}
