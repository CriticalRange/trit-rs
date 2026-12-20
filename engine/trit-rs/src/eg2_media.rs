//! EmbeddingGemma 2 vision (ViT, 2-D rope) and audio (conformer) towers, arch "eg2-media" (converter/eg2/export_media.py).
//! Each produces "soft tokens" (rows of the text model's width) that replace the image / audio placeholder ids.
//! Inputs are the HF processor's: valid image patches + their (x, y) positions, or log-mel frames.

use crate::eg2::{apply, apply_n, attention, gelu, lin, rms, Eg2, Lin};
use crate::formats::f16_to_f32;
use crate::loader::{f32s, u16s, TritFile};
use crate::model::Backend;
use crate::pool::{par_rows, Pool, SyncPtr};

type Res<T> = Result<T, String>;
/// Hadamard block of the tower linears
const BLOCK: usize = 256;

/// A linear with optional clamps of its input and output (`use_clipped_linears` of the audio tower).
pub struct CLin {
    pub l: Lin,
    pub clip: Option<[f32; 4]>,
}
pub struct VLayer {
    pub qkv: [Lin; 3],
    pub o: Lin,
    pub gu: [Lin; 2],
    pub down: Lin,
    pub norms: [Vec<f32>; 6], // input, post_attn, pre_ff, post_ff, q, k
}
pub struct Ffw {
    pub pre: Vec<f32>,
    pub l1: CLin,
    pub l2: CLin,
    pub post: Vec<f32>,
}
pub struct ALayer {
    pub ffw: [Ffw; 2],
    pub qkv: [CLin; 3],
    pub post: CLin,
    pub start: CLin,
    pub end: CLin,
    /// depthwise conv weights (channels x kernel)
    pub conv: Vec<f32>,
    pub norms: [Vec<f32>; 5], // pre_attn, post_attn, out, conv_pre, conv
    /// relative key per distance d = query - key (past+1 x heads*hd)
    pub rel: Vec<f32>,
    pub q_scale: Vec<f32>,
}
pub struct Towers {
    pub image_id: u32,
    pub audio_id: u32,
    pub eps: f32,
    pub v_heads: usize,
    pub v_hd: usize,
    pub v_theta: f64,
    pub v_pool: usize,
    pub patch: Lin,
    pub pos: Vec<f32>,
    pub pos_size: usize,
    pub v_layers: Vec<VLayer>,
    pub v_out: Lin,
    pub a_heads: usize,
    pub a_chunk: usize,
    pub a_past: usize,
    pub a_cap: f32,
    pub a_res: f32,
    /// conv weights (cout x cin x 3 x 3) and layernorm weights of the two subsampling layers
    pub sub_conv: [(Vec<f32>, Vec<f32>); 2],
    pub sub_proj: Lin,
    pub a_layers: Vec<ALayer>,
    pub a_proj: Lin,
    pub a_bias: Vec<f32>,
    pub a_out: Lin,
}

/// A preprocessed input.
pub enum Media {
    /// patches (n x 768, 0..1) and their (x, y)
    Image(Vec<f32>, Vec<[u32; 2]>),
    /// log-mel frames (T x 128)
    Audio(Vec<f32>),
}

impl Towers {
    pub fn load(path: &str) -> Res<Towers> {
        let mut tf = TritFile::open(path)?;
        if tf.header.at("arch").str() != "eg2-media" {
            return Err(format!("{path}: not an eg2-media file"));
        }
        let c = tf.header.at("config").clone();
        let int = |k: &str| c.at(k).usize();
        let f = |tf: &mut TritFile, n: String| -> Res<Vec<f32>> { Ok(f32s(&tf.array(&n, "data")?)) };
        let l = |tf: &mut TritFile, n: String| lin(tf, &n, Some(BLOCK));
        let cl = |tf: &mut TritFile, n: String| -> Res<CLin> {
            let clip = c.at("clips").get(&n).map(|v| {
                let a = v.arr();
                std::array::from_fn(|i| a[i].f64() as f32)
            });
            Ok(CLin { l: lin(tf, &n, Some(BLOCK))?, clip })
        };
        let mut v_layers = Vec::new();
        for i in 0..int("v_layers") {
            let p = |s: &str| format!("v.{i}.{s}");
            v_layers.push(VLayer {
                qkv: [l(&mut tf, p("self_attn.q_proj"))?, l(&mut tf, p("self_attn.k_proj"))?, l(&mut tf, p("self_attn.v_proj"))?],
                o: l(&mut tf, p("self_attn.o_proj"))?,
                gu: [l(&mut tf, p("mlp.gate_proj"))?, l(&mut tf, p("mlp.up_proj"))?],
                down: l(&mut tf, p("mlp.down_proj"))?,
                norms: [
                    f(&mut tf, p("input_layernorm"))?,
                    f(&mut tf, p("post_attention_layernorm"))?,
                    f(&mut tf, p("pre_feedforward_layernorm"))?,
                    f(&mut tf, p("post_feedforward_layernorm"))?,
                    f(&mut tf, p("self_attn.q_norm"))?,
                    f(&mut tf, p("self_attn.k_norm"))?,
                ],
            });
        }
        let mut a_layers = Vec::new();
        for i in 0..int("a_layers") {
            let p = |s: &str| format!("a.{i}.{s}");
            let ffw = |tf: &mut TritFile, n: &str| -> Res<Ffw> {
                Ok(Ffw {
                    pre: f(tf, p(&format!("{n}.pre_layer_norm")))?,
                    l1: cl(tf, p(&format!("{n}.ffw_layer_1")))?,
                    l2: cl(tf, p(&format!("{n}.ffw_layer_2")))?,
                    post: f(tf, p(&format!("{n}.post_layer_norm")))?,
                })
            };
            a_layers.push(ALayer {
                ffw: [ffw(&mut tf, "feed_forward1")?, ffw(&mut tf, "feed_forward2")?],
                qkv: [cl(&mut tf, p("self_attn.q_proj"))?, cl(&mut tf, p("self_attn.k_proj"))?, cl(&mut tf, p("self_attn.v_proj"))?],
                post: cl(&mut tf, p("self_attn.post"))?,
                start: cl(&mut tf, p("lconv1d.linear_start"))?,
                end: cl(&mut tf, p("lconv1d.linear_end"))?,
                conv: f(&mut tf, p("lconv1d.depthwise_conv1d"))?,
                norms: [
                    f(&mut tf, p("norm_pre_attn"))?,
                    f(&mut tf, p("norm_post_attn"))?,
                    f(&mut tf, p("norm_out"))?,
                    f(&mut tf, p("lconv1d.pre_layer_norm"))?,
                    f(&mut tf, p("lconv1d.conv_norm"))?,
                ],
                rel: f(&mut tf, p("rel_k"))?,
                q_scale: f(&mut tf, p("q_scale"))?,
            });
        }
        let sub = |tf: &mut TritFile, i: usize| -> Res<(Vec<f32>, Vec<f32>)> {
            Ok((f(tf, format!("a.subsample_conv_projection.layer{i}.conv"))?, f(tf, format!("a.subsample_conv_projection.layer{i}.norm"))?))
        };
        let pos_size = tf.shape("v.pos")[1];
        Ok(Towers {
            image_id: int("image_token_id") as u32,
            audio_id: int("audio_token_id") as u32,
            eps: c.at("eps").f64() as f32,
            v_heads: int("v_heads"),
            v_hd: int("v_head_dim"),
            v_theta: c.at("v_theta").f64(),
            v_pool: int("v_pool"),
            patch: l(&mut tf, "v.patch.input_proj".into())?,
            pos: u16s(&tf.array("v.pos", "data")?).into_iter().map(f16_to_f32).collect(),
            pos_size,
            v_layers,
            v_out: l(&mut tf, "v.out.embedding_projection".into())?,
            a_heads: int("a_heads"),
            a_chunk: int("a_chunk"),
            a_past: int("a_past"),
            a_cap: c.at("a_cap").f64() as f32,
            a_res: c.at("a_res").f64() as f32,
            sub_conv: [sub(&mut tf, 0)?, sub(&mut tf, 1)?],
            sub_proj: l(&mut tf, "a.sub.input_proj_linear".into())?,
            a_layers,
            a_proj: l(&mut tf, "a.proj".into())?,
            a_bias: f(&mut tf, "a.proj.bias".into())?,
            a_out: l(&mut tf, "a.out.embedding_projection".into())?,
        })
    }

    /// Patch rows + position embeddings (n x 768), CPU side of the patch embedder.
    pub fn patch_input(&self, px: &[f32]) -> Vec<f32> {
        px.iter().map(|&v| 2.0 * (v - 0.5)).collect()
    }
    pub fn add_positions(&self, x: &mut [f32], pos: &[[u32; 2]]) {
        let d = self.patch.w.rows;
        for (r, p) in x.chunks_exact_mut(d).zip(pos) {
            let a = &self.pos[p[0] as usize * d..][..d];
            let b = &self.pos[(self.pos_size + p[1] as usize) * d..][..d];
            r.iter_mut().zip(a.iter().zip(b)).for_each(|(v, (a, b))| *v += a + b);
        }
    }

    /// 2-D rotary tables of every patch: (cos, sin), n x (v_hd / 2); the first half rotates by x, the second by y.
    pub fn rope2d(&self, pos: &[[u32; 2]]) -> (Vec<f32>, Vec<f32>) {
        let q = self.v_hd / 4;
        let (mut cs, mut sn) = (Vec::new(), Vec::new());
        for p in pos {
            for &c in p {
                for i in 0..q {
                    let (s, co) = ((c as f64 * self.v_theta.powf(-(i as f64) / q as f64)) as f32).sin_cos();
                    cs.push(co);
                    sn.push(s);
                }
            }
        }
        (cs, sn)
    }

    /// Average the patch rows over v_pool x v_pool cells into `out_len` soft tokens, times sqrt(width).
    pub fn pool_patches(&self, x: &[f32], pos: &[[u32; 2]], out_len: usize) -> Vec<f32> {
        let d = self.patch.w.rows;
        let k = self.v_pool;
        let wide = (pos.iter().map(|p| p[0]).max().unwrap_or(0) as usize + 1) / k;
        let scale = (d as f32).sqrt() / (k * k) as f32;
        let mut out = vec![0f32; out_len * d];
        for (r, p) in x.chunks_exact(d).zip(pos) {
            let at = p[0] as usize / k + wide * (p[1] as usize / k);
            out[at * d..][..d].iter_mut().zip(r).for_each(|(o, v)| *o += v * scale);
        }
        out
    }

    fn vision<B: Backend + ?Sized>(&self, be: &B, pool: &Pool, px: &[f32], pos: &[[u32; 2]], out_len: usize) -> Vec<f32> {
        let (n, d, eps, nh, hd) = (pos.len(), self.patch.w.rows, self.eps, self.v_heads, self.v_hd);
        let mut x = apply(be, pool, &self.patch, &self.patch_input(px), n);
        self.add_positions(&mut x, pos);
        let (cs, sn) = self.rope2d(pos);
        for l in &self.v_layers {
            let [in_n, post_attn, pre_ff, post_ff, q_n, k_n] = &l.norms;
            let mut a = x.clone();
            rms(&mut a, d, in_n, eps);
            let [mut q, mut k, mut v] = apply_n(be, pool, [&l.qkv[0], &l.qkv[1], &l.qkv[2]], &a, n);
            rms(&mut q, hd, q_n, eps);
            rms(&mut k, hd, k_n, eps);
            rms(&mut v, hd, &[], eps);
            for t in [&mut q, &mut k] {
                rotate2d(pool, t, nh * hd, hd, &cs, &sn);
            }
            let mut att = vec![0f32; n * nh * hd];
            attention(pool, &q, &k, &v, n, nh, nh, hd, None, &mut att);
            let mut o = apply(be, pool, &l.o, &att, n);
            rms(&mut o, d, post_attn, eps);
            add(&mut x, &o);
            let mut a = x.clone();
            rms(&mut a, d, pre_ff, eps);
            let [mut g, u] = apply_n(be, pool, [&l.gu[0], &l.gu[1]], &a, n);
            gelu(&mut g);
            g.iter_mut().zip(&u).for_each(|(a, b)| *a *= b);
            let mut o = apply(be, pool, &l.down, &g, n);
            rms(&mut o, d, post_ff, eps);
            add(&mut x, &o);
        }
        let mut s = self.pool_patches(&x, pos, out_len);
        rms(&mut s, d, &[], eps);
        apply(be, pool, &self.v_out, &s, out_len)
    }

    /// The two stride-2 convolutions: (T x 128) mel -> (ceil(T/4) x 1024).
    pub fn subsample(&self, pool: &Pool, mel: &[f32]) -> (Vec<f32>, usize) {
        let (mut x, mut t, mut f, mut cin) = (mel.to_vec(), mel.len() / 128, 128usize, 1usize);
        for (w, ln) in &self.sub_conv {
            let cout = ln.len();
            let (t2, f2) = ((t + 1) / 2, (f + 1) / 2);
            let mut out = vec![0f32; t2 * f2 * cout];
            let op = SyncPtr(out.as_mut_ptr());
            par_rows(pool, t2, &|a, b| {
                let op = op;
                for ot in a..b {
                    // SAFETY: each thread writes its own output rows.
                    let row = unsafe { std::slice::from_raw_parts_mut(op.0.add(ot * f2 * cout), f2 * cout) };
                    for (of, o) in row.chunks_exact_mut(cout).enumerate() {
                        for (c, ov) in o.iter_mut().enumerate() {
                            let mut s = 0f32;
                            for dt in 0..3 {
                                let it = (2 * ot + dt).wrapping_sub(1);
                                if it >= t {
                                    continue;
                                }
                                for df in 0..3 {
                                    let iff = (2 * of + df).wrapping_sub(1);
                                    if iff >= f {
                                        continue;
                                    }
                                    for ci in 0..cin {
                                        s += w[((c * cin + ci) * 3 + dt) * 3 + df] * x[(it * f + iff) * cin + ci];
                                    }
                                }
                            }
                            *ov = s;
                        }
                        // LayerNorm over channels (weight, no bias), ReLU
                        let mean = o.iter().sum::<f32>() / cout as f32;
                        let var = o.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cout as f32;
                        let r = 1.0 / (var + self.eps).sqrt();
                        o.iter_mut().zip(ln).for_each(|(v, g)| *v = ((*v - mean) * r * g).max(0.0));
                    }
                }
            });
            (x, t, f, cin) = (out, t2, f2, cout);
        }
        let _ = (f, cin);
        (x, t)
    }

    fn audio<B: Backend + ?Sized>(&self, be: &B, pool: &Pool, mel: &[f32]) -> Vec<f32> {
        let (sub, n) = self.subsample(pool, mel);
        let eps = self.eps;
        let mut x = apply(be, pool, &self.sub_proj, &sub, n);
        let d = self.sub_proj.w.rows;
        let k_scale = (1.0 + std::f32::consts::E).ln() / std::f32::consts::LN_2;
        let clipped = |c: &CLin, x: &[f32]| -> Vec<f32> {
            let Some([lo, hi, olo, ohi]) = c.clip else { return apply(be, pool, &c.l, x, n) };
            let xc: Vec<f32> = x.iter().map(|v| v.clamp(lo, hi)).collect();
            let mut y = apply(be, pool, &c.l, &xc, n);
            y.iter_mut().for_each(|v| *v = v.clamp(olo, ohi));
            y
        };
        let ffw = |x: &mut [f32], f: &Ffw| {
            let mut a = x.to_vec();
            rms(&mut a, d, &f.pre, eps);
            let mut h = clipped(&f.l1, &a);
            h.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
            let mut o = clipped(&f.l2, &h);
            rms(&mut o, d, &f.post, eps);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += self.a_res * b);
        };
        for l in &self.a_layers {
            let [pre_attn, post_attn, out_n, conv_pre, conv_n] = &l.norms;
            ffw(&mut x, &l.ffw[0]);
            let mut a = x.clone();
            rms(&mut a, d, pre_attn, eps);
            let (mut q, mut k, v) = (clipped(&l.qkv[0], &a), clipped(&l.qkv[1], &a), clipped(&l.qkv[2], &a));
            let hd = l.q_scale.len();
            for h in q.chunks_exact_mut(hd) {
                h.iter_mut().zip(&l.q_scale).for_each(|(v, s)| *v *= s);
            }
            k.iter_mut().for_each(|v| *v *= k_scale);
            let att = self.chunked_attention(pool, &q, &k, &v, &l.rel, n, hd);
            let mut o = clipped(&l.post, &att);
            rms(&mut o, d, post_attn, eps);
            add(&mut x, &o);
            // light convolution
            let mut a = x.clone();
            rms(&mut a, d, conv_pre, eps);
            let g = clipped(&l.start, &a);
            let mut glu = vec![0f32; n * d];
            for (o, r) in glu.chunks_exact_mut(d).zip(g.chunks_exact(2 * d)) {
                for i in 0..d {
                    o[i] = r[i] / (1.0 + (-r[d + i]).exp());
                }
            }
            let ks = l.conv.len() / d;
            let mut c = vec![0f32; n * d];
            for t in 0..n {
                for j in 0..ks {
                    if t + j + 1 >= ks {
                        let src = &glu[(t + j + 1 - ks) * d..][..d];
                        for i in 0..d {
                            c[t * d + i] += l.conv[i * ks + j] * src[i];
                        }
                    }
                }
            }
            rms(&mut c, d, conv_n, eps);
            c.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp());
            add(&mut x, &clipped(&l.end, &c));
            ffw(&mut x, &l.ffw[1]);
            rms(&mut x, d, out_n, eps);
        }
        let mut y = apply(be, pool, &self.a_proj, &x, n);
        for r in y.chunks_exact_mut(self.a_bias.len()) {
            add(r, &self.a_bias);
        }
        rms(&mut y, self.a_bias.len(), &[], eps);
        apply(be, pool, &self.a_out, &y, n)
    }

    /// Query t attends to keys t - past ..= t, with a relative-key term and tanh-capped logits.
    #[allow(clippy::too_many_arguments)]
    fn chunked_attention(&self, pool: &Pool, q: &[f32], k: &[f32], v: &[f32], rel: &[f32], n: usize, hd: usize) -> Vec<f32> {
        let (nh, qd) = (self.a_heads, self.a_heads * hd);
        let mut out = vec![0f32; n * qd];
        let op = SyncPtr(out.as_mut_ptr());
        par_rows(pool, n, &|a, b| {
            let op = op;
            for t in a..b {
                for h in 0..nh {
                    let qv = &q[t * qd + h * hd..][..hd];
                    let lo = t.saturating_sub(self.a_past);
                    let sc: Vec<f32> = (lo..=t)
                        .map(|j| {
                            let kr = &k[j * qd + h * hd..][..hd];
                            let rr = &rel[(t - j) * qd + h * hd..][..hd];
                            let s: f32 = (0..hd).map(|i| qv[i] * (kr[i] + rr[i])).sum();
                            self.a_cap * (s / self.a_cap).tanh()
                        })
                        .collect();
                    let mx = sc.iter().fold(f32::NEG_INFINITY, |m, &s| m.max(s));
                    let sum: f32 = sc.iter().map(|s| (s - mx).exp()).sum();
                    // SAFETY: each thread writes its own query rows.
                    let o = unsafe { std::slice::from_raw_parts_mut(op.0.add(t * qd + h * hd), hd) };
                    for (j, s) in (lo..=t).zip(&sc) {
                        let w = (s - mx).exp() / sum;
                        o.iter_mut().zip(&v[j * qd + h * hd..][..hd]).for_each(|(o, v)| *o += w * v);
                    }
                }
            }
        });
        out
    }

    /// Soft tokens (count x text width) of one input; `ids` = its token ids (placeholders give the image count).
    pub fn soft<B: Backend + ?Sized>(&self, be: &B, m: &Media, ids: &[u32]) -> Vec<f32> {
        let pool = be.cpu_pool().unwrap_or_else(|| crate::pool::pool(crate::default_threads()));
        match m {
            Media::Image(px, pos) => self.vision(be, &pool, px, pos, ids.iter().filter(|&&i| i == self.image_id).count()),
            Media::Audio(mel) => self.audio(be, &pool, mel),
        }
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

fn rotate2d(pool: &Pool, x: &mut [f32], row: usize, hd: usize, cs: &[f32], sn: &[f32]) {
    let n = x.len() / row;
    let p = SyncPtr(x.as_mut_ptr());
    let (half, q) = (hd / 2, hd / 4);
    par_rows(pool, n, &|a, b| {
        let p = p;
        for t in a..b {
            // SAFETY: each thread rotates its own rows.
            let r = unsafe { std::slice::from_raw_parts_mut(p.0.add(t * row), row) };
            for head in r.chunks_exact_mut(hd) {
                for (axis, part) in head.chunks_exact_mut(half).enumerate() {
                    let (lo, hi) = part.split_at_mut(q);
                    for i in 0..q {
                        let (c, s) = (cs[t * half + axis * q + i], sn[t * half + axis * q + i]);
                        let (u, v) = (lo[i], hi[i]);
                        lo[i] = u * c - v * s;
                        hi[i] = v * c + u * s;
                    }
                }
            }
        }
    });
}

/// Reader of `media_inputs.bin`: u32 count; per item u32 kind, u32 ntok, ids, u32 n, u32 w, f32[n w], (image) u32[n 2].
pub fn read_inputs(path: &str) -> Res<Vec<(Vec<u32>, Media)>> {
    let b = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut at = 0;
    let mut take = |n: usize| -> Vec<u32> {
        let v = b[at..at + 4 * n].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        at += 4 * n;
        v
    };
    let count = take(1)[0];
    Ok((0..count)
        .map(|_| {
            let h = take(2);
            let ids = take(h[1] as usize);
            let s = take(2);
            let feat: Vec<f32> = take((s[0] * s[1]) as usize).into_iter().map(f32::from_bits).collect();
            let m = if h[0] == 1 {
                Media::Image(feat, take(2 * s[0] as usize).chunks_exact(2).map(|p| [p[0], p[1]]).collect())
            } else {
                Media::Audio(feat)
            };
            (ids, m)
        })
        .collect())
}

/// `--media TEXT.trit MEDIA.trit INPUTS.bin OUT.f32 [items]`: embeddings of images / audio clips.
pub fn cli(
    args: &[String],
    mut soft: impl FnMut(&Towers, &Media, &[u32]) -> Res<Vec<f32>>,
    mut text: impl FnMut(&Eg2, &[u32], &[f32], [u32; 2]) -> Res<Vec<f32>>,
) -> Res<()> {
    let (m, t) = (Eg2::load(&args[0])?, Towers::load(&args[1])?);
    let mut items = read_inputs(&args[2])?;
    if let Some(k) = args.get(4) {
        // the first k images and the last k audio clips (quick check)
        let k: usize = k.parse().map_err(|_| "bad item count")?;
        let n = items.len();
        let tail = items.split_off(n - k);
        items.truncate(k);
        items.extend(tail);
    }
    let special = [t.image_id, t.audio_id];
    let mut out = Vec::new();
    let mut secs = [0f64; 2];
    let mut count = [0usize; 2];
    for (i, (ids, media)) in items.iter().enumerate() {
        if i == 0 {
            soft(&t, media, ids)?; // warm-up
        }
        let at = std::time::Instant::now();
        let s = soft(&t, media, ids)?;
        out.extend(text(&m, ids, &s, special)?);
        let k = matches!(media, Media::Audio(_)) as usize;
        secs[k] += at.elapsed().as_secs_f64();
        count[k] += 1;
    }
    for (k, name) in ["images", "audio clips"].iter().enumerate() {
        if count[k] > 0 {
            println!("{} {name}: {:.1} ms each", count[k], 1e3 * secs[k] / count[k] as f64);
        }
    }
    std::fs::write(&args[3], out.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| e.to_string())
}
