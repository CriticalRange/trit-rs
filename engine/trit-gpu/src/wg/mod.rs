//! wgpu backend (DX12 / Vulkan compute, WGSL). Fallback for non-NVIDIA GPUs; also runs on NVIDIA.
//!
//! Work is recorded as `Op`s (pipeline + bind group + workgroup count, parameters baked into a small uniform
//! buffer); `run(&ops)` encodes them into one compute pass and submits once, the wgpu analogue of a CUDA graph.
//! Kernels: src/wg/shaders.wgsl. Packed int8 dot products use `dot4I8Packed` (naga lowers it to native SDot on
//! Vulkan with VK_KHR_shader_integer_dot_product or `dot4add_i8packed` on DX12 SM 6.4, else to a polyfill) or
//! plain i32 math (`TRIT_WGPU_DOT=i32`); `Wg::new` picks the faster one with a micro-benchmark unless forced.

pub mod bench;

use crate::format::G2Mat;
use wgpu::util::DeviceExt;

pub type Res<T> = Result<T, String>;

const SRC: &str = include_str!("shaders.wgsl");
const KERNELS: [&str; 17] = ["q4_batch4", "g2_batch4", "q4_mv", "quant", "g2_matvec", "g2_batch", "q8_matvec", "q4_batch", "chunk_max", "topk_select", "rescore_q8", "hadamard", "small_op", "add_rmsnorm", "qk_rope_kv", "attention", "swiglu"];

pub struct Wg {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    pipes: std::collections::HashMap<&'static str, wgpu::ComputePipeline>,
    /// "dot4I8Packed" or "i32"
    pub dot: &'static str,
    pub max_binding: u64,
}

pub struct WBuf {
    pub buf: wgpu::Buffer,
    pub bytes: u64,
}
pub struct WG2 {
    pub rows: usize,
    pub cols: usize,
    pub codes: WBuf,
    pub scales: WBuf,
}
/// Row-split head matrix (parts fit the adapter's max storage binding size).
pub struct WHead {
    pub rows: usize,
    pub cols: usize,
    pub rows_per_part: usize,
    pub parts: Vec<(WBuf, WBuf)>,
    /// Q8: f32 d for all rows in one buffer (rescoring)
    pub d_all: Option<WBuf>,
}
pub struct WAct {
    pub cols: usize,
    pub gs: usize,
    pub cap: usize,
    pub xq: WBuf,
    pub sx: WBuf,
    pub sumq: WBuf,
}
pub struct WTopk {
    pub cap: usize,
    pub cmax: WBuf,
    pub sel_i: WBuf,
    pub sel_v: WBuf,
    pub out_i: WBuf,
    pub out_v: WBuf,
}
pub struct WHad {
    pub ss: WBuf,
    pub h12: WBuf,
}
pub struct Op {
    pub pb: wgpu::Buffer,
    pipe: &'static str,
    bg: wgpu::BindGroup,
    groups: (u32, u32, u32),
}

fn split_groups(n: usize) -> (u32, u32) {
    // (x, y) with x <= 65535 and x*y >= n
    if n <= 65535 {
        (n.max(1) as u32, 1)
    } else {
        let y = n.div_ceil(65535);
        (n.div_ceil(y) as u32, y as u32)
    }
}

impl Wg {
    /// Pick an adapter: $TRIT_WGPU_ADAPTER substring / `adapter` argument, else the first discrete GPU, else any.
    /// Backends: $TRIT_WGPU_BACKEND = vulkan | dx12 | all (default all).
    pub fn new(adapter: Option<&str>) -> Res<Wg> {
        let backends = match std::env::var("TRIT_WGPU_BACKEND").unwrap_or_default().to_ascii_lowercase().as_str() {
            "vulkan" => wgpu::Backends::VULKAN,
            "dx12" => wgpu::Backends::DX12,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = backends;
        let inst = wgpu::Instance::new(desc);
        let adapters = pollster::block_on(inst.enumerate_adapters(backends));
        if adapters.is_empty() {
            return Err("no wgpu adapter".into());
        }
        let want = adapter.map(|s| s.to_string()).or_else(|| std::env::var("TRIT_WGPU_ADAPTER").ok()).map(|s| s.to_ascii_lowercase());
        let pick = match &want {
            Some(w) => adapters.iter().position(|a| {
                let i = a.get_info();
                format!("{} {:?}", i.name, i.backend).to_ascii_lowercase().contains(w.as_str())
            }),
            None => adapters
                .iter()
                .position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu && a.get_info().backend == wgpu::Backend::Vulkan)
                .or_else(|| adapters.iter().position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu))
                .or(Some(0)),
        }
        .ok_or_else(|| format!("no adapter matches {want:?}"))?;
        let ad = &adapters[pick];
        let info = ad.get_info();
        let al = ad.limits();
        let mut lim = wgpu::Limits::default();
        lim.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size;
        lim.max_buffer_size = al.max_buffer_size;
        lim.max_storage_buffers_per_shader_stage = al.max_storage_buffers_per_shader_stage.min(16);
        lim.max_compute_workgroup_storage_size = al.max_compute_workgroup_storage_size.min(32768);
        if lim.max_compute_workgroup_storage_size < 24576 || lim.max_storage_buffers_per_shader_stage < 11 {
            return Err(format!("adapter {} lacks limits (workgroup storage {}, storage buffers {})", info.name, lim.max_compute_workgroup_storage_size, lim.max_storage_buffers_per_shader_stage));
        }
        let mut dd = wgpu::DeviceDescriptor::default();
        dd.label = Some("trit");
        dd.required_limits = lim.clone();
        let (device, queue) = pollster::block_on(ad.request_device(&dd)).map_err(|e| format!("{e:?}"))?;
        let max_binding = lim.max_storage_buffer_binding_size.min(lim.max_buffer_size) as u64;
        let forced = std::env::var("TRIT_WGPU_DOT").ok();
        let has_lang = inst.wgsl_language_features().contains(wgpu::WgslLanguageFeatures::Packed4x8IntegerDotProduct);
        let mut w = Wg { device, queue, info, limits: lim, pipes: Default::default(), dot: "i32", max_binding };
        let choice = match forced.as_deref() {
            Some("i32") => "i32",
            Some(_) if has_lang => "dot4I8Packed",
            _ if !has_lang => "i32",
            _ => {
                // micro-benchmark both on a 6144x2048 matvec
                let mut best = ("i32", f64::INFINITY);
                for d in ["dot4I8Packed", "i32"] {
                    w.build(d)?;
                    let t = w.quick_matvec_ms()?;
                    if t < best.1 {
                        best = (d, t);
                    }
                }
                best.0
            }
        };
        w.build(choice)?;
        Ok(w)
    }

    fn build(&mut self, dot: &'static str) -> Res<()> {
        let body = if dot == "i32" { "return dot4_i32(a, b);" } else { "return dot4I8Packed(a, b);" };
        let src = SRC.replace("\r\n", "\n");
        let first = src.find("//@@").unwrap();
        let prelude = src[..first].replace("DOT4", body);
        self.pipes.clear();
        for k in KERNELS {
            let marker = format!("//@@ {k}\n");
            let a = src.find(&marker).ok_or(format!("kernel {k} missing"))? + marker.len();
            let b = src[a..].find("//@@").map_or(src.len(), |i| a + i);
            let code = format!("{prelude}\n{}", &src[a..b]);
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let m = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(k), source: wgpu::ShaderSource::Wgsl(code.into()) });
            let p = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(k),
                layout: None,
                module: &m,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(e) = pollster::block_on(scope.pop()) {
                let ci = pollster::block_on(m.get_compilation_info());
                let msgs: Vec<String> = ci.messages.iter().map(|m| format!("{:?}: {} at {:?}", m.message_type, m.message, m.location)).collect();
                return Err(format!("shader {k}: {e}\n{}", msgs.join("\n")));
            }
            self.pipes.insert(k, p);
        }
        self.dot = dot;
        Ok(())
    }

    fn quick_matvec_ms(&self) -> Res<f64> {
        let m = self.upload_g2(&crate::synth::g2(6144, 2048, 0.25, 1))?;
        let x = self.upload_f32(&crate::synth::vec_normal(2048, 1))?;
        let a = self.alloc_act(2048, 64, 1)?;
        let y = self.zeros(6144 * 4)?;
        let ops = vec![self.op_quant(&x, 1, &a, true), self.op_matvec(&m, &a, &y)];
        self.run(&ops);
        self.wait();
        let one = vec![self.op_matvec(&m, &a, &y)];
        self.time_ms(&one, 50, 3)
    }

    pub fn name(&self) -> String {
        format!("{} ({:?}, {:?})", self.info.name, self.info.backend, self.info.device_type)
    }

    // ------------------------------------------------------------------------------------- buffers
    fn usage() -> wgpu::BufferUsages {
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
    }
    pub fn upload_bytes(&self, b: &[u8]) -> Res<WBuf> {
        let mut v = b.to_vec();
        while v.len() % 4 != 0 || v.is_empty() {
            v.push(0);
        }
        if v.len() as u64 > self.max_binding {
            return Err(format!("buffer of {} bytes exceeds max binding {}", v.len(), self.max_binding));
        }
        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &v, usage: Self::usage() });
        Ok(WBuf { buf, bytes: v.len() as u64 })
    }
    pub fn upload_f32(&self, v: &[f32]) -> Res<WBuf> {
        self.upload_bytes(bytemuck::cast_slice(v))
    }
    pub fn zeros(&self, bytes: usize) -> Res<WBuf> {
        let bytes = bytes.max(4).next_multiple_of(4) as u64;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: Self::usage(), mapped_at_creation: false });
        Ok(WBuf { buf, bytes })
    }
    pub fn write_f32(&self, b: &WBuf, v: &[f32]) {
        self.queue.write_buffer(&b.buf, 0, bytemuck::cast_slice(v));
    }
    pub fn read_bytes(&self, b: &WBuf) -> Vec<u8> {
        let st = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: b.bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&b.buf, 0, &st, 0, b.bytes);
        self.queue.submit([enc.finish()]);
        let sl = st.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        self.wait();
        let v = sl.get_mapped_range().map(|r| r.to_vec()).unwrap_or_default();
        st.unmap();
        v
    }
    pub fn read_f32(&self, b: &WBuf) -> Vec<f32> {
        bytemuck::cast_slice(&self.read_bytes(b)).to_vec()
    }
    pub fn read_u32(&self, b: &WBuf) -> Vec<u32> {
        bytemuck::cast_slice(&self.read_bytes(b)).to_vec()
    }
    pub fn wait(&self) {
        let _ = self.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    }

    pub fn upload_g2(&self, m: &G2Mat) -> Res<WG2> {
        let sc: Vec<u8> = m.scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        Ok(WG2 { rows: m.rows, cols: m.cols, codes: self.upload_bytes(&m.codes)?, scales: self.upload_bytes(&sc)? })
    }
    fn rows_per_part(&self, bytes_per_row: usize, rows: usize) -> usize {
        let r = (self.max_binding as usize / bytes_per_row).min(rows);
        (r / 64 * 64).max(64).min(rows)
    }
    pub fn upload_q4(&self, m: &trit::head::Q4) -> Res<WHead> {
        let bpr = m.cols / 2;
        let rpp = self.rows_per_part(bpr, m.rows);
        let mut parts = Vec::new();
        for r0 in (0..m.rows).step_by(rpp) {
            let r1 = (r0 + rpp).min(m.rows);
            let d: Vec<u8> = m.d[r0 * m.cols / 32..r1 * m.cols / 32].iter().flat_map(|s| s.to_le_bytes()).collect();
            parts.push((self.upload_bytes(&m.qs[r0 * bpr..r1 * bpr])?, self.upload_bytes(&d)?));
        }
        Ok(WHead { rows: m.rows, cols: m.cols, rows_per_part: rpp, parts, d_all: None })
    }
    pub fn upload_q8(&self, m: &trit::Q8) -> Res<WHead> {
        let bpr = m.cols;
        let rpp = self.rows_per_part(bpr, m.rows);
        let mut parts = Vec::new();
        for r0 in (0..m.rows).step_by(rpp) {
            let r1 = (r0 + rpp).min(m.rows);
            let w: &[u8] = bytemuck::cast_slice(&m.w[r0 * bpr..r1 * bpr]);
            parts.push((self.upload_bytes(w)?, self.upload_f32(&m.d[r0 * m.cols / 32..r1 * m.cols / 32])?));
        }
        if parts.len() > 4 {
            return Err("Q8 head needs > 4 parts for this adapter".into());
        }
        let d_all = Some(self.upload_f32(&m.d)?);
        Ok(WHead { rows: m.rows, cols: m.cols, rows_per_part: rpp, parts, d_all })
    }
    pub fn alloc_act(&self, cols: usize, gs: usize, cap: usize) -> Res<WAct> {
        Ok(WAct { cols, gs, cap, xq: self.zeros(cols * cap)?, sx: self.zeros(cols / gs * cap * 4)?, sumq: self.zeros(cols / gs * cap * 4)? })
    }
    pub fn alloc_topk(&self, rows: usize, cap: usize) -> Res<WTopk> {
        Ok(WTopk {
            cap,
            cmax: self.zeros(rows.div_ceil(64) * cap * 4)?,
            sel_i: self.zeros(64 * cap * 4)?,
            sel_v: self.zeros(64 * cap * 4)?,
            out_i: self.zeros(64 * cap * 4)?,
            out_v: self.zeros(64 * cap * 4)?,
        })
    }
    pub fn upload_had(&self, signs: &[i8]) -> Res<WHad> {
        let sc = 1.0 / (6144f64).sqrt();
        let ss: Vec<f32> = signs.iter().map(|&v| (v as f64 * sc) as f32).collect();
        let h: Vec<i32> = trit::had::paley12().iter().flatten().map(|&v| v as i32).collect();
        Ok(WHad { ss: self.upload_f32(&ss)?, h12: self.upload_bytes(bytemuck::cast_slice(&h))? })
    }

    // ------------------------------------------------------------------------------------- ops
    fn op(&self, pipe: &'static str, params: [u32; 8], bufs: &[&WBuf], groups: (u32, u32, u32)) -> Op {
        let pb = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&params), usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST });
        let p = &self.pipes[pipe];
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: pb.as_entire_binding() }];
        for (i, b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.buf.as_entire_binding() });
        }
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &p.get_bind_group_layout(0), entries: &entries });
        Op { pb, pipe, bg, groups }
    }
    /// generic op constructor (engine kernels)
    pub fn op_raw(&self, pipe: &'static str, params: [u32; 8], bufs: &[&WBuf], groups: (u32, u32, u32)) -> Op {
        self.op(pipe, params, bufs, groups)
    }
    /// rewrite an op's parameters (takes effect for the next submission)
    pub fn set_params(&self, op: &Op, params: [u32; 8]) {
        self.queue.write_buffer(&op.pb, 0, bytemuck::cast_slice(&params));
    }
    /// quantize ntok tokens of x into `a` (perm = P16 for the ternary kernels)
    pub fn op_quant(&self, x: &WBuf, ntok: usize, a: &WAct, perm: bool) -> Op {
        let ng = ntok * a.cols / a.gs;
        let (gx, gy) = split_groups(ng);
        self.op("quant", [a.gs as u32, perm as u32, ng as u32, gx, 0, 0, 0, 0], &[x, &a.xq, &a.sx, &a.sumq], (gx, gy, 1))
    }
    pub fn op_matvec(&self, m: &WG2, a: &WAct, y: &WBuf) -> Op {
        let (gx, gy) = split_groups(m.rows.div_ceil(32));
        self.op("g2_matvec", [m.rows as u32, m.cols as u32, 0, gx, 0, 0, 0, 0], &[&m.codes, &m.scales, &a.xq, &a.sx, &a.sumq, y], (gx, gy, 1))
    }
    /// batched ternary product for ntok <= 16 tokens (y: ntok x rows)
    pub fn op_matmul(&self, m: &WG2, a: &WAct, ntok: usize, y: &WBuf) -> Op {
        self.op_matmul_at(m, a, 0, ntok, y)
    }
    /// batched product for tokens t0..t0+ntok (ntok <= 8)
    pub fn op_matmul_at(&self, m: &WG2, a: &WAct, t0: usize, ntok: usize, y: &WBuf) -> Op {
        assert!(ntok <= 8);
        let (gx, gy) = split_groups(m.rows.div_ceil(32));
        self.op("g2_batch4", [m.rows as u32, m.cols as u32, ntok as u32, gx, t0 as u32, 0, 0, 0], &[&m.codes, &m.scales, &a.xq, &a.sx, &a.sumq, y], (gx, gy, 1))
    }
    pub fn ops_q8(&self, h: &WHead, a: &WAct, y: &WBuf) -> Vec<Op> {
        h.parts
            .iter()
            .enumerate()
            .map(|(i, (w, d))| {
                let r0 = i * h.rows_per_part;
                let rows = (h.rows - r0).min(h.rows_per_part);
                let (gx, gy) = split_groups(rows.div_ceil(8));
                self.op("q8_matvec", [rows as u32, h.cols as u32, r0 as u32, gx, 0, 0, 0, 0], &[w, d, &a.xq, &a.sx, y], (gx, gy, 1))
            })
            .collect()
    }
    /// Q4 screen for ntok <= 16 tokens (ntok = 1 is the decode matvec); y: ntok x rows
    pub fn ops_q4(&self, h: &WHead, a: &WAct, ntok: usize, y: &WBuf) -> Vec<Op> {
        h.parts
            .iter()
            .enumerate()
            .map(|(i, (w, d))| {
                let r0 = i * h.rows_per_part;
                let rows = (h.rows - r0).min(h.rows_per_part);
                if ntok == 1 {
                    let (gx, gy) = split_groups(rows.div_ceil(32));
                    return vec![self.op("q4_mv", [rows as u32, h.cols as u32, 1, gx, r0 as u32, h.rows as u32, 0, 0], &[w, d, &a.xq, &a.sx, &a.sumq, y], (gx, gy, 1))];
                }
                vec![]
                    .into_iter()
                    .chain((0..ntok).step_by(8).map(|t0| {
                        let (gx, gy) = split_groups(rows.div_ceil(32));
                        self.op("q4_batch4", [rows as u32, h.cols as u32, (ntok - t0).min(8) as u32, gx, r0 as u32, h.rows as u32, t0 as u32, 0], &[w, d, &a.xq, &a.sx, &a.sumq, y], (gx, gy, 1))
                    }))
                    .collect::<Vec<Op>>()
            })
            .flatten()
            .collect()
    }
    pub fn ops_topk(&self, y: &WBuf, n: usize, ntok: usize, t: &WTopk) -> Vec<Op> {
        let nch = n.div_ceil(64);
        assert!(nch <= 4096);
        vec![
            self.op("chunk_max", [n as u32, nch as u32, 0, 0, 0, 0, 0, 0], &[y, &t.cmax], (nch.div_ceil(256) as u32, ntok as u32, 1)),
            self.op("topk_select", [n as u32, nch as u32, 0, 0, 0, 0, 0, 0], &[y, &t.cmax, &t.sel_i, &t.sel_v], (ntok as u32, 1, 1)),
        ]
    }
    /// two-stage head for ntok tokens: Q4 screen -> top-64 -> Q8 rescore (y gets screened logits, candidates
    /// replaced); per token 64 indices sorted by rescored logit in t.out_i. `a`: gs-32 natural activation.
    pub fn ops_head_two_stage(&self, q4: &WHead, q8: &WHead, a: &WAct, ntok: usize, y: &WBuf, t: &WTopk, k: usize) -> Vec<Op> {
        let mut ops = self.ops_q4(q4, a, ntok, y);
        ops.extend(self.ops_topk(y, q4.rows, ntok, t));
        let w: Vec<&WBuf> = (0..4).map(|i| &q8.parts[i.min(q8.parts.len() - 1)].0).collect();
        ops.push(self.op(
            "rescore_q8",
            [q8.cols as u32, q8.rows as u32, q8.rows_per_part as u32, k as u32, 0, 0, 0, 0],
            &[&t.sel_i, w[0], w[1], w[2], w[3], q8.d_all.as_ref().unwrap(), &a.xq, &a.sx, y, &t.out_i, &t.out_v],
            (ntok as u32, 1, 1),
        ));
        ops
    }
    /// out = Hadamard(u) for ntok tokens (quantize `out` afterwards with op_quant(.., perm=true))
    pub fn op_hadamard(&self, h: &WHad, u: &WBuf, ntok: usize, out: &WBuf) -> Op {
        self.op("hadamard", [0; 8], &[u, &h.ss, out, &h.h12], (ntok as u32, 1, 1))
    }
    pub fn op_small(&self, y: &WBuf, x: &WBuf, n: usize) -> Op {
        self.op("small_op", [n as u32, 0, 0, 0, 0, 0, 0, 0], &[y, x], (n.div_ceil(256) as u32, 1, 1))
    }

    /// Encode the ops (in order) into one compute pass and submit.
    pub fn run(&self, ops: &[Op]) {
        self.run_n(ops, 1)
    }
    pub fn run_n(&self, ops: &[Op], n: usize) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            for _ in 0..n {
                for o in ops {
                    pass.set_pipeline(&self.pipes[o.pipe]);
                    pass.set_bind_group(0, &o.bg, &[]);
                    pass.dispatch_workgroups(o.groups.0, o.groups.1, o.groups.2);
                }
            }
        }
        self.queue.submit([enc.finish()]);
    }
    /// wall-clock ms per repetition of `ops`, `n` repetitions per submission, best of `reps` submissions
    /// (after >= 250 ms of warm-up so a laptop GPU is at boost clocks)
    pub fn time_ms(&self, ops: &[Op], n: usize, reps: usize) -> Res<f64> {
        let t0 = std::time::Instant::now();
        while t0.elapsed().as_millis() < 250 {
            self.run_n(ops, n);
            self.wait();
        }
        let mut best = f64::INFINITY;
        for _ in 0..reps {
            let t = std::time::Instant::now();
            self.run_n(ops, n);
            self.wait();
            best = best.min(t.elapsed().as_secs_f64() * 1e3 / n as f64);
        }
        Ok(best)
    }
}

/// List adapters (name, backend, type) for --list.
pub fn list_adapters() -> Vec<String> {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN | wgpu::Backends::DX12;
    let inst = wgpu::Instance::new(desc);
    pollster::block_on(inst.enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::DX12))
        .iter()
        .map(|a| {
            let i = a.get_info();
            let l = a.limits();
            format!("{} | {:?} | {:?} | max storage binding {} MB | wg storage {} KB", i.name, i.backend, i.device_type, l.max_storage_buffer_binding_size >> 20, l.max_compute_workgroup_storage_size >> 10)
        })
        .collect()
}
