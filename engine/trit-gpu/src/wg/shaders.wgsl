// Trit WGSL kernels. Each kernel is cut out of this file at its marker line (two slashes, two at-signs, name) and compiled as its own
// module together with the prelude (everything before the first marker). Same formats as the CUDA kernels:
// G2 codes (2 bits, packing.py "2bit" layout) with fp16 scales whose sign bit = u4 group; int8 activations per
// 64-group in P16 order (ternary kernels) or per 32 in natural order (Q8/Q4 head), packed 4 per u32.
// DOT4 is replaced by the host: dot4I8Packed (native SDot / dot4add_i8packed where the adapter has it) or a
// plain i32 implementation.

struct Params { p0: u32, p1: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> P: Params;

fn dot4(a: u32, b: u32) -> i32 {
    DOT4
}
fn dot4_i32(a: u32, b: u32) -> i32 {
    let ai = bitcast<i32>(a);
    let bi = bitcast<i32>(b);
    return extractBits(ai, 0u, 8u) * extractBits(bi, 0u, 8u) + extractBits(ai, 8u, 8u) * extractBits(bi, 8u, 8u)
         + extractBits(ai, 16u, 8u) * extractBits(bi, 16u, 8u) + extractBits(ai, 24u, 8u) * extractBits(bi, 24u, 8u);
}
// fp16 #i of an array of packed pairs
fn h16(w: u32, i: u32) -> u32 {
    return (w >> ((i & 1u) * 16u)) & 0xffffu;
}
fn h2f(h: u32) -> f32 {
    return unpack2x16float(h).x;
}
fn round_away(v: f32) -> f32 {
    return sign(v) * floor(abs(v) + 0.5);
}
const M2: u32 = 0x03030303u;
const M4: u32 = 0x0F0F0F0Fu;
fn dot16(w: u32, x0: u32, x1: u32, x2: u32, x3: u32) -> i32 {
    return dot4(w & M2, x0) + dot4((w >> 2u) & M2, x1) + dot4((w >> 4u) & M2, x2) + dot4((w >> 6u) & M2, x3);
}

//@@ quant
// one workgroup (64 threads) per group of gs (32|64) values; p0 = gs, p1 = perm, p2 = number of groups,
// p3 = workgroups per row of the dispatch (groups are linearized x + y * p3)
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> xq: array<u32>;
@group(0) @binding(3) var<storage, read_write> sx: array<f32>;
@group(0) @binding(4) var<storage, read_write> sumq: array<i32>;
var<workgroup> rmax: array<f32, 64>;
var<workgroup> rsum: array<i32, 64>;
var<workgroup> qv: array<i32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) e: u32) {
    let g = wid.x + wid.y * P.p3;
    let gs = P.p0;
    let valid = g < P.p2;
    var v = 0.0;
    if (valid && e < gs) {
        v = x[g * gs + e];
    }
    rmax[e] = abs(v);
    workgroupBarrier();
    for (var o = 32u; o > 0u; o = o >> 1u) {
        if (e < o) {
            rmax[e] = max(rmax[e], rmax[e + o]);
        }
        workgroupBarrier();
    }
    let s = rmax[0] / 127.0;
    var inv = 0.0;
    if (s > 0.0) {
        inv = 1.0 / s;
    }
    let q = i32(clamp(round_away(v * inv), -127.0, 127.0));
    qv[e] = q;
    rsum[e] = q;
    workgroupBarrier();
    for (var o = 32u; o > 0u; o = o >> 1u) {
        if (e < o) {
            rsum[e] = rsum[e] + rsum[e + o];
        }
        workgroupBarrier();
    }
    if (valid && e < gs / 4u) {
        var w = 0u;
        for (var j = 0u; j < 4u; j++) {
            var src = 4u * e + j;
            if (P.p1 != 0u) {
                src = 16u * (e / 4u) + 4u * j + (e & 3u);
            }
            w = w | ((bitcast<u32>(qv[src]) & 0xffu) << (8u * j));
        }
        xq[g * gs / 4u + e] = w;
    }
    if (valid && e == 0u) {
        sx[g] = s;
        sumq[g] = rsum[0];
    }
}

//@@ g2_matvec
// 32 rows per 256-thread workgroup: 8 slots x 4 rows, 32 lanes per slot, lane = 64-group; the lane's x words
// are loaded once and reused for its 4 rows. p0 rows, p1 cols, p2 y offset, p3 workgroups per dispatch row
@group(0) @binding(1) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> sc: array<u32>;
@group(0) @binding(3) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sx: array<f32>;
@group(0) @binding(5) var<storage, read> sumq: array<i32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let rows = P.p0;
    let ng = P.p1 / 64u;
    let r0 = (wid.x + wid.y * P.p3) * 32u + (lid / 32u) * 4u;
    let lane = lid & 31u;
    var acc = vec4<f32>(0.0);
    for (var g = lane; g < ng; g += 32u) {
        let x0 = xq[g * 4u];
        let x1 = xq[g * 4u + 1u];
        let x2 = xq[g * 4u + 2u];
        let x3 = xq[g * 4u + 3u];
        let s = sx[g];
        let sq = sumq[g];
        for (var r = 0u; r < 4u; r++) {
            let row = min(r0 + r, rows - 1u);
            let wv = codes[row * ng + g];
            var S = dot16(wv.x, x0.x, x0.y, x0.z, x0.w);
            S += dot16(wv.y, x1.x, x1.y, x1.z, x1.w);
            S += dot16(wv.z, x2.x, x2.y, x2.z, x2.w);
            S += dot16(wv.w, x3.x, x3.y, x3.z, x3.w);
            let gi = row * ng + g;
            let h = h16(sc[gi / 2u], gi);
            let u4 = (h & 0x8000u) != 0u;
            let a = select(1, 2, u4);
            let b = select(-1, -3, u4);
            acc[r] += h2f(h & 0x7fffu) * s * f32(a * S + b * sq);
        }
    }
    for (var r = 0u; r < 4u; r++) {
        red[r * 256u + lid] = acc[r];
    }
    workgroupBarrier();
    for (var o = 16u; o > 0u; o = o >> 1u) {
        if (lane < o) {
            for (var r = 0u; r < 4u; r++) {
                red[r * 256u + lid] += red[r * 256u + lid + o];
            }
        }
        workgroupBarrier();
    }
    if (lane < 4u && r0 + lane < rows) {
        y[P.p2 + r0 + lane] = red[lane * 256u + lid - lane];
    }
}

//@@ g2_batch
// verify / prompt batch on shader cores: weights read once for up to 16 tokens. p0 rows, p1 cols, p2 ntok,
// p3 workgroups per dispatch row, p4 first token. y[tok * rows + row]
@group(0) @binding(1) var<storage, read> codes: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<u32>;
@group(0) @binding(3) var<storage, read> xq: array<u32>;
@group(0) @binding(4) var<storage, read> sx: array<f32>;
@group(0) @binding(5) var<storage, read> sumq: array<i32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 4096>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let rows = P.p0;
    let ng = P.p1 / 64u;
    let wpt = P.p1 / 4u;
    let ntok = P.p2;
    let row = (wid.x + wid.y * P.p3) * 8u + lid / 32u;
    let lane = lid & 31u;
    var acc: array<f32, 16>;
    for (var t = 0u; t < 16u; t++) {
        acc[t] = 0.0;
    }
    if (row < rows) {
        for (var g = lane; g < ng; g += 32u) {
            let wb = (row * ng + g) * 4u;
            let w0 = codes[wb];
            let w1 = codes[wb + 1u];
            let w2 = codes[wb + 2u];
            let w3 = codes[wb + 3u];
            let gi = row * ng + g;
            let h = h16(sc[gi / 2u], gi);
            let u4 = (h & 0x8000u) != 0u;
            let a = select(1, 2, u4);
            let b = select(-1, -3, u4);
            let al = h2f(h & 0x7fffu);
            for (var t = 0u; t < ntok; t++) {
                let tt = P.p4 + t;
                let xb = tt * wpt + g * 16u;
                var S = dot16(w0, xq[xb], xq[xb + 1u], xq[xb + 2u], xq[xb + 3u]);
                S += dot16(w1, xq[xb + 4u], xq[xb + 5u], xq[xb + 6u], xq[xb + 7u]);
                S += dot16(w2, xq[xb + 8u], xq[xb + 9u], xq[xb + 10u], xq[xb + 11u]);
                S += dot16(w3, xq[xb + 12u], xq[xb + 13u], xq[xb + 14u], xq[xb + 15u]);
                acc[t] += al * sx[tt * ng + g] * f32(a * S + b * sumq[tt * ng + g]);
            }
        }
    }
    for (var t = 0u; t < 16u; t++) {
        red[t * 256u + lid] = acc[t];
    }
    workgroupBarrier();
    for (var o = 16u; o > 0u; o = o >> 1u) {
        if (lane < o) {
            for (var t = 0u; t < ntok; t++) {
                red[t * 256u + lid] += red[t * 256u + lid + o];
            }
        }
        workgroupBarrier();
    }
    if (lane < ntok && row < rows) {
        y[(P.p4 + lane) * rows + row] = red[lane * 256u + lid - lane];
    }
}

//@@ q8_matvec
// Q8 head part: int8 weights packed in u32, f32 d per 32. p0 rows, p1 cols, p2 y offset, p3 wg per dispatch row
@group(0) @binding(1) var<storage, read> w: array<u32>;
@group(0) @binding(2) var<storage, read> d: array<f32>;
@group(0) @binding(3) var<storage, read> xq: array<u32>;
@group(0) @binding(4) var<storage, read> sx: array<f32>;
@group(0) @binding(5) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let rows = P.p0;
    let nb = P.p1 / 32u;
    let row = (wid.x + wid.y * P.p3) * 8u + lid / 32u;
    let lane = lid & 31u;
    var acc = 0.0;
    if (row < rows) {
        for (var b = lane; b < nb; b += 32u) {
            let wb = (row * nb + b) * 8u;
            var S = 0;
            for (var i = 0u; i < 8u; i++) {
                S += dot4(w[wb + i], xq[P.p4 + b * 8u + i]);
            }
            acc += d[row * nb + b] * sx[P.p5 + b] * f32(S);
        }
    }
    red[lid] = acc;
    workgroupBarrier();
    for (var o = 16u; o > 0u; o = o >> 1u) {
        if (lane < o) {
            red[lid] += red[lid + o];
        }
        workgroupBarrier();
    }
    if (lane == 0u && row < rows) {
        y[P.p2 + row] = red[lid];
    }
}

//@@ q4_batch
// Q4_0 head part for up to 16 tokens (ntok = 1 is the decode matvec). Nibbles as llama.cpp Q4_0, fp16 d per 32.
// p0 rows (of this part), p1 cols, p2 ntok, p3 wg per dispatch row, p4 row offset of the part, p5 total rows,
// p6 first token
@group(0) @binding(1) var<storage, read> qs: array<u32>;
@group(0) @binding(2) var<storage, read> d: array<u32>;
@group(0) @binding(3) var<storage, read> xq: array<u32>;
@group(0) @binding(4) var<storage, read> sx: array<f32>;
@group(0) @binding(5) var<storage, read> sumq: array<i32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 4096>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let rows = P.p0;
    let nb = P.p1 / 32u;
    let wpt = P.p1 / 4u;
    let ntok = P.p2;
    let row = (wid.x + wid.y * P.p3) * 8u + lid / 32u;
    let lane = lid & 31u;
    var acc: array<f32, 16>;
    for (var t = 0u; t < 16u; t++) {
        acc[t] = 0.0;
    }
    if (row < rows) {
        for (var b = lane; b < nb; b += 32u) {
            let wb = (row * nb + b) * 4u;
            let q0 = qs[wb];
            let q1 = qs[wb + 1u];
            let q2 = qs[wb + 2u];
            let q3 = qs[wb + 3u];
            let bi = row * nb + b;
            let dd = h2f(h16(d[bi / 2u], bi));
            for (var t = 0u; t < ntok; t++) {
                let tt = P.p6 + t;
                let xb = tt * wpt + b * 8u;
                let S = dot4(q0 & M4, xq[xb]) + dot4(q1 & M4, xq[xb + 1u]) + dot4(q2 & M4, xq[xb + 2u]) + dot4(q3 & M4, xq[xb + 3u])
                      + dot4((q0 >> 4u) & M4, xq[xb + 4u]) + dot4((q1 >> 4u) & M4, xq[xb + 5u])
                      + dot4((q2 >> 4u) & M4, xq[xb + 6u]) + dot4((q3 >> 4u) & M4, xq[xb + 7u]);
                acc[t] += dd * sx[tt * nb + b] * f32(S - 8 * sumq[tt * nb + b]);
            }
        }
    }
    for (var t = 0u; t < 16u; t++) {
        red[t * 256u + lid] = acc[t];
    }
    workgroupBarrier();
    for (var o = 16u; o > 0u; o = o >> 1u) {
        if (lane < o) {
            for (var t = 0u; t < ntok; t++) {
                red[t * 256u + lid] += red[t * 256u + lid + o];
            }
        }
        workgroupBarrier();
    }
    if (lane < ntok && row < rows) {
        y[(P.p6 + lane) * P.p5 + P.p4 + row] = red[lane * 256u + lid - lane];
    }
}

//@@ chunk_max
// p0 = n (per token), p1 = number of 64-chunks; dispatch (ceil(nch/256), ntok)
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> cmax: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let c = wid.x * 256u + lid;
    let n = P.p0;
    if (c >= P.p1) {
        return;
    }
    var m = bitcast<f32>(0xff800000u);
    for (var e = c * 64u; e < min(n, c * 64u + 64u); e++) {
        let v = y[wid.y * n + e];
        if (v == v) {
            m = max(m, v);
        }
    }
    cmax[wid.y * P.p1 + c] = m;
}

//@@ topk_select
// per token (workgroup id) top-64 of y: T = 64th largest chunk max (bitwise search), the 64 best chunks hold a
// valid top-64; their 4096 elements -> 64th largest key (bitwise search) -> collect > K2 then ties -> sort 64.
// p0 = n, p1 = nch (<= 4096)
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> cmax: array<f32>;
@group(0) @binding(3) var<storage, read_write> oi: array<u32>;
@group(0) @binding(4) var<storage, read_write> ov: array<f32>;
var<workgroup> cnt: atomic<u32>;
var<workgroup> cc: atomic<u32>;
var<workgroup> chunks: array<u32, 64>;
var<workgroup> sv: array<f32, 64>;
var<workgroup> si: array<u32, 64>;
fn fkey(f: f32) -> u32 {
    if (f != f) {
        return 0u;
    }
    let b = bitcast<u32>(f);
    return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}
fn before(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    return va > vb || (va == vb && ia < ib);
}
// 64th largest of the keys held by the workgroup (16 per thread, count valid)
fn kth(keys: ptr<function, array<u32, 16>>, nk: u32, lid: u32) -> u32 {
    var K = 0u;
    for (var bit = 31; bit >= 0; bit--) {
        let cand = K | (1u << u32(bit));
        var c = 0u;
        for (var q = 0u; q < nk; q++) {
            c += select(0u, 1u, (*keys)[q] >= cand);
        }
        if (lid == 0u) {
            atomicStore(&cc, 0u);
        }
        workgroupBarrier();
        atomicAdd(&cc, c);
        workgroupBarrier();
        if (atomicLoad(&cc) >= 64u) {
            K = cand;
        }
        workgroupBarrier();
    }
    return K;
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let n = P.p0;
    let nch = P.p1;
    let t = wid.x;
    var keys: array<u32, 16>;
    var nk = 0u;
    for (var i = lid; i < nch; i += 256u) {
        keys[nk] = fkey(cmax[t * nch + i]);
        nk++;
    }
    if (lid < 64u) {
        chunks[lid] = 0xffffffffu;
    }
    let K = kth(&keys, nk, lid);
    if (lid == 0u) {
        atomicStore(&cnt, 0u);
    }
    workgroupBarrier();
    for (var q = 0u; q < nk; q++) {
        if (keys[q] > K) {
            chunks[atomicAdd(&cnt, 1u)] = lid + q * 256u;
        }
    }
    workgroupBarrier();
    for (var q = 0u; q < nk; q++) {
        if (keys[q] == K) {
            let p = atomicAdd(&cnt, 1u);
            if (p < 64u) {
                chunks[p] = lid + q * 256u;
            }
        }
    }
    workgroupBarrier();
    // the 64 x 64 candidate elements, 16 per thread: element i = lid + 256 q
    var ek: array<u32, 16>;
    for (var q = 0u; q < 16u; q++) {
        let i = lid + 256u * q;
        let c = chunks[i / 64u];
        let e = c * 64u + (i & 63u);
        ek[q] = 0u;
        if (c < nch && e < n) {
            ek[q] = fkey(y[t * n + e]);
        }
    }
    let K2 = kth(&ek, 16u, lid);
    if (lid == 0u) {
        atomicStore(&cnt, 0u);
    }
    workgroupBarrier();
    for (var q = 0u; q < 16u; q++) {
        if (ek[q] > K2) {
            let i = lid + 256u * q;
            let e = chunks[i / 64u] * 64u + (i & 63u);
            let p = atomicAdd(&cnt, 1u);
            sv[p] = y[t * n + e];
            si[p] = e;
        }
    }
    workgroupBarrier();
    for (var q = 0u; q < 16u; q++) {
        if (ek[q] == K2) {
            let i = lid + 256u * q;
            let c = chunks[i / 64u];
            let e = c * 64u + (i & 63u);
            if (c < nch && e < n) {
                let p = atomicAdd(&cnt, 1u);
                if (p < 64u) {
                    sv[p] = y[t * n + e];
                    si[p] = e;
                }
            }
        }
    }
    workgroupBarrier();
    // bitonic sort of 64, descending
    for (var k = 2u; k <= 64u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            if (lid < 64u) {
                let i = lid;
                let ixj = i ^ j;
                if (ixj > i) {
                    let desc = (i & k) == 0u;
                    let a = sv[i];
                    let b = sv[ixj];
                    let ia = si[i];
                    let ib = si[ixj];
                    let sw = select(before(a, ia, b, ib), before(b, ib, a, ia), desc);
                    if (sw) {
                        sv[i] = b;
                        sv[ixj] = a;
                        si[i] = ib;
                        si[ixj] = ia;
                    }
                }
            }
            workgroupBarrier();
        }
    }
    if (lid < 64u) {
        oi[t * 64u + lid] = si[lid];
        ov[t * 64u + lid] = sv[lid];
    }
}

//@@ rescore_q8
// per token (workgroup id): Q8 rows of the 64 candidates (head split in <= 4 parts of p2 rows), write into y,
// sort by rescored value. p0 = cols, p1 = rows (total), p2 = rows per part, p3 = k
@group(0) @binding(1) var<storage, read> cand: array<u32>;
@group(0) @binding(2) var<storage, read> w0: array<u32>;
@group(0) @binding(3) var<storage, read> w1: array<u32>;
@group(0) @binding(4) var<storage, read> w2: array<u32>;
@group(0) @binding(5) var<storage, read> w3: array<u32>;
@group(0) @binding(6) var<storage, read> d: array<f32>;
@group(0) @binding(7) var<storage, read> xq: array<u32>;
@group(0) @binding(8) var<storage, read> sx: array<f32>;
@group(0) @binding(9) var<storage, read_write> y: array<f32>;
@group(0) @binding(10) var<storage, read_write> oi: array<u32>;
@group(0) @binding(11) var<storage, read_write> ov: array<f32>;
var<workgroup> red: array<f32, 256>;
var<workgroup> sv: array<f32, 64>;
var<workgroup> si: array<u32, 64>;
fn wget(part: u32, i: u32) -> u32 {
    switch part {
        case 0u: { return w0[i]; }
        case 1u: { return w1[i]; }
        case 2u: { return w2[i]; }
        default: { return w3[i]; }
    }
}
fn before(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    return va > vb || (va == vb && ia < ib);
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let cols = P.p0;
    let rows = P.p1;
    let nb = cols / 32u;
    let t = wid.x;
    let sub = lid / 32u;
    let lane = lid & 31u;
    for (var r0 = 0u; r0 < 64u; r0 += 8u) {
        let c = r0 + sub;
        let row = cand[t * 64u + c];
        var acc = 0.0;
        if (c < P.p3 && row < rows) {
            let part = row / P.p2;
            let lr = row % P.p2;
            for (var b = lane; b < nb; b += 32u) {
                let wb = (lr * nb + b) * 8u;
                var S = 0;
                for (var i = 0u; i < 8u; i++) {
                    S += dot4(wget(part, wb + i), xq[t * (cols / 4u) + b * 8u + i]);
                }
                acc += d[row * nb + b] * sx[t * nb + b] * f32(S);
            }
        }
        red[lid] = acc;
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) {
                red[lid] += red[lid + o];
            }
            workgroupBarrier();
        }
        if (lane == 0u) {
            if (c < P.p3 && row < rows) {
                y[t * rows + row] = red[lid];
                sv[c] = red[lid];
                si[c] = row;
            } else {
                sv[c] = bitcast<f32>(0xff800000u);
                si[c] = 0xffffffffu;
            }
        }
        workgroupBarrier();
    }
    for (var k = 2u; k <= 64u; k = k << 1u) {
        for (var j = k >> 1u; j > 0u; j = j >> 1u) {
            if (lid < 64u) {
                let i = lid;
                let ixj = i ^ j;
                if (ixj > i) {
                    let desc = (i & k) == 0u;
                    let a = sv[i];
                    let b = sv[ixj];
                    let ia = si[i];
                    let ib = si[ixj];
                    let sw = select(before(a, ia, b, ib), before(b, ib, a, ia), desc);
                    if (sw) {
                        sv[i] = b;
                        sv[ixj] = a;
                        si[i] = ib;
                        si[ixj] = ia;
                    }
                }
            }
            workgroupBarrier();
        }
    }
    if (lid < 64u) {
        oi[t * 64u + lid] = si[lid];
        ov[t * 64u + lid] = sv[lid];
    }
}

//@@ hadamard
// one 256-thread workgroup per token: H12^T mix, FWHT-512 per row, * s/sqrt(6144). Needs 24 KB workgroup memory.
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> ss: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<storage, read> h12: array<i32>;
var<workgroup> a: array<f32, 6144>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let base = wid.x * 6144u + P.p0 * 0u; // P referenced so the auto layout keeps binding 0
    for (var jj = 0u; jj < 2u; jj++) {
        let j = lid + 256u * jj;
        var v: array<f32, 12>;
        for (var i = 0u; i < 12u; i++) {
            v[i] = u[base + i * 512u + j];
        }
        for (var ip = 0u; ip < 12u; ip++) {
            var s = 0.0;
            for (var i = 0u; i < 12u; i++) {
                s += select(-v[i], v[i], h12[i * 12u + ip] > 0);
            }
            a[ip * 512u + j] = s;
        }
    }
    workgroupBarrier();
    for (var h = 1u; h < 512u; h = h << 1u) {
        for (var k = 0u; k < 12u; k++) {
            let bidx = lid + 256u * k;
            let r = bidx >> 8u;
            let b = bidx & 255u;
            let i0 = r * 512u + (b / h) * 2u * h + (b % h);
            let x0 = a[i0];
            let x1 = a[i0 + h];
            a[i0] = x0 + x1;
            a[i0 + h] = x0 - x1;
        }
        workgroupBarrier();
    }
    for (var k = 0u; k < 24u; k++) {
        let e = lid + 256u * k;
        outp[base + e] = a[e] * ss[e];
    }
}

//@@ small_op
// stand-in for norm / rope / attention / swiglu / residual kernels in the projection. p0 = n
@group(0) @binding(1) var<storage, read_write> yy: array<f32>;
@group(0) @binding(2) var<storage, read> xx: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < P.p0) {
        yy[gid.x] = yy[gid.x] * 0.5 + xx[gid.x];
    }
}

//@@ add_rmsnorm
// x[t] += delta[t] (p2 != 0), h[wid.x] = rmsnorm(x[t]) * w; t = p1 + wid.x. p0 = d, p3 = eps (f32 bits)
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read> delta: array<f32>;
@group(0) @binding(3) var<storage, read> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> h: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let d = P.p0;
    let t = P.p1 + wid.x;
    var ss = 0.0;
    for (var i = lid; i < d; i += 256u) {
        var v = x[t * d + i];
        if (P.p2 != 0u) {
            v += delta[t * d + i];
            x[t * d + i] = v;
        }
        ss += v * v;
    }
    red[lid] = ss;
    workgroupBarrier();
    for (var o = 128u; o > 0u; o = o >> 1u) {
        if (lid < o) {
            red[lid] += red[lid + o];
        }
        workgroupBarrier();
    }
    let r = 1.0 / sqrt(red[0] / f32(d) + bitcast<f32>(P.p3));
    for (var i = lid; i < d; i += 256u) {
        h[wid.x * d + i] = x[t * d + i] * r * w[i];
    }
}

//@@ qk_rope_kv
// dispatch (n, nh + 2 nkv), workgroup = hd = 128. p0 R, p1 nh, p2 nkv, p3 eps bits, p4 pos0
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> qn: array<f32>;
@group(0) @binding(3) var<storage, read> kn: array<f32>;
@group(0) @binding(4) var<storage, read> cs: array<f32>;
@group(0) @binding(5) var<storage, read> sn: array<f32>;
@group(0) @binding(6) var<storage, read_write> qo: array<f32>;
@group(0) @binding(7) var<storage, read_write> kc: array<f32>;
@group(0) @binding(8) var<storage, read_write> vc: array<f32>;
var<workgroup> v: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let hd = 128u;
    let t = wid.x;
    let slot = wid.y;
    let nh = P.p1;
    let nkv = P.p2;
    let qd = nh * hd;
    let kvd = nkv * hd;
    let yb = t * P.p0;
    let pos = P.p4 + t;
    let isv = slot >= nh + nkv;
    let isq = slot < nh;
    var hh = slot;
    if (!isq) {
        hh = slot - nh;
    }
    if (isv) {
        hh = slot - nh - nkv;
    }
    var x = 0.0;
    if (isq) {
        x = y[yb + hh * hd + i];
    } else if (isv) {
        x = y[yb + qd + kvd + hh * hd + i];
    } else {
        x = y[yb + qd + hh * hd + i];
    }
    red[i] = x * x;
    workgroupBarrier();
    for (var o = 64u; o > 0u; o = o >> 1u) {
        if (i < o) {
            red[i] += red[i + o];
        }
        workgroupBarrier();
    }
    let r = 1.0 / sqrt(red[0] / f32(hd) + bitcast<f32>(P.p3));
    var wv = 1.0;
    if (isq) {
        wv = qn[i];
    } else {
        wv = kn[i];
    }
    v[i] = x * r * wv;
    workgroupBarrier();
    if (isv) {
        vc[pos * kvd + hh * hd + i] = x;
        return;
    }
    let half = hd / 2u;
    var o = 0.0;
    if (i < half) {
        o = v[i] * cs[t * half + i] - v[i + half] * sn[t * half + i];
    } else {
        let j = i - half;
        o = v[i] * cs[t * half + j] + v[j] * sn[t * half + j];
    }
    if (isq) {
        qo[t * qd + hh * hd + i] = o;
    } else {
        kc[pos * kvd + hh * hd + i] = o;
    }
}

//@@ attention
// causal GQA attention, dispatch (nh, n), workgroup = hd = 128; <= 7680 positions. p0 nh, p1 nkv, p2 pos0, p3 scale bits
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> kc: array<f32>;
@group(0) @binding(3) var<storage, read> vc: array<f32>;
@group(0) @binding(4) var<storage, read_write> outp: array<f32>;
var<workgroup> sc: array<f32, 7680>;
var<workgroup> qs: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let hd = 128u;
    let h = wid.x;
    let t = wid.y;
    let nh = P.p0;
    let nkv = P.p1;
    let kvh = h / (nh / nkv);
    let qd = nh * hd;
    let kvd = nkv * hd;
    let np = P.p2 + t + 1u;
    let scale = bitcast<f32>(P.p3);
    qs[i] = q[t * qd + h * hd + i];
    workgroupBarrier();
    var mx = bitcast<f32>(0xff800000u);
    for (var p = i; p < np; p += hd) {
        let kb = p * kvd + kvh * hd;
        var a = 0.0;
        for (var k = 0u; k < hd; k++) {
            a += qs[k] * kc[kb + k];
        }
        a *= scale;
        sc[p] = a;
        mx = max(mx, a);
    }
    red[i] = mx;
    workgroupBarrier();
    for (var o = 64u; o > 0u; o = o >> 1u) {
        if (i < o) {
            red[i] = max(red[i], red[i + o]);
        }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var sum = 0.0;
    for (var p = i; p < np; p += hd) {
        let e = exp(sc[p] - m);
        sc[p] = e;
        sum += e;
    }
    red[i] = sum;
    workgroupBarrier();
    for (var o = 64u; o > 0u; o = o >> 1u) {
        if (i < o) {
            red[i] += red[i + o];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / red[0];
    var acc = 0.0;
    for (var p = 0u; p < np; p++) {
        acc += sc[p] * vc[p * kvd + kvh * hd + i];
    }
    outp[t * qd + h * hd + i] = acc * inv;
}

//@@ swiglu
// out[t*ff + j] = silu(y[t*2ff + j]) * y[t*2ff + ff + j]; p0 = ff, p1 = n*ff
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = gid.x + gid.y * nw.x * 256u;
    if (i >= P.p1) {
        return;
    }
    let t = i / P.p0;
    let j = i % P.p0;
    let g = y[t * 2u * P.p0 + j];
    outp[i] = g / (1.0 + exp(-g)) * y[t * 2u * P.p0 + P.p0 + j];
}

//@@ q4_mv
// Q4_0 decode matvec, 32 rows per workgroup (8 slots x 4 rows), lane = 32-block, x reused for 4 rows.
// p0 rows (part), p1 cols, p3 wg per dispatch row, p4 row offset of the part, p6 token, p5 total rows
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> d: array<u32>;
@group(0) @binding(3) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sx: array<f32>;
@group(0) @binding(5) var<storage, read> sumq: array<i32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let rows = P.p0;
    let nb = P.p1 / 32u;
    let r0 = (wid.x + wid.y * P.p3) * 32u + (lid / 32u) * 4u;
    let lane = lid & 31u;
    let tt = P.p6;
    var acc = vec4<f32>(0.0);
    for (var b = lane; b < nb; b += 32u) {
        let xa = xq[(tt * P.p1 / 4u + b * 8u) / 4u];
        let xb = xq[(tt * P.p1 / 4u + b * 8u) / 4u + 1u];
        let s = sx[tt * nb + b];
        let sq = sumq[tt * nb + b];
        for (var r = 0u; r < 4u; r++) {
            let row = min(r0 + r, rows - 1u);
            let w = qs[row * nb + b];
            let bi = row * nb + b;
            let S = dot4(w.x & M4, xa.x) + dot4(w.y & M4, xa.y) + dot4(w.z & M4, xa.z) + dot4(w.w & M4, xa.w)
                  + dot4((w.x >> 4u) & M4, xb.x) + dot4((w.y >> 4u) & M4, xb.y)
                  + dot4((w.z >> 4u) & M4, xb.z) + dot4((w.w >> 4u) & M4, xb.w);
            acc[r] += h2f(h16(d[bi / 2u], bi)) * s * f32(S - 8 * sq);
        }
    }
    for (var r = 0u; r < 4u; r++) {
        red[r * 256u + lid] = acc[r];
    }
    workgroupBarrier();
    for (var o = 16u; o > 0u; o = o >> 1u) {
        if (lane < o) {
            for (var r = 0u; r < 4u; r++) {
                red[r * 256u + lid] += red[r * 256u + lid + o];
            }
        }
        workgroupBarrier();
    }
    if (lane < 4u && r0 + lane < rows) {
        y[tt * P.p5 + P.p4 + r0 + lane] = red[lane * 256u + lid - lane];
    }
}

//@@ g2_batch4
// batched product, 32 rows per workgroup (8 slots x 4 rows), up to 8 tokens; weights of a (group, 4 rows) are
// loaded once and used for all tokens, x words of a token are shared by the 4 rows.
// p0 rows, p1 cols, p2 ntok (<= 8), p3 wg per dispatch row, p4 first token
@group(0) @binding(1) var<storage, read> codes: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> sc: array<u32>;
@group(0) @binding(3) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sx: array<f32>;
@group(0) @binding(5) var<storage, read> sumq: array<i32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let rows = P.p0;
    let ng = P.p1 / 64u;
    let ntok = P.p2;
    let r0 = (wid.x + wid.y * P.p3) * 32u + (lid / 32u) * 4u;
    let lane = lid & 31u;
    var acc: array<vec4<f32>, 8>;
    for (var t = 0u; t < 8u; t++) {
        acc[t] = vec4<f32>(0.0);
    }
    for (var g = lane; g < ng; g += 32u) {
        var w: array<vec4<u32>, 4>;
        var al = vec4<f32>(0.0);
        var aa = vec4<i32>(0);
        var bb = vec4<i32>(0);
        for (var r = 0u; r < 4u; r++) {
            let row = min(r0 + r, rows - 1u);
            w[r] = codes[row * ng + g];
            let gi = row * ng + g;
            let h = h16(sc[gi / 2u], gi);
            let u4 = (h & 0x8000u) != 0u;
            aa[r] = select(1, 2, u4);
            bb[r] = select(-1, -3, u4);
            al[r] = h2f(h & 0x7fffu);
        }
        for (var t = 0u; t < ntok; t++) {
            let tt = P.p4 + t;
            let xb = tt * (P.p1 / 16u) + g * 4u;
            let x0 = xq[xb];
            let x1 = xq[xb + 1u];
            let x2 = xq[xb + 2u];
            let x3 = xq[xb + 3u];
            let s = sx[tt * ng + g];
            let sq = sumq[tt * ng + g];
            var v = vec4<f32>(0.0);
            for (var r = 0u; r < 4u; r++) {
                var S = dot16(w[r].x, x0.x, x0.y, x0.z, x0.w);
                S += dot16(w[r].y, x1.x, x1.y, x1.z, x1.w);
                S += dot16(w[r].z, x2.x, x2.y, x2.z, x2.w);
                S += dot16(w[r].w, x3.x, x3.y, x3.z, x3.w);
                v[r] = al[r] * s * f32(aa[r] * S + bb[r] * sq);
            }
            acc[t] += v;
        }
    }
    for (var t = 0u; t < ntok; t++) {
        for (var r = 0u; r < 4u; r++) {
            red[r * 256u + lid] = acc[t][r];
        }
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) {
                for (var r = 0u; r < 4u; r++) {
                    red[r * 256u + lid] += red[r * 256u + lid + o];
                }
            }
            workgroupBarrier();
        }
        if (lane < 4u && r0 + lane < rows) {
            y[(P.p4 + t) * rows + r0 + lane] = red[lane * 256u + lid - lane];
        }
        workgroupBarrier();
    }
}

//@@ q4_batch4
// Q4_0 screen for up to 8 tokens, 32 rows per workgroup (8 slots x 4 rows). p0 rows (part), p1 cols, p2 ntok,
// p3 wg per dispatch row, p4 row offset of the part, p5 total rows, p6 first token
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> d: array<u32>;
@group(0) @binding(3) var<storage, read> xq: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> sx: array<f32>;
@group(0) @binding(5) var<storage, read> sumq: array<i32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
var<workgroup> red: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let rows = P.p0;
    let nb = P.p1 / 32u;
    let ntok = P.p2;
    let r0 = (wid.x + wid.y * P.p3) * 32u + (lid / 32u) * 4u;
    let lane = lid & 31u;
    var acc: array<vec4<f32>, 8>;
    for (var t = 0u; t < 8u; t++) {
        acc[t] = vec4<f32>(0.0);
    }
    for (var b = lane; b < nb; b += 32u) {
        var w: array<vec4<u32>, 4>;
        var dd = vec4<f32>(0.0);
        for (var r = 0u; r < 4u; r++) {
            let row = min(r0 + r, rows - 1u);
            w[r] = qs[row * nb + b];
            let bi = row * nb + b;
            dd[r] = h2f(h16(d[bi / 2u], bi));
        }
        for (var t = 0u; t < ntok; t++) {
            let tt = P.p6 + t;
            let xi = (tt * P.p1 / 4u + b * 8u) / 4u;
            let xa = xq[xi];
            let xb = xq[xi + 1u];
            let s = sx[tt * nb + b];
            let sq = sumq[tt * nb + b];
            var v = vec4<f32>(0.0);
            for (var r = 0u; r < 4u; r++) {
                let q = w[r];
                let S = dot4(q.x & M4, xa.x) + dot4(q.y & M4, xa.y) + dot4(q.z & M4, xa.z) + dot4(q.w & M4, xa.w)
                      + dot4((q.x >> 4u) & M4, xb.x) + dot4((q.y >> 4u) & M4, xb.y)
                      + dot4((q.z >> 4u) & M4, xb.z) + dot4((q.w >> 4u) & M4, xb.w);
                v[r] = dd[r] * s * f32(S - 8 * sq);
            }
            acc[t] += v;
        }
    }
    for (var t = 0u; t < ntok; t++) {
        for (var r = 0u; r < 4u; r++) {
            red[r * 256u + lid] = acc[t][r];
        }
        workgroupBarrier();
        for (var o = 16u; o > 0u; o = o >> 1u) {
            if (lane < o) {
                for (var r = 0u; r < 4u; r++) {
                    red[r * 256u + lid] += red[r * 256u + lid + o];
                }
            }
            workgroupBarrier();
        }
        if (lane < 4u && r0 + lane < rows) {
            y[(P.p6 + t) * P.p5 + P.p4 + r0 + lane] = red[lane * 256u + lid - lane];
        }
        workgroupBarrier();
    }
}
