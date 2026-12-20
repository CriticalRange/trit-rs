//! Loader for engine/trit-rs/testdata/<name>/ written by converter/export_kernel_tests.py
//! (raw little-endian arrays + header.json; see that script's docstring for the file list).

use crate::formats::*;
use std::path::{Path, PathBuf};

pub struct TestMatrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub p0: f64,
    pub scales: Vec<u16>,
    pub codes: Vec<i8>,
    pub trit5: Trit5,
    pub twobit: TwoBit,
    pub bitmap: Bitmap,
    pub x: Vec<f32>,
    pub y_ref: Vec<f64>,
    pub f32w: F32Mat,
    pub q8: Q8,
    pub y_q8_ref: Vec<f64>,
}

pub fn testdata_dir() -> PathBuf {
    if let Ok(d) = std::env::var("TRIT_TESTDATA") {
        return PathBuf::from(d);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("testdata")
}

fn bytes(dir: &Path, f: &str) -> Vec<u8> {
    std::fs::read(dir.join(f)).unwrap_or_else(|e| panic!("{}: {e} (run python converter/export_kernel_tests.py)", dir.join(f).display()))
}
fn cast<T: Copy + Default, const N: usize>(b: &[u8], conv: fn([u8; N]) -> T) -> Vec<T> {
    assert_eq!(b.len() % N, 0);
    b.chunks_exact(N).map(|c| conv(c.try_into().unwrap())).collect()
}

impl TestMatrix {
    pub fn load(name: &str) -> TestMatrix {
        let dir = testdata_dir().join(name);
        let h = String::from_utf8(bytes(&dir, "header.json")).expect("header.json utf8");
        let u = |k: &str| json_num(&h, k).unwrap_or_else(|| panic!("header field {k}")) as usize;
        let (rows, cols) = (u("rows"), u("cols"));
        assert_eq!(u("pc"), cols, "padded cols unsupported");
        assert_eq!(u("group"), GROUP);
        let scales = cast(&bytes(&dir, "scales_f16.bin"), u16::from_le_bytes);
        assert_eq!(scales.len(), rows * cols / GROUP);
        let codes = bytes(&dir, "codes_i8.bin").into_iter().map(|b| b as i8).collect();
        let trit5 = Trit5::new(rows, cols, bytes(&dir, "trit5.bin"));
        let twobit = TwoBit::new(rows, cols, bytes(&dir, "2bit.bin"));
        let bitmap = Bitmap::new(
            rows,
            cols,
            u("bitmap_sb"),
            bytes(&dir, "bitmap_bitmap.bin"),
            bytes(&dir, "bitmap_signs.bin"),
            cast(&bytes(&dir, "bitmap_sb_off.bin"), u32::from_le_bytes),
        );
        let x = cast(&bytes(&dir, "x.bin"), f32::from_le_bytes);
        let y_ref = cast(&bytes(&dir, "y_ref.bin"), f64::from_le_bytes);
        let f32w = F32Mat::new(rows, cols, cast(&bytes(&dir, "w_f32.bin"), f32::from_le_bytes));
        let q8 = Q8::new(
            rows,
            cols,
            bytes(&dir, "q8_w.bin").into_iter().map(|b| b as i8).collect(),
            cast(&bytes(&dir, "q8_scales.bin"), f32::from_le_bytes),
        );
        let y_q8_ref = cast(&bytes(&dir, "y_q8_ref.bin"), f64::from_le_bytes);
        TestMatrix {
            name: name.to_string(),
            rows,
            cols,
            p0: json_num(&h, "p0").unwrap_or(f64::NAN),
            scales,
            codes,
            trit5,
            twobit,
            bitmap,
            x,
            y_ref,
            f32w,
            q8,
            y_q8_ref,
        }
    }
}

/// Value of a top-level numeric field `"key": <number>` in our flat header.json (no JSON crate needed).
pub fn json_num(s: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\":");
    let i = s.find(&pat)? + pat.len();
    let rest = s[i..].trim_start();
    let end = rest.find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c))).unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// ||a - b|| / ||b||
pub fn rel_l2(a: &[f32], b: &[f64]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &r) in a.iter().zip(b) {
        num += (x as f64 - r).powi(2);
        den += r * r;
    }
    (num / den).sqrt()
}
/// max |a - b| / rms(b)
pub fn max_rel(a: &[f32], b: &[f64]) -> f64 {
    let rms = (b.iter().map(|v| v * v).sum::<f64>() / b.len() as f64).sqrt();
    a.iter().zip(b).map(|(&x, &r)| (x as f64 - r).abs()).fold(0.0, f64::max) / rms
}

/// Output-head test data from converter/head_export.py (testdata/head/).
pub struct HeadData {
    pub rows: usize,
    pub cols: usize,
    pub n_x: usize,
    pub x: Vec<f32>,
    pub q8: Q8,
    pub q4: crate::head::Q4,
    pub q2: crate::head::Q2A,
    pub tern: TwoBit,
    pub tern_s: Vec<u16>,
    /// reference logits (n_x * rows) for "q8", "q4", "q2", "tern", "f32"
    pub refs: std::collections::HashMap<&'static str, Vec<f64>>,
}

impl HeadData {
    pub fn available() -> bool {
        testdata_dir().join("head").join("header.json").exists()
    }
    pub fn load() -> HeadData {
        let dir = testdata_dir().join("head");
        let h = String::from_utf8(bytes(&dir, "header.json")).unwrap();
        let u = |k: &str| json_num(&h, k).unwrap() as usize;
        let (rows, cols, n_x) = (u("rows"), u("cols"), u("n_x"));
        let u16s = |f: &str| cast(&bytes(&dir, f), u16::from_le_bytes);
        let q8 = Q8::new(rows, cols, bytes(&dir, "q8_w.bin").into_iter().map(|b| b as i8).collect(), cast(&bytes(&dir, "q8_d.bin"), f32::from_le_bytes));
        let q4 = crate::head::Q4::new(rows, cols, bytes(&dir, "q4_qs.bin"), u16s("q4_d.bin"), None);
        let q2 = crate::head::Q2A::new(rows, cols, bytes(&dir, "q2_data.bin"), u16s("q2_d.bin"), u16s("q2_m.bin"));
        let tern = TwoBit::new(rows, cols, bytes(&dir, "tern_data.bin"));
        let tern_s = u16s("tern_s.bin");
        let mut refs = std::collections::HashMap::new();
        for k in ["q8", "q4", "q2", "tern", "f32"] {
            refs.insert(k, cast(&bytes(&dir, &format!("y_{k}.bin")), f64::from_le_bytes));
        }
        HeadData { rows, cols, n_x, x: cast(&bytes(&dir, "x.bin"), f32::from_le_bytes), q8, q4, q2, tern, tern_s, refs }
    }
    pub fn x(&self, i: usize) -> &[f32] {
        &self.x[i * self.cols..(i + 1) * self.cols]
    }
    pub fn r(&self, k: &str, i: usize) -> &[f64] {
        &self.refs[k][i * self.rows..(i + 1) * self.rows]
    }
}
