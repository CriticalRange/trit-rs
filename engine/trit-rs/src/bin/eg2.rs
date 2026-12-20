//! EmbeddingGemma 2 on the CPU: `eg2 TEXT.trit TOKENS.txt OUT.f32 [batch]` or
//! `eg2 --media TEXT.trit MEDIA.trit INPUTS.bin OUT.f32 [items]`.
fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let be = trit::cpu::CpuBackend::new(trit::default_threads());
    if args[0] == "--media" {
        return trit::eg2_media::cli(&args[1..], |t, m, ids| Ok(t.soft(&be, m, ids)), |m, ids, soft, sp| Ok(m.encode_soft(&be, &[ids.to_vec()], soft, sp)));
    }
    let m = trit::eg2::Eg2::load(&args[0])?;
    trit::eg2::cli(&args, |docs| Ok(m.encode(&be, docs)))
}
