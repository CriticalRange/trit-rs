//! EmbeddingGemma 2, GPU-resident: `eg2-gpu TEXT.trit TOKENS.txt OUT.f32 [batch]` or
//! `eg2-gpu --media TEXT.trit MEDIA.trit INPUTS.bin OUT.f32 [items]`.
fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let en = trit_gpu::cuda_engine::CudaEngine::new()?;
    if args[0] == "--media" {
        let (mut text, mut towers) = (None, None);
        return trit::eg2_media::cli(
            &args[1..],
            |t, m, ids| {
                if towers.is_none() {
                    towers = Some(en.eg2_upload_towers(t)?);
                }
                en.eg2_soft(towers.as_ref().unwrap(), t, m, ids)
            },
            |m, ids, soft, sp| {
                if text.is_none() {
                    text = Some(en.eg2_upload(m)?);
                }
                en.eg2_encode_soft(text.as_ref().unwrap(), m, &[ids.to_vec()], soft, sp)
            },
        );
    }
    let m = trit::eg2::Eg2::load(&args[0])?;
    let dm = en.eg2_upload(&m)?;
    trit::eg2::cli(&args, |docs| en.eg2_encode(&dm, &m, docs))
}
