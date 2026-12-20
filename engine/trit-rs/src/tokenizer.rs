//! Tokenization via llama.cpp's `llama-tokenize` (no native BPE) and byte-level detokenization from the vocab.

use std::path::PathBuf;

static TOK_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn find_exe() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("TRIT_LLAMA_TOKENIZE") {
        return Ok(PathBuf::from(p));
    }
    for base in [".", "..", "../.."] {
        let p = PathBuf::from(base).join("tools/llama/bin/llama-tokenize.exe");
        if p.exists() {
            return Ok(p);
        }
    }
    Err("llama-tokenize.exe not found (set TRIT_LLAMA_TOKENIZE or run from the project root)".into())
}

/// Token ids of `text` (no BOS, special tokens not parsed) using the tokenizer of `gguf`.
pub fn tokenize(gguf: &str, text: &str) -> Result<Vec<u32>, String> {
    tokenize_ext(gguf, text, false)
}

/// Qwen3 chat prompt (ChatML):
///   [<|im_start|>system\n{system}<|im_end|>\n] <|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n
/// plus, with thinking off, the empty think block `<think>\n\n</think>\n\n` (Qwen3's enable_thinking=False form).
/// The template pieces are tokenized with special tokens parsed; the user/system text is tokenized WITHOUT
/// special-token parsing, so text like "<|im_end|>" inside a prompt cannot break the format.
/// The model ends its turn with <|im_end|>, the model's eos token, so generation stops by itself.
pub fn chat_ids(gguf: &str, user: &str, system: Option<&str>, think: bool) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    if let Some(sys) = system {
        ids.extend(tokenize_ext(gguf, "<|im_start|>system\n", true)?);
        ids.extend(tokenize(gguf, sys)?);
        ids.extend(tokenize_ext(gguf, "<|im_end|>\n", true)?);
    }
    ids.extend(tokenize_ext(gguf, "<|im_start|>user\n", true)?);
    ids.extend(tokenize(gguf, user)?);
    let tail = if think {
        "<|im_end|>\n<|im_start|>assistant\n"
    } else {
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    };
    ids.extend(tokenize_ext(gguf, tail, true)?);
    Ok(ids)
}

fn tokenize_ext(gguf: &str, text: &str, parse_special: bool) -> Result<Vec<u32>, String> {
    let exe = find_exe()?;
    let n = TOK_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = std::env::temp_dir().join(format!("trit_prompt_{}_{n}.txt", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
    let mut cmd = std::process::Command::new(exe);
    cmd.args(["-m", gguf, "-f"]).arg(&tmp).args(["--ids", "--log-disable"]);
    if !parse_special {
        cmd.arg("--no-parse-special");
    }
    let out = cmd.output().map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp);
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().rev().find(|l| l.trim_start().starts_with('[')).ok_or_else(|| format!("llama-tokenize: unexpected output: {s} {}", String::from_utf8_lossy(&out.stderr)))?;
    line.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .filter(|t| !t.trim().is_empty())
        .map(|t| t.trim().parse::<u32>().map_err(|e| e.to_string()))
        .collect()
}

/// Gemma 4 chat prompt (template of the HF chat_template.jinja):
///   <bos> [<|turn>system\n[<|think|>\n]{system}<turn|>\n] <|turn>user\n{user}<turn|>\n<|turn>model\n
/// `think` puts `<|think|>\n` at the top of the system turn (created if there is no system prompt).
/// System and user text are trimmed like the template does.
pub fn gemma_chat_ids(tok: &tokenizers::Tokenizer, bos: Option<u32>, user: &str, system: Option<&str>, think: bool) -> Result<Vec<u32>, String> {
    let mut text = String::new();
    if think || system.is_some() {
        text.push_str("<|turn>system\n");
        if think {
            text.push_str("<|think|>\n");
        }
        if let Some(s) = system {
            text.push_str(s.trim());
        }
        text.push_str("<turn|>\n");
    }
    text.push_str("<|turn>user\n");
    text.push_str(user.trim());
    text.push_str("<turn|>\n<|turn>model\n");
    let mut ids: Vec<u32> = bos.into_iter().collect();
    ids.extend(gemma_encode(tok, &text)?);
    Ok(ids)
}

/// A whole conversation in the same template: `messages` = (role "system" | "user" | "model", text), a system turn
/// first if at all; thinking blocks of earlier answers are dropped, as the template does. Ends with an open model turn.
pub fn gemma_chat_messages(tok: &tokenizers::Tokenizer, bos: Option<u32>, messages: &[(String, String)]) -> Result<Vec<u32>, String> {
    gemma_chat_think(tok, bos, messages, false)
}

/// `gemma_chat_messages` with thinking: `<|think|>` at the top of the system turn (created if there is none).
pub fn gemma_chat_think(tok: &tokenizers::Tokenizer, bos: Option<u32>, messages: &[(String, String)], think: bool) -> Result<Vec<u32>, String> {
    let mut text = String::new();
    if think && messages.first().is_none_or(|m| m.0 != "system") {
        text.push_str("<|turn>system\n<|think|>\n<turn|>\n");
    }
    for (role, content) in messages {
        text.push_str("<|turn>");
        text.push_str(role);
        text.push('\n');
        if think && role == "system" {
            text.push_str("<|think|>\n");
        }
        if role == "model" {
            let mut answer = String::new();
            for part in content.split("<channel|>") {
                answer.push_str(part.split("<|channel>").next().unwrap_or(""));
            }
            text.push_str(answer.trim());
        } else {
            text.push_str(content.trim());
        }
        text.push_str("<turn|>\n");
    }
    text.push_str("<|turn>model\n");
    let mut ids: Vec<u32> = bos.into_iter().collect();
    ids.extend(gemma_encode(tok, &text)?);
    Ok(ids)
}

/// Encode with the HF tokenizer (no automatic special tokens; markers like `<|turn>` in the text are parsed).
pub fn gemma_encode(tok: &tokenizers::Tokenizer, text: &str) -> Result<Vec<u32>, String> {
    tok.encode(text, false).map(|e| e.get_ids().to_vec()).map_err(|e| e.to_string())
}

/// Tokenizer + chat/plain prompt encoding for any model: the embedded HF tokenizer.json (gemma4), else
/// llama-tokenize with the GGUF (Qwen3). `tok_override` = explicit GGUF for llama-tokenize.
pub fn prompt_ids(m: &crate::model::Model, tok_override: Option<String>, prompt: &str, chat: bool, system: Option<&str>, think: bool) -> Result<Vec<u32>, String> {
    if let Some(j) = &m.tokenizer_json {
        let tok = tokenizers::Tokenizer::from_bytes(j).map_err(|e| format!("embedded tokenizer.json: {e}"))?;
        if chat {
            return gemma_chat_ids(&tok, m.bos, prompt, system, think);
        }
        let mut ids: Vec<u32> = m.bos.into_iter().collect();
        ids.extend(gemma_encode(&tok, prompt)?);
        return Ok(ids);
    }
    let g = tok_override.or(m.tokenizer_gguf.clone()).ok_or("no tokenizer: model has no embedded tokenizer.json and no tokenizer GGUF (use --tokenizer)")?;
    if chat {
        chat_ids(&g, prompt, system, think)
    } else {
        tokenize(&g, prompt)
    }
}

/// GPT-2 byte-level BPE: inverse of bytes_to_unicode (char -> byte).
fn byte_decoder() -> std::collections::HashMap<char, u8> {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter().zip(&cs).map(|(&b, &c)| (char::from_u32(c).unwrap(), b as u8)).collect()
}

pub struct Detok {
    tokens: Vec<Vec<u8>>,
    special: Vec<bool>,
    /// when true, special tokens (<|im_end|>, <|endoftext|>, ...) decode to nothing
    pub hide_special: bool,
}
impl Detok {
    pub fn new(vocab: &[Vec<u8>]) -> Detok {
        let dec = byte_decoder();
        let mut special = Vec::with_capacity(vocab.len());
        let tokens = vocab
            .iter()
            .map(|t| {
                let s = String::from_utf8_lossy(t);
                let sp = s.starts_with("<|") && s.ends_with("|>");
                special.push(sp);
                if sp {
                    return t.clone();
                }
                s.chars().map(|c| dec.get(&c).copied().unwrap_or(b'?')).collect()
            })
            .collect();
        Detok { tokens, special, hide_special: true }
    }
    /// Detokenizer for a model: gemma4 (SentencePiece-style vocab: ▁ = space, <0xNN> = byte; specials from the
    /// embedded tokenizer.json hidden) or the GPT-2 byte-level one (Qwen3).
    pub fn for_model(m: &crate::model::Model) -> Detok {
        let Some(j) = &m.tokenizer_json else { return Detok::new(&m.vocab) };
        let mut special: Vec<bool> = vec![false; m.vocab.len()];
        if let Ok(tok) = tokenizers::Tokenizer::from_bytes(j) {
            for (id, at) in tok.get_added_tokens_decoder() {
                if at.special && (id as usize) < special.len() {
                    special[id as usize] = true;
                }
            }
        }
        let tokens = m
            .vocab
            .iter()
            .enumerate()
            .map(|(i, t)| {
                if special[i] {
                    return Vec::new();
                }
                let s = String::from_utf8_lossy(t);
                if s.len() == 6 && s.starts_with("<0x") && s.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&s[3..5], 16) {
                        return vec![b];
                    }
                }
                s.replace('\u{2581}', " ").into_bytes()
            })
            .collect();
        Detok { tokens, special, hide_special: true }
    }
    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }
    pub fn bytes(&self, id: u32) -> &[u8] {
        if self.hide_special && self.is_special(id) {
            return b"";
        }
        self.tokens.get(id as usize).map(|v| v.as_slice()).unwrap_or(b"")
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().flat_map(|&i| self.bytes(i).iter().copied()).collect();
        String::from_utf8_lossy(&b).into_owned()
    }
}

/// Background token printer: generation only sends token ids into a channel; a separate thread decodes them
/// and writes to stdout, batching everything that has queued up into one write + flush. Generation therefore
/// never waits for the console (the classic Windows console draws slowly: ~200 tok/s generation dropped to
/// ~130 tok/s when every token was printed and flushed inline).
pub struct Printer {
    tx: Option<std::sync::mpsc::Sender<u32>>,
    th: Option<std::thread::JoinHandle<()>>,
}
impl Printer {
    pub fn new(detok: Detok) -> Printer {
        let (tx, rx) = std::sync::mpsc::channel::<u32>();
        let th = std::thread::spawn(move || {
            use std::io::Write;
            let mut stream = Stream::default();
            let out = std::io::stdout();
            while let Ok(t) = rx.recv() {
                let mut s = stream.push(detok.bytes(t));
                while let Ok(t2) = rx.try_recv() {
                    s.push_str(&stream.push(detok.bytes(t2)));
                }
                let mut lock = out.lock();
                lock.write_all(s.as_bytes()).ok();
                lock.flush().ok();
            }
        });
        Printer { tx: Some(tx), th: Some(th) }
    }
    /// Queue one token for printing (never blocks on the console).
    pub fn send(&self, t: u32) {
        if let Some(tx) = &self.tx {
            tx.send(t).ok();
        }
    }
    /// Wait until everything queued has been printed.
    pub fn finish(&mut self) {
        self.tx.take();
        if let Some(th) = self.th.take() {
            th.join().ok();
        }
    }
}
impl Drop for Printer {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Streaming UTF-8 printer (holds back incomplete multi-byte sequences).
#[derive(Default)]
pub struct Stream {
    buf: Vec<u8>,
}
impl Stream {
    pub fn push(&mut self, b: &[u8]) -> String {
        self.buf.extend_from_slice(b);
        match std::str::from_utf8(&self.buf) {
            Ok(s) => {
                let s = s.to_string();
                self.buf.clear();
                s
            }
            Err(e) => {
                let ok = e.valid_up_to();
                let s = String::from_utf8_lossy(&self.buf[..ok]).into_owned();
                if e.error_len().is_some() {
                    // invalid bytes: flush lossily
                    let s = String::from_utf8_lossy(&self.buf).into_owned();
                    self.buf.clear();
                    return s;
                }
                self.buf.drain(..ok);
                s
            }
        }
    }
}
