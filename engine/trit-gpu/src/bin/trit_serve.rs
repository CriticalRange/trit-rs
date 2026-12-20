//! trit-serve: a small OpenAI-compatible HTTP API for Gemma `.trit` models.
//!
//!   trit-serve --model M.trit [--api-key K | env TRIT_API_KEY] [--host 127.0.0.1] [--port 8080]
//!              [--backend auto|cuda|cpu] [--threads N] [--gpus 0] [--batch N] [--ctx N] [--max-tokens N] [--stream]
//!
//! GET /health (no key), GET /v1/models, POST /v1/chat/completions (stream and non-stream).
//! `"stream"` in the request decides; `--stream` makes requests that do not say stream too.
//! Thinking: `chat_template_kwargs: {"enable_thinking": true}`; the reasoning is returned in `reasoning_content`.
//! Constrained output: `response_format` (json_object, json_schema), `guided_choice` (list of strings), `grammar` (GBNF).
//! The model is loaded once; requests are queued and generated one at a time on the main thread, and the KV cache of
//! the previous request is kept, so the shared prefix of a multi-turn conversation is not read again.
//! Plain HTTP (no TLS). std only: one thread per connection for I/O.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{sync_channel, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use trit::generate::{default_mode, generate_constrained, SampleCfg};
use trit::grammar::{choice_gbnf, json_gbnf, Constraint, Grammar};
use trit::json::Json;
use trit::loader::{load_any, LinFmt};
use trit::model::{Model, Session};
use trit::tokenizer::{gemma_chat_think, Detok, Stream};

const MAX_HEAD: usize = 16 << 10;
const MAX_BODY: usize = 4 << 20;
const MAX_CONNECTIONS: usize = 64;
const MAX_QUEUE: usize = 16;

/// A parsed, authorized chat request waiting for the engine
struct Job {
    conn: TcpStream,
    /// (role: "system" | "user" | "model", text)
    messages: Vec<(String, String)>,
    sampling: SampleCfg,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    stream: bool,
    think: bool,
    grammar: Option<Grammar>,
}

struct Shared {
    stream: bool,
    key: String,
    model_id: String,
    queue: SyncSender<Job>,
}

// ----------------------------------------------------------------------------------------------- HTTP helpers
fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

fn respond(c: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(c, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    c.flush()
}

fn error(c: &mut TcpStream, status: &str, message: &str) {
    let kind = if status.starts_with('5') { "server_error" } else { "invalid_request_error" };
    respond(c, status, &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"{kind}\"}}}}", esc(message))).ok();
}

/// Comparison whose time depends only on the length of the presented key, not on where it differs.
fn key_matches(presented: &str, key: &str) -> bool {
    let (p, k) = (presented.as_bytes(), key.as_bytes());
    let mut diff = p.len() ^ k.len();
    for (i, &b) in p.iter().enumerate() {
        diff |= (b ^ k[i % k.len()]) as usize;
    }
    std::hint::black_box(diff) == 0
}

struct Request {
    method: String,
    path: String,
    auth: Option<String>,
    body: Vec<u8>,
}

fn read_request(c: &mut TcpStream) -> Result<Request, (&'static str, String)> {
    let bad = |m: &str| ("400 Bad Request", m.to_string());
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut more = |buf: &mut Vec<u8>, c: &mut TcpStream| -> Result<(), (&'static str, String)> {
        let n = c.read(&mut chunk).map_err(|_| bad("read failed"))?;
        if n == 0 || Instant::now() > deadline {
            return Err(bad("incomplete request"));
        }
        buf.extend_from_slice(&chunk[..n]);
        Ok(())
    };
    let head_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        if buf.len() > MAX_HEAD {
            return Err(("431 Request Header Fields Too Large", "headers too large".into()));
        }
        more(&mut buf, c)?;
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").split('?').next().unwrap_or("").to_string());
    let (mut auth, mut len) = (None, 0usize);
    for l in lines {
        let Some((k, v)) = l.split_once(':') else { continue };
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "authorization" => auth = v.strip_prefix("Bearer ").map(|s| s.trim().to_string()),
            "content-length" => len = v.parse().map_err(|_| bad("bad Content-Length"))?,
            "transfer-encoding" => return Err(("411 Length Required", "send a Content-Length, not chunked".into())),
            _ => {}
        }
    }
    if len > MAX_BODY {
        return Err(("413 Payload Too Large", format!("body larger than {MAX_BODY} bytes")));
    }
    let mut body = buf.split_off(head_end + 4);
    while body.len() < len {
        more(&mut body, c)?;
    }
    body.truncate(len);
    Ok(Request { method, path, auth, body })
}

/// JSON parse that cannot take the server down (the parser is recursive and written for trusted headers).
fn parse_json(body: &[u8]) -> Result<Json, String> {
    let s = std::str::from_utf8(body).map_err(|_| "body is not UTF-8")?;
    let (mut depth, mut in_str, mut skip) = (0usize, false, false);
    for b in s.bytes() {
        if skip {
            skip = false;
        } else if in_str {
            skip = b == b'\\';
            in_str = b != b'"';
        } else {
            match b {
                b'"' => in_str = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
        if depth > 32 {
            return Err("JSON nested too deeply".into());
        }
    }
    std::panic::catch_unwind(|| Json::parse(s)).unwrap_or_else(|_| Err("malformed JSON".into())).map_err(|e| format!("invalid JSON: {e}"))
}

fn text_of(content: &Json) -> Result<String, String> {
    match content {
        Json::Str(s) => Ok(s.clone()),
        Json::Arr(parts) => {
            let mut o = String::new();
            for p in parts {
                match (p.get("type"), p.get("text")) {
                    (Some(Json::Str(t)), Some(Json::Str(x))) if t == "text" => o.push_str(x),
                    _ => return Err("only text content parts are supported".into()),
                }
            }
            Ok(o)
        }
        _ => Err("message content must be a string or an array of text parts".into()),
    }
}

/// The grammar a request asks for, if any (at most one of the three ways).
fn grammar_of(j: &Json) -> Result<Option<Grammar>, String> {
    let given = |k: &str| j.get(k).filter(|v| !matches!(v, Json::Null));
    let mut found = Vec::new();
    if let Some(v) = given("grammar") {
        let Json::Str(s) = v else { return Err("grammar must be a GBNF string".into()) };
        found.push(s.clone());
    }
    if let Some(v) = given("guided_choice") {
        let Json::Arr(a) = v else { return Err("guided_choice must be an array of strings".into()) };
        let choices = a.iter().map(|c| if let Json::Str(s) = c { Ok(s.clone()) } else { Err("guided_choice must be an array of strings".to_string()) }).collect::<Result<Vec<_>, _>>()?;
        found.push(choice_gbnf(&choices)?);
    }
    if let Some(f) = given("response_format") {
        match f.get("type") {
            Some(Json::Str(t)) if t == "text" => {}
            Some(Json::Str(t)) if t == "json_object" => found.push(json_gbnf(None)?),
            Some(Json::Str(t)) if t == "json_schema" => {
                let schema = f.get("json_schema").and_then(|s| s.get("schema")).ok_or("response_format.json_schema.schema is missing")?;
                found.push(json_gbnf(Some(schema))?);
            }
            _ => return Err("response_format.type must be text, json_object or json_schema".into()),
        }
    }
    if found.len() > 1 {
        return Err("use only one of grammar, guided_choice and response_format".into());
    }
    found.pop().map(|g| Grammar::parse(&g)).transpose()
}

fn chat_job(conn: TcpStream, body: &[u8], stream_default: bool) -> Result<Job, (TcpStream, String)> {
    let parsed = (|| -> Result<_, String> {
        let j = parse_json(body)?;
        let num = |k: &str, lo: f64, hi: f64| -> Result<Option<f64>, String> {
            match j.get(k) {
                None | Some(Json::Null) => Ok(None),
                Some(Json::Num(v)) if *v >= lo && *v <= hi => Ok(Some(*v)),
                _ => Err(format!("{k} must be a number from {lo} to {hi}")),
            }
        };
        let Some(Json::Arr(msgs)) = j.get("messages") else { return Err("messages must be an array".into()) };
        let mut messages = Vec::new();
        for m in msgs {
            let role = match m.get("role") {
                Some(Json::Str(r)) if r == "system" || r == "developer" => "system",
                Some(Json::Str(r)) if r == "user" => "user",
                Some(Json::Str(r)) if r == "assistant" => "model",
                _ => return Err("role must be system, developer, user or assistant".into()),
            };
            if role == "system" && !messages.is_empty() {
                return Err("a system message must come first".into());
            }
            messages.push((role.to_string(), text_of(m.get("content").ok_or("message without content")?)?));
        }
        if !messages.iter().any(|(r, _)| r == "user") {
            return Err("messages need at least one user message".into());
        }
        let stop = match j.get("stop") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Str(s)) => vec![s.clone()],
            Some(Json::Arr(a)) if a.len() <= 4 => a.iter().map(|v| if let Json::Str(s) = v { Ok(s.clone()) } else { Err("stop must hold strings".to_string()) }).collect::<Result<_, _>>()?,
            _ => return Err("stop must be a string or up to 4 strings".into()),
        };
        let max_tokens = num("max_completion_tokens", 1.0, 1e9)?.or(num("max_tokens", 1.0, 1e9)?).map(|v| v as usize);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        let sampling = SampleCfg {
            temp: num("temperature", 0.0, 2.0)?.unwrap_or(1.0) as f32,
            top_p: num("top_p", 0.0, 1.0)?.unwrap_or(0.95) as f32,
            top_k: num("top_k", 0.0, 1e6)?.unwrap_or(64.0) as usize,
            seed: num("seed", 0.0, 9e15)?.map(|v| v as u64).unwrap_or(now),
            frequency_penalty: num("frequency_penalty", -2.0, 2.0)?.unwrap_or(0.0) as f32,
            presence_penalty: num("presence_penalty", -2.0, 2.0)?.unwrap_or(0.0) as f32,
            repeat_last_n: 256,
            penalize_prompt: false,
            ..SampleCfg::default()
        };
        // `"stream": true|false` decides; a request that says neither follows --stream
        let stream = match j.get("stream") {
            Some(Json::Bool(b)) => *b,
            _ => stream_default,
        };
        let think = match j.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")).or_else(|| j.get("enable_thinking")) {
            None | Some(Json::Null) => false,
            Some(Json::Bool(b)) => *b,
            _ => return Err("enable_thinking must be true or false".into()),
        };
        Ok((messages, sampling, max_tokens, stop.into_iter().filter(|s: &String| !s.is_empty()).collect(), stream, think, grammar_of(&j)?))
    })();
    match parsed {
        Ok((messages, sampling, max_tokens, stop, stream, think, grammar)) => Ok(Job { conn, messages, sampling, max_tokens, stop, stream, think, grammar }),
        Err(e) => Err((conn, e)),
    }
}

/// Route one connection: answer directly, or hand the chat request to the engine queue.
fn serve(mut c: TcpStream, sh: &Shared) {
    c.set_read_timeout(Some(Duration::from_secs(30))).ok();
    c.set_write_timeout(Some(Duration::from_secs(60))).ok();
    let req = match read_request(&mut c) {
        Ok(r) => r,
        Err((status, m)) => return error(&mut c, status, &m),
    };
    if req.method == "GET" && req.path == "/health" {
        respond(&mut c, "200 OK", "{\"status\":\"ok\"}").ok();
        return;
    }
    if !req.auth.as_deref().is_some_and(|k| key_matches(k, &sh.key)) {
        return error(&mut c, "401 Unauthorized", "missing or wrong API key (Authorization: Bearer <key>)");
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => {
            let b = format!("{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"trit\"}}]}}", esc(&sh.model_id));
            respond(&mut c, "200 OK", &b).ok();
        }
        ("POST", "/v1/chat/completions") => match chat_job(c, &req.body, sh.stream) {
            Ok(job) => match sh.queue.try_send(job) {
                Ok(()) => {}
                Err(TrySendError::Full(mut j)) | Err(TrySendError::Disconnected(mut j)) => error(&mut j.conn, "503 Service Unavailable", "the request queue is full, retry later"),
            },
            Err((mut c, m)) => error(&mut c, "400 Bad Request", &m),
        },
        _ => error(&mut c, "404 Not Found", "unknown endpoint"),
    }
}

// ----------------------------------------------------------------------------------------------- engine
struct Engine<'a> {
    session: Session<'a>,
    tokenizer: tokenizers::Tokenizer,
    detok: Detok,
    model_id: String,
    ctx: Option<usize>,
    default_max: usize,
    served: u64,
}

fn chunk(id: &str, created: u64, model: &str, delta: &str, finish: Option<&str>) -> String {
    let fin = finish.map_or("null".into(), |f| format!("\"{f}\""));
    format!(
        "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{fin}}}]}}\n\n",
        esc(model)
    )
}

impl Engine<'_> {
    fn run(&mut self, mut job: Job) {
        let m: &Model = self.session.m;
        let ids = match gemma_chat_think(&self.tokenizer, m.bos, &job.messages, job.think) {
            Ok(i) => i,
            Err(e) => return error(&mut job.conn, "400 Bad Request", &e),
        };
        let mut n = job.max_tokens.unwrap_or(self.default_max).min(self.default_max.max(8192));
        if let Some(ctx) = self.ctx {
            if ids.len() >= ctx {
                return error(&mut job.conn, "400 Bad Request", &format!("the prompt has {} tokens, the context limit is {ctx}", ids.len()));
            }
            n = n.min(ctx - ids.len());
        }
        self.served += 1;
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let id = format!("chatcmpl-{created}-{}", self.served);
        if job.stream {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let first = chunk(&id, created, &self.model_id, "{\"role\":\"assistant\",\"content\":\"\"}", None);
            if job.conn.write_all(head.as_bytes()).and_then(|_| job.conn.write_all(first.as_bytes())).is_err() {
                return;
            }
        }
        // where the KV cache must end up: allocated once when --ctx is set
        self.session.kv.reserve = self.session.kv.reserve.max(self.ctx.unwrap_or(ids.len() + n));
        let detok = &self.detok;
        let channel = (self.tokenizer.token_to_id("<|channel>"), self.tokenizer.token_to_id("<channel|>"));
        let (mut utf8, mut text, mut sent, mut made, mut stopped, mut gone) = (Stream::default(), String::new(), 0usize, 0usize, false, false);
        // the reasoning channel: `<|channel>thought\n ... <channel|>`; its name line is not part of the text
        let (mut reasoning, mut inside, mut label) = (String::new(), false, false);
        let eos: Vec<u32> = (0..m.cfg.vocab as u32).filter(|&t| m.cfg.is_eos(t)).collect();
        let detok_ref = detok;
        let mut constraint = job.grammar.take().map(|g| {
            let think = match channel {
                (Some(o), Some(c)) if job.think => Some((o, c)),
                _ => None,
            };
            Constraint::new(g, Box::new(move |t| detok_ref.bytes(t)), eos, think)
        });
        let session = &mut self.session;
        let (model_id, conn, stop, stream) = (&self.model_id, &mut job.conn, &job.stop, job.stream);
        let mut send = |field: &str, piece: &str| {
            let delta = format!("{{\"{field}\":\"{}\"}}", esc(piece));
            conn.write_all(chunk(&id, created, model_id, &delta, None).as_bytes()).and_then(|_| conn.flush()).is_err()
        };
        let t = Instant::now();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            generate_constrained(session, &ids, n, &job.sampling, constraint.as_mut(), &mut |tok| {
                made += 1;
                if m.cfg.is_eos(tok) {
                    stopped = true;
                    return false;
                }
                if Some(tok) == channel.0 {
                    (inside, label) = (true, true);
                    return true;
                }
                if Some(tok) == channel.1 {
                    (inside, label) = (false, false);
                    return true;
                }
                let mut piece = utf8.push(detok.bytes(tok)).to_string();
                if inside {
                    if label {
                        match piece.find('\n') {
                            Some(at) => {
                                piece.drain(..=at);
                                label = false;
                            }
                            None => piece.clear(),
                        }
                    }
                    if !piece.is_empty() {
                        reasoning.push_str(&piece);
                        if stream {
                            gone = send("reasoning_content", &piece);
                        }
                    }
                    return !gone;
                }
                text.push_str(&piece);
                if let Some(at) = stop.iter().filter_map(|s| text[sent..].find(s.as_str())).min() {
                    text.truncate(sent + at);
                    stopped = true;
                }
                // hold back a tail that could still turn into a stop string
                let mut keep = 0;
                if !stopped {
                    for s in stop {
                        for l in (1..s.len()).rev() {
                            if l > keep && s.is_char_boundary(l) && text[sent..].ends_with(&s[..l]) {
                                keep = l;
                                break;
                            }
                        }
                    }
                }
                let upto = text.len() - keep;
                if stream && upto > sent {
                    gone = send("content", &text[sent..upto]);
                }
                sent = upto;
                !stopped && !gone
            })
        }));
        drop(send);
        let (_, stats) = match outcome {
            Ok(r) => r,
            Err(p) => {
                // e.g. the context does not fit in VRAM: report it and start the next request from an empty cache
                let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                self.session.reset();
                self.session.kv.reserve = 0;
                eprintln!("[serve] generation failed: {msg}");
                if job.stream {
                    job.conn.write_all(format!("data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\n", esc(&msg)).as_bytes()).ok();
                } else {
                    error(&mut job.conn, "500 Internal Server Error", &msg);
                }
                return;
            }
        };
        let finish = if stopped { "stop" } else { "length" };
        if job.stream {
            let mut tail = String::new();
            if text.len() > sent {
                tail = chunk(&id, created, &self.model_id, &format!("{{\"content\":\"{}\"}}", esc(&text[sent..])), None);
            }
            tail.push_str(&chunk(&id, created, &self.model_id, "{}", Some(finish)));
            tail.push_str("data: [DONE]\n\n");
            job.conn.write_all(tail.as_bytes()).ok();
        } else {
            let thought = if reasoning.is_empty() { String::new() } else { format!(",\"reasoning_content\":\"{}\"", esc(&reasoning)) };
            let body = format!(
                "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{thought}}},\"finish_reason\":\"{finish}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{made},\"total_tokens\":{}}}}}",
                esc(&self.model_id),
                esc(&text),
                ids.len(),
                ids.len() + made
            );
            respond(&mut job.conn, "200 OK", &body).ok();
        }
        // counts and timing only: never request contents or keys
        eprintln!("[serve] #{}: {} prompt tokens, {made} generated, {:.1}s ({:.1} tok/s generation)", self.served, ids.len(), t.elapsed().as_secs_f64(), stats.gen_tps());
    }
}

/// 32 random bytes from the operating system, as hex
fn random_key() -> String {
    let mut b = [0u8; 24];
    #[cfg(windows)]
    {
        #[link(name = "advapi32")]
        extern "system" {
            #[link_name = "SystemFunction036"]
            fn rtl_gen_random(buf: *mut u8, len: u32) -> u8;
        }
        // SAFETY: the buffer is valid for its length
        assert!(unsafe { rtl_gen_random(b.as_mut_ptr(), b.len() as u32) } != 0, "no system random numbers");
    }
    #[cfg(not(windows))]
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).expect("/dev/urandom");
    b.iter().map(|v| format!("{v:02x}")).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let num = |k: &str| get(k).map(|v| v.parse::<usize>().unwrap_or_else(|_| panic!("bad value for {k}: {v}")));
    let Some(model_p) = get("--model") else {
        eprintln!("usage: trit-serve --model M.trit [--api-key K] [--host 127.0.0.1] [--port 8080] [--backend auto] [--ctx N] [--max-tokens N] [--stream] [--batch N] [--threads N] [--gpus 0]");
        std::process::exit(2);
    };
    if let Some(g) = get("--gpus") {
        // SAFETY: set before any other thread is started
        unsafe { std::env::set_var("TRIT_GPU_DEVICE", g.split(',').next().unwrap_or("0").trim()) };
    }
    let threads = num("--threads").unwrap_or_else(trit::default_threads);
    let given = get("--api-key").or_else(|| std::env::var("TRIT_API_KEY").ok()).filter(|k| !k.trim().is_empty());
    let key = match &given {
        Some(k) => k.trim().to_string(),
        None => random_key(),
    };
    let m = load_any(&model_p, LinFmt::Q8, true).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("[load] {}", m.describe());
    let tok_json = m.tokenizer_json.as_ref().expect("trit-serve supports Gemma .trit files (embedded tokenizer.json) only");
    let tokenizer = tokenizers::Tokenizer::from_bytes(tok_json).expect("embedded tokenizer.json");
    let free = trit_gpu::backend::vram_info().map_or(0, |(f, _)| f);
    let batch = num("--batch").unwrap_or_else(|| trit_gpu::backend::auto_batch_for(&m, free));
    let be = trit_gpu::backend::make_backend_for(&get("--backend").unwrap_or("auto".into()), threads, &m).unwrap_or_else(|e| panic!("{e}"));
    let model_id = std::path::Path::new(&model_p).file_stem().map_or("trit".into(), |s| s.to_string_lossy().into_owned());

    let mut session = Session::new(be.as_ref(), &m, default_mode(m.head.screen.is_some()));
    session.chunk = batch;
    // one token now, so that the upload happens before the first request
    session.sync(&[m.bos.unwrap_or(0)], 1);
    session.reset();

    let host = get("--host").unwrap_or("127.0.0.1".into());
    let port = num("--port").unwrap_or(8080);
    let listener = TcpListener::bind(format!("{host}:{port}")).unwrap_or_else(|e| panic!("cannot listen on {host}:{port}: {e}"));
    let ctx = num("--ctx");
    eprintln!(
        "[serve] http://{host}:{port}/v1  model \"{model_id}\" | {} | prompt batch {batch} | context {} | queue {MAX_QUEUE}",
        be.name(),
        ctx.map_or("as far as memory allows".into(), |c| c.to_string())
    );
    if host != "127.0.0.1" && host != "localhost" && host != "::1" {
        eprintln!("[serve] WARNING: reachable from the network over plain HTTP: the key and all text travel unencrypted");
    }
    match given {
        Some(_) => eprintln!("[serve] API key: the one given"),
        None => println!("API key (generated, shown once): {key}"),
    }

    let (tx, rx) = sync_channel::<Job>(MAX_QUEUE);
    let shared = Arc::new(Shared { stream: std::env::args().any(|a| a == "--stream"), key, model_id: model_id.clone(), queue: tx });
    std::thread::spawn(move || {
        let open = Arc::new(AtomicUsize::new(0));
        for conn in listener.incoming().flatten() {
            if open.load(SeqCst) >= MAX_CONNECTIONS {
                continue; // dropped: closes the connection
            }
            open.fetch_add(1, SeqCst);
            let (sh, open) = (shared.clone(), open.clone());
            std::thread::spawn(move || {
                serve(conn, &sh);
                open.fetch_sub(1, SeqCst);
            });
        }
    });

    let mut engine = Engine { session, tokenizer, detok: Detok::for_model(&m), model_id, ctx, default_max: num("--max-tokens").unwrap_or(1024), served: 0 };
    for job in rx {
        engine.run(job);
    }
}
