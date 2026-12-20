//! trit-serve: a small OpenAI-compatible HTTP API for Gemma `.trit` models.
//!
//!   trit-serve --model M.trit [--api-key K | env TRIT_API_KEY] [--host 127.0.0.1] [--port 8080]
//!              [--backend auto|cuda|cpu] [--threads N] [--gpus 0] [--batch N] [--ctx N] [--max-tokens N] [--stream]
//!
//! GET /health (no key), GET /v1/models, POST /v1/chat/completions and POST /v1/responses (stream and non-stream).
//! `"stream"` in the request decides; `--stream` makes requests that do not say stream too.
//! Thinking: `chat_template_kwargs: {"enable_thinking": true}`, `reasoning_effort` (or `reasoning.effort`); `--think`
//! for requests that say neither. The reasoning is returned in `reasoning_content`.
//! Tools: `tools`, `tool_choice`, `tool_calls` and `role: "tool"` as in the OpenAI API (src of the prompt format:
//! `trit::gemma_tools`).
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
use trit::gemma_tools::{dump, parse_call, render, Msg};
use trit::generate::{default_mode, generate_constrained, generate_spec, SampleCfg};
use trit::grammar::{choice_gbnf, json_gbnf, Constraint, Grammar};
use trit::json::Json;
use trit::loader::{load_any, LinFmt};
use trit::model::{Model, Session};
use trit::tokenizer::{gemma_encode, Detok, Stream};
use openai::{Choice, Completion, Delta, ErrorBody, Message, ModelList, ToolCall, Usage};

#[path = "../openai.rs"]
mod openai;
#[path = "../serve_responses.rs"]
mod responses;

const MAX_HEAD: usize = 16 << 10;
const MAX_BODY: usize = 4 << 20;
const MAX_CONNECTIONS: usize = 64;
const MAX_QUEUE: usize = 16;

/// A parsed, authorized chat request waiting for the engine
struct Job {
    conn: TcpStream,
    messages: Vec<Msg>,
    /// the `function` objects the model may call
    tools: Vec<Json>,
    /// `tool_choice` that makes a call certain: the text the answer is started with
    forced: Option<String>,
    sampling: SampleCfg,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    stream: bool,
    /// what the request says about thinking, if anything
    think: Option<bool>,
    grammar: Option<Grammar>,
    /// `stream_options.include_usage`: a stream ends with a chunk of token counts
    include_usage: bool,
    /// set for /v1/responses, which has its own answer format
    responses: Option<responses::Writer>,
}

struct Shared {
    stream: bool,
    key: String,
    model_id: String,
    queue: SyncSender<Job>,
}

// ----------------------------------------------------------------------------------------------- HTTP helpers
fn respond(c: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(c, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    c.flush()
}

fn error(c: &mut TcpStream, status: &str, message: &str) {
    let kind = if status.starts_with('5') { "server_error" } else { "invalid_request_error" };
    respond(c, status, &openai::json(&ErrorBody::new(kind, None, message))).ok();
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

fn message_of(m: &Json) -> Result<Msg, String> {
    let string = |j: &Json, k: &str| match j.get(k) {
        Some(Json::Str(s)) => s.clone(),
        _ => String::new(),
    };
    let role = match m.get("role") {
        Some(Json::Str(r)) if r == "system" || r == "developer" => "system",
        Some(Json::Str(r)) if r == "user" => "user",
        Some(Json::Str(r)) if r == "assistant" => "model",
        Some(Json::Str(r)) if r == "tool" => "tool",
        _ => return Err("role must be system, developer, user, assistant or tool".into()),
    };
    let mut calls = Vec::new();
    if let Some(Json::Arr(a)) = m.get("tool_calls") {
        for c in a {
            let f = c.get("function").ok_or("tool call without a function")?;
            let args = match f.get("arguments") {
                Some(Json::Str(s)) if !s.trim().is_empty() => parse_json(s.as_bytes()).map_err(|e| format!("tool call arguments: {e}"))?,
                Some(o @ Json::Obj(_)) => o.clone(),
                _ => Json::Obj(Default::default()),
            };
            calls.push((string(c, "id"), string(f, "name"), args));
        }
    }
    let text = match m.get("content") {
        Some(Json::Null) | None if !calls.is_empty() => String::new(),
        Some(c) => text_of(c)?,
        None => return Err("message without content".into()),
    };
    let reasoning = string(m, "reasoning_content");
    Ok(Msg { role: role.into(), text, reasoning, calls, call_id: string(m, "tool_call_id"), name: string(m, "name") })
}

/// `tools` and `tool_choice`: the functions to declare, and the start of the answer when a call is required.
fn tools_of(j: &Json) -> Result<(Vec<Json>, Option<String>), String> {
    let mut tools = Vec::new();
    match j.get("tools") {
        None | Some(Json::Null) => {}
        Some(Json::Arr(a)) => {
            for t in a {
                let f = t.get("function").filter(|f| matches!(f.get("name"), Some(Json::Str(_)))).ok_or("each tool must be {\"type\": \"function\", \"function\": {\"name\": ...}}")?;
                tools.push(f.clone());
            }
        }
        _ => return Err("tools must be an array".into()),
    }
    let forced = match j.get("tool_choice") {
        None | Some(Json::Null) => None,
        Some(Json::Str(s)) if s == "auto" => None,
        Some(Json::Str(s)) if s == "none" => return Ok((Vec::new(), None)),
        Some(Json::Str(s)) if s == "required" && !tools.is_empty() => Some("<|tool_call>".to_string()),
        Some(c) => match c.get("function").and_then(|f| f.get("name")) {
            Some(Json::Str(n)) if tools.iter().any(|t| matches!(t.get("name"), Some(Json::Str(x)) if x == n)) => Some(format!("<|tool_call>call:{n}{{")),
            _ => return Err("tool_choice must be auto, none, required or name one of the tools".into()),
        },
    };
    Ok((tools, forced))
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
            messages.push(message_of(m)?);
        }
        let messages = one_system(messages)?;
        let (tools, forced) = tools_of(&j)?;
        let stop = match j.get("stop") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Str(s)) => vec![s.clone()],
            Some(Json::Arr(a)) if a.len() <= 4 => a.iter().map(|v| if let Json::Str(s) = v { Ok(s.clone()) } else { Err("stop must hold strings".to_string()) }).collect::<Result<_, _>>()?,
            _ => return Err("stop must be a string or up to 4 strings".into()),
        };
        let max_tokens = num("max_completion_tokens", 1.0, 1e9)?.or(num("max_tokens", 1.0, 1e9)?).map(|v| v as usize);
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        let sampling = SampleCfg {
            temp: num("temperature", 0.0, 2.0)?.unwrap_or(if tools.is_empty() { 0.7 } else { 0.3 }) as f32,
            top_p: num("top_p", 0.0, 1.0)?.unwrap_or(0.95) as f32,
            top_k: num("top_k", 0.0, 1e6)?.unwrap_or(64.0) as usize,
            seed: num("seed", 0.0, 9e15)?.map(|v| v as u64).unwrap_or(now),
            frequency_penalty: num("frequency_penalty", -2.0, 2.0)?.unwrap_or(0.0) as f32,
            presence_penalty: num("presence_penalty", -2.0, 2.0)?.unwrap_or(0.0) as f32,
            repeat_last_n: 256,
            penalize_prompt: false,
            no_empty: true,
            ..SampleCfg::default()
        };
        // `"stream": true|false` decides; a request that says neither follows --stream
        let stream = match j.get("stream") {
            Some(Json::Bool(b)) => *b,
            _ => stream_default,
        };
        let think = match j.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")).or_else(|| j.get("enable_thinking")) {
            None | Some(Json::Null) => effort_thinks(j.get("reasoning_effort")),
            Some(Json::Bool(b)) => Some(*b),
            _ => return Err("enable_thinking must be true or false".into()),
        };
        let include_usage = matches!(j.get("stream_options").and_then(|o| o.get("include_usage")), Some(Json::Bool(true)));
        let grammar = grammar_of(&j)?;
        if grammar.is_some() && !tools.is_empty() {
            return Err("tools cannot be combined with constrained output".into());
        }
        let stop = stop.into_iter().filter(|s: &String| !s.is_empty()).collect();
        Ok(Job { conn: conn.try_clone().map_err(|e| e.to_string())?, messages, tools, forced, sampling, max_tokens, stop, stream, think, grammar, include_usage, responses: None })
    })();
    match parsed {
        Ok(job) => Ok(job),
        Err(e) => Err((conn, e)),
    }
}

/// Gemma has one system turn, at the start: clients may send several or send them late, so join them there.
fn one_system(messages: Vec<Msg>) -> Result<Vec<Msg>, String> {
    let (system, mut messages): (Vec<_>, Vec<_>) = messages.into_iter().partition(|m| m.role == "system");
    if !system.is_empty() {
        let text = system.into_iter().map(|m| m.text).collect::<Vec<_>>().join("\n\n");
        messages.insert(0, Msg { role: "system".into(), text, ..Msg::default() });
    }
    if !messages.iter().any(|m| m.role == "user") {
        return Err("messages need at least one user message".into());
    }
    Ok(messages)
}

fn responses_job(conn: TcpStream, body: &[u8], stream_default: bool) -> Result<Job, (TcpStream, String)> {
    let parsed = (|| -> Result<_, String> {
        let j = parse_json(body)?;
        let num = |k: &str| match j.get(k) {
            Some(Json::Num(v)) if v.is_finite() && *v >= 0.0 => Some(*v),
            _ => None,
        };
        let messages = one_system(responses::messages(&j)?)?;
        let tools = responses::Tools::of(&j);
        let forced = match j.get("tool_choice") {
            Some(Json::Str(s)) if s == "required" && !tools.functions.is_empty() => Some("<|tool_call>".to_string()),
            _ => None,
        };
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        // clients of this API (coding agents) send no temperature; a low one keeps tool calls well formed
        let sampling = SampleCfg {
            temp: num("temperature").map_or(if tools.functions.is_empty() { 0.7 } else { 0.3 }, |v| v.min(2.0) as f32),
            top_p: num("top_p").map_or(0.95, |v| v.min(1.0) as f32),
            top_k: 64,
            seed: now,
            repeat_last_n: 256,
            penalize_prompt: false,
            no_empty: true,
            ..SampleCfg::default()
        };
        let max_tokens = Some(num("max_output_tokens").map_or(4096, |v| v.max(1.0) as usize));
        let think = effort_thinks(j.get("reasoning").and_then(|r| r.get("effort")));
        let stream = match j.get("stream") {
            Some(Json::Bool(b)) => *b,
            _ => stream_default,
        };
        let functions = tools.functions.clone();
        Ok((messages, functions, forced, sampling, max_tokens, stream, think, responses::Writer::new(tools)))
    })();
    match parsed {
        Ok((messages, tools, forced, sampling, max_tokens, stream, think, writer)) => {
            Ok(Job { conn, messages, tools, forced, sampling, max_tokens, stop: Vec::new(), stream, think, grammar: None, include_usage: false, responses: Some(writer) })
        }
        Err(e) => Err((conn, e)),
    }
}

/// `reasoning_effort`: "none" and "minimal" turn thinking off, any other level on.
fn effort_thinks(effort: Option<&Json>) -> Option<bool> {
    match effort {
        Some(Json::Str(e)) => Some(e != "none" && e != "minimal"),
        _ => None,
    }
}

/// Route one connection: answer directly, or hand the chat request to the engine queue.
/// What a stream sends to the client as it is generated.
enum Piece<'a> {
    Content(&'a str),
    Reasoning(&'a str),
    /// a finished call and its index
    Call(usize, &'a (String, String, String)),
}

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
            let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
            respond(&mut c, "200 OK", &openai::json(&ModelList::one(&sh.model_id, created))).ok();
        }
        ("POST", path @ ("/v1/chat/completions" | "/v1/responses")) => match if path == "/v1/responses" { responses_job(c, &req.body, sh.stream) } else { chat_job(c, &req.body, sh.stream) } {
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
    /// thinking for requests that do not say
    think: bool,
    /// longest speculative draft (0 = off)
    spec_k: usize,
    /// a multi-token-prediction drafter is loaded (--mtp)
    mtp: bool,
    served: u64,
}

/// Small models often write a call as text instead: `<action>` around a (fenced) JSON object
/// `{"action": name, ...arguments}` or `{"name": name, "arguments": {...}}`. Returns where the block is, and the call
/// if it names an offered tool.
fn action_call(text: &str, tools: &[Json]) -> Option<(usize, usize, String, String)> {
    let start = text.find(ACTION)?;
    let end = text[start..].find("</action>").map_or(text.len(), |i| start + i + "</action>".len());
    let block = &text[start..end];
    let Json::Obj(mut o) = parse_json(block[block.find('{')?..=block.rfind('}')?].as_bytes()).ok()? else { return None };
    let Some(Json::Str(name)) = o.remove("action").or_else(|| o.remove("name")) else { return None };
    if !tools.iter().any(|t| matches!(t.get("name"), Some(Json::Str(x)) if *x == name)) {
        return None;
    }
    let args = match o.remove("arguments") {
        Some(a @ Json::Obj(_)) => a,
        _ => Json::Obj(o),
    };
    Some((start, end, name, dump(&args)))
}

const ACTION: &str = "<action>";

/// True when an answer ends by saying what it is about to do ("I'll try dir instead.") instead of doing it.
fn announces(answer: &str) -> bool {
    // a full stop ends a sentence only before a space, so that "README.md" stays whole
    let line = answer.trim_end().trim_end_matches(['.', '!', ':']).rsplit('\n').next().unwrap_or("");
    let last = line.rsplit(". ").next().unwrap_or("").rsplit("! ").next().unwrap_or("").trim();
    let last = last.to_lowercase().replace('\u{2019}', "'");
    !last.ends_with('?')
        && !last.starts_with("if ")
        && !last.contains("you") // said to the user, not an action
        && !last.contains("let me know")
        && ["i'll ", "i will ", "i am going to ", "i'm going to ", "let me ", "let's ", "now i "].iter().any(|p| last.contains(p))
}

impl Engine<'_> {
    fn run(&mut self, mut job: Job) {
        let m: &Model = self.session.m;
        let think = job.think.unwrap_or(self.think);
        let mut prompt = render(&job.messages, &job.tools, think);
        // after a tool response a thinking answer starts inside its thought channel
        let thinking = prompt.ends_with("<|channel>thought\n");
        prompt.push_str(job.forced.as_deref().unwrap_or(""));
        let ids = match gemma_encode(&self.tokenizer, &prompt) {
            Ok(i) => m.bos.into_iter().chain(i).collect::<Vec<u32>>(),
            Err(e) => return error(&mut job.conn, "400 Bad Request", &e),
        };
        // thoughts count as output: give a thinking answer more room
        let mut n = job.max_tokens.unwrap_or(if think { self.default_max.max(4096) } else { self.default_max }).min(self.default_max.max(8192));
        if let Some(ctx) = self.ctx {
            if ids.len() >= ctx {
                let msg = format!("the prompt has {} tokens, the context limit is {ctx}", ids.len());
                return match job.responses.as_mut() {
                    Some(w) => w.fail(&mut job.conn, false, "context_length_exceeded", &msg),
                    None => error(&mut job.conn, "400 Bad Request", &msg),
                };
            }
            n = n.min(ctx - ids.len());
        }
        self.served += 1;
        let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let id = format!("chatcmpl-{created}-{}", self.served);
        let wire = openai::Stream { id: &id, created, model: &self.model_id };
        if let Some(w) = job.responses.as_mut() {
            if w.start(&mut job.conn, job.stream, self.served, created, &self.model_id).is_err() {
                return;
            }
        } else if job.stream {
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            let first = wire.chunk(Delta { role: Some("assistant"), content: Some(""), ..Delta::default() }, None);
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
        let (mut reasoning, mut inside, mut label) = (String::new(), thinking && job.forced.is_none(), false);
        // a tool call being written (`call:name{...}`), and the finished ones as (id, name, arguments)
        let token = |s: &str| self.tokenizer.token_to_id(s);
        let (call_open, call_close, quote) = (token("<|tool_call>"), token("<tool_call|>"), token("<|\"|>"));
        let mut call: Option<String> = job.forced.as_ref().map(|f| f["<|tool_call>".len()..].to_string());
        let mut calls: Vec<(String, String, String)> = Vec::new();
        let (use_tools, served) = (!job.tools.is_empty(), self.served);
        let eos: Vec<u32> = (0..m.cfg.vocab as u32).filter(|&t| m.cfg.is_eos(t)).collect();
        let detok_ref = detok;
        let mut constraint = job.grammar.take().map(|g| {
            let think = match channel {
                (Some(o), Some(c)) if think => Some((o, c)),
                _ => None,
            };
            Constraint::new(g, Box::new(move |t| detok_ref.bytes(t)), eos, think)
        });
        let (spec_k, use_mtp) = (self.spec_k, self.mtp);
        let session = &mut self.session;
        let (conn, stop, stream) = (&mut job.conn, &job.stop, job.stream);
        let writer = &mut job.responses;
        let mut send = |piece: Piece| {
            if let Some(w) = writer.as_mut() {
                // the text streams as it comes; calls are reported together at the end, reasoning not at all
                return matches!(piece, Piece::Content(t) if w.delta(conn, t).is_err());
            }
            let out = match piece {
                Piece::Content(t) => wire.chunk(Delta { content: Some(t), ..Delta::default() }, None),
                Piece::Reasoning(t) => wire.chunk(Delta { reasoning_content: Some(t), ..Delta::default() }, None),
                Piece::Call(i, c) => wire.call(i, c),
            };
            conn.write_all(out.as_bytes()).and_then(|_| conn.flush()).is_err()
        };
        let t = Instant::now();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut on_token = |tok: u32| {
                made += 1;
                stopped = false; // a continued answer goes on after its first end marker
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
                if use_tools && Some(tok) == call_open {
                    if stream && text.len() > sent {
                        gone = send(Piece::Content(&text[sent..]));
                    }
                    sent = text.len();
                    call = Some(String::new());
                    return !gone;
                }
                if let Some(buf) = call.as_mut() {
                    if Some(tok) == call_close {
                        match parse_call(buf) {
                            Some((name, args)) => {
                                let c = (format!("call_{created}{served}_{}", calls.len()), name, dump(&args));
                                if stream {
                                    gone = send(Piece::Call(calls.len(), &c));
                                }
                                calls.push(c);
                            }
                            None => text.push_str(buf),
                        }
                        call = None;
                    } else if Some(tok) == quote {
                        buf.push_str("<|\"|>");
                    } else {
                        buf.push_str(&utf8.push(detok.bytes(tok)));
                    }
                    return !gone;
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
                            gone = send(Piece::Reasoning(&piece));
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
                    let held = use_tools.then_some(ACTION);
                    for s in stop.iter().map(String::as_str).chain(held) {
                        for l in (1..s.len()).rev() {
                            if l > keep && s.is_char_boundary(l) && text[sent..].ends_with(&s[..l]) {
                                keep = l;
                                break;
                            }
                        }
                    }
                }
                let mut upto = text.len() - keep;
                if use_tools {
                    if let Some(at) = text[sent..].find(ACTION) {
                        upto = upto.min(sent + at);
                    }
                }
                if stream && upto > sent {
                    gone = send(Piece::Content(&text[sent..upto]));
                }
                sent = upto;
                !stopped && !gone
            };
            // speculative decoding (prompt lookup) where the output is free text; a grammar keeps the plain loop
            let (mut out, stats) = if spec_k > 0 && constraint.is_none() {
                generate_spec(session, &ids, n, &job.sampling, spec_k, use_mtp, &mut on_token)
            } else {
                generate_constrained(session, &ids, n, &job.sampling, constraint.as_mut(), &mut on_token)
            };
            // a reply of thoughts alone shows the client nothing and ends its turn: close the thought, ask on
            if let (None, true, (Some(begin), Some(end))) = (&job.forced, think, channel) {
                let ended = out.last().is_some_and(|&t| m.cfg.is_eos(t));
                let closed = out.iter().rposition(|&t| t == end);
                let answer = match closed {
                    Some(i) => &out[i + 1..],
                    None if thinking || out.contains(&begin) => &[],
                    None => &out[..],
                };
                let silent = answer.iter().all(|&t| detok.bytes(t).iter().all(u8::is_ascii_whitespace));
                if ended && silent && !call_open.is_some_and(|c| out.contains(&c)) {
                    out.pop();
                    if closed.is_none() {
                        out.push(end);
                        on_token(end);
                    }
                    let again: Vec<u32> = ids.iter().copied().chain(out.iter().copied()).collect();
                    let (more, _) = generate_constrained(session, &again, n.max(512), &job.sampling, None, &mut on_token);
                    out.extend(more);
                }
            }
            // small models often stop right after announcing a command: continue the turn with the call itself
            if let (true, None, Some(open)) = (use_tools, &job.forced, call_open) {
                let ended = out.last().is_some_and(|&t| m.cfg.is_eos(t));
                let said: Vec<u8> = out.iter().flat_map(|&t| detok.bytes(t).to_vec()).collect();
                if ended && !out.contains(&open) && announces(&String::from_utf8_lossy(&said)) {
                    out.pop();
                    out.push(open);
                    on_token(open);
                    let again: Vec<u32> = ids.iter().copied().chain(out.iter().copied()).collect();
                    let (more, _) = generate_constrained(session, &again, n.max(512), &job.sampling, None, &mut on_token);
                    out.extend(more);
                }
            }
            (out, stats)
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
                if let Some(w) = job.responses.as_mut() {
                    let code = if msg.contains("does not fit") { "context_length_exceeded" } else { "server_error" };
                    w.fail(&mut job.conn, job.stream, code, &msg);
                } else if job.stream {
                    job.conn.write_all(openai::sse(&ErrorBody::new("server_error", None, &msg)).as_bytes()).ok();
                } else {
                    error(&mut job.conn, "500 Internal Server Error", &msg);
                }
                return;
            }
        };
        // a call that was cut off is returned as plain text, so that nothing is lost
        if let Some(cut) = call.take() {
            text.push_str(&cut);
        }
        if use_tools {
            if let Some((start, end, name, args)) = action_call(&text, &job.tools) {
                let c = (format!("call_{created}{served}_{}", calls.len()), name, args);
                text.replace_range(start..end, "");
                text.truncate(text.trim_end().len());
                sent = sent.min(text.len());
                if job.stream && job.responses.is_none() {
                    job.conn.write_all(wire.call(calls.len(), &c).as_bytes()).ok();
                }
                calls.push(c);
            }
        }
        let finish = if !calls.is_empty() { "tool_calls" } else if stopped { "stop" } else { "length" };
        if let Some(w) = job.responses.as_mut() {
            let usage = responses::Usage { input: ids.len(), output: made };
            w.finish(&mut job.conn, job.stream, &text, &text[sent.min(text.len())..], &calls, usage, finish == "length").ok();
        } else if job.stream {
            let mut tail = String::new();
            if text.len() > sent {
                tail = wire.chunk(Delta { content: Some(&text[sent..]), ..Delta::default() }, None);
            }
            tail.push_str(&wire.chunk(Delta::default(), Some(finish)));
            if job.include_usage {
                tail.push_str(&wire.usage(Usage::new(ids.len(), made)));
            }
            tail.push_str("data: [DONE]\n\n");
            job.conn.write_all(tail.as_bytes()).ok();
        } else {
            let answer = Completion {
                id: &id,
                object: "chat.completion",
                created,
                model: &self.model_id,
                choices: [Choice {
                    index: 0,
                    message: Message {
                        role: "assistant",
                        content: if text.is_empty() && !calls.is_empty() { None } else { Some(&text) },
                        reasoning_content: (!reasoning.is_empty()).then_some(reasoning.as_str()),
                        tool_calls: calls.iter().map(ToolCall::of).collect(),
                    },
                    finish_reason: finish,
                }],
                usage: Usage::new(ids.len(), made),
            };
            respond(&mut job.conn, "200 OK", &openai::json(&answer)).ok();
        }
        // counts and timing only: never request contents or keys
        eprintln!("[serve] #{}: {} prompt tokens, {made} generated, {} tools offered, {} tool calls, thinking {}, {}/{} drafted tokens accepted, {:.1}s ({:.1} tok/s generation)", self.served, ids.len(), job.tools.len(), calls.len(), if think { "on" } else { "off" }, stats.accepted, stats.drafted, t.elapsed().as_secs_f64(), stats.gen_tps());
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
        eprintln!("usage: trit-serve --model M.trit [--api-key K] [--host 127.0.0.1] [--port 8080] [--backend auto] [--ctx N] [--max-tokens N] [--stream] [--think] [--spec-k N] [--mtp DIR | --no-mtp] [--batch N] [--threads N] [--gpus 0]");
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

    // --mtp <dir>: Google's Gemma 4 "assistant" drafter, as a source of speculative drafts
    // (not given: the drafter next to an E2B model file, models/gemma4_e2b_assistant, is used when it is there)
    let auto_dir = std::path::Path::new(&model_p).parent().map(|d| d.join("gemma4_e2b_assistant"));
    let auto = (model_p.to_ascii_lowercase().contains("e2b") && !args.iter().any(|a| a == "--no-mtp"))
        .then(|| auto_dir.filter(|d| d.join("model.safetensors").exists()))
        .flatten()
        .map(|d| d.to_string_lossy().into_owned());
    let mtp = match get("--mtp").or(auto) {
        Some(dir) => match be.load_mtp(&dir) {
            Ok(()) => true,
            Err(er) => {
                eprintln!("[mtp] not used: {er}");
                false
            }
        },
        None => false,
    };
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

    let mut engine = Engine { session, tokenizer, detok: Detok::for_model(&m), model_id, ctx, default_max: num("--max-tokens").unwrap_or(1024), served: 0, think: std::env::args().any(|a| a == "--think"), spec_k: num("--spec-k").unwrap_or(4), mtp };
    for job in rx {
        engine.run(job);
    }
}
