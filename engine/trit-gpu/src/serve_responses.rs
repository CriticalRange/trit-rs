//! The OpenAI Responses API (`POST /v1/responses`) for trit-serve: request items in, response object or event
//! stream out. Stateless: `previous_response_id` is not supported, the client sends the whole conversation.

use std::cell::Cell;
use std::io::Write;
use std::net::TcpStream;
use trit::gemma_tools::{dump, Msg};
use trit::json::Json;

use super::openai::*;
use super::parse_json;

fn string(j: &Json, k: &str) -> String {
    match j.get(k) {
        Some(Json::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn s(v: &str) -> Json {
    Json::Str(v.to_string())
}

/// Content of a message or tool output: a string, or an array of text parts.
fn text(content: Option<&Json>) -> Result<String, String> {
    match content {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(t)) => Ok(t.clone()),
        Some(Json::Arr(parts)) => {
            let mut o = Vec::new();
            for p in parts {
                match string(p, "type").as_str() {
                    "input_text" | "output_text" | "text" | "summary_text" => o.push(string(p, "text")),
                    "refusal" => o.push(string(p, "refusal")),
                    "input_image" => o.push("[image: this model cannot see images]".into()),
                    t => return Err(format!("unsupported content part {t:?}")),
                }
            }
            Ok(o.join("\n"))
        }
        Some(other) => Ok(dump(other)),
    }
}

/// `instructions` and `input` as the server's messages.
pub fn messages(j: &Json) -> Result<Vec<Msg>, String> {
    if j.get("previous_response_id").is_some_and(|v| !matches!(v, Json::Null)) {
        return Err("previous_response_id is not supported: send the whole conversation in input".into());
    }
    let msg = |role: &str, text: String| Msg { role: role.into(), text, ..Msg::default() };
    let mut out = Vec::new();
    let instructions = string(j, "instructions");
    if !instructions.is_empty() {
        out.push(msg("system", instructions));
    }
    let items = match j.get("input") {
        Some(Json::Str(t)) => {
            out.push(msg("user", t.clone()));
            return Ok(out);
        }
        Some(Json::Arr(a)) => a,
        _ => return Err("input must be a string or an array of items".into()),
    };
    for it in items {
        match string(it, "type").as_str() {
            "" | "message" => {
                let role = match string(it, "role").as_str() {
                    "system" | "developer" => "system",
                    "user" => "user",
                    "assistant" => "model",
                    r => return Err(format!("unsupported role {r:?}")),
                };
                out.push(msg(role, text(it.get("content"))?));
            }
            kind @ ("function_call" | "custom_tool_call") => {
                let args = if kind == "function_call" {
                    parse_json(string(it, "arguments").as_bytes()).unwrap_or_else(|_| obj(vec![]))
                } else {
                    obj(vec![("input", s(&string(it, "input")))])
                };
                // calls belong to the model turn they follow
                if !out.last().is_some_and(|m| m.role == "model") {
                    out.push(msg("model", String::new()));
                }
                out.last_mut().unwrap().calls.push((string(it, "call_id"), string(it, "name"), args));
            }
            "function_call_output" | "custom_tool_call_output" => {
                let mut m = msg("tool", text(it.get("output"))?);
                m.call_id = string(it, "call_id");
                out.push(m);
            }
            // reasoning and item kinds of hosted tools carry nothing this model can use
            _ => {}
        }
    }
    Ok(out)
}

/// The tools of a request: what the model is told, and how a call has to be reported.
#[derive(Default)]
pub struct Tools {
    pub functions: Vec<Json>,
    /// free-form (`custom`) tools: declared with one string argument `input`
    custom: Vec<String>,
    /// (tool name, namespace) of tools that came inside a namespace
    spaces: Vec<(String, String)>,
}

impl Tools {
    fn add(&mut self, t: &Json, space: Option<&str>) {
        let name = string(t, "name");
        match string(t, "type").as_str() {
            "function" if !name.is_empty() => self.functions.push(t.clone()),
            "custom" if !name.is_empty() => {
                let input = obj(vec![("type", s("string")), ("description", s("The whole input of the tool, as plain text"))]);
                let parameters = obj(vec![("type", s("object")), ("properties", obj(vec![("input", input)])), ("required", Json::Arr(vec![s("input")]))]);
                self.functions.push(obj(vec![("name", s(&name)), ("description", s(&string(t, "description"))), ("parameters", parameters)]));
                self.custom.push(name.clone());
            }
            "namespace" => {
                if let Some(Json::Arr(a)) = t.get("tools") {
                    a.iter().for_each(|x| self.add(x, Some(&name)));
                }
                return;
            }
            // hosted tools (web search, ...) do not exist here
            _ => return,
        }
        if let Some(sp) = space {
            self.spaces.push((name, sp.to_string()));
        }
    }

    pub fn of(j: &Json) -> Tools {
        let mut o = Tools::default();
        if string(j, "tool_choice") != "none" {
            if let Some(Json::Arr(a)) = j.get("tools") {
                a.iter().for_each(|t| o.add(t, None));
            }
        }
        o
    }
}

/// One response being written: ids, event numbering, and whether the text item has been announced.
pub struct Writer {
    pub tools: Tools,
    id: String,
    created: u64,
    model: String,
    seq: Cell<u64>,
    text_open: bool,
}

pub struct Usage {
    pub input: usize,
    pub output: usize,
}

type Call = (String, String, String);

impl Writer {
    pub fn new(tools: Tools) -> Writer {
        Writer { tools, id: String::new(), created: 0, model: String::new(), seq: Cell::new(0), text_open: false }
    }

    fn event(&self, conn: &mut TcpStream, event: Event) -> std::io::Result<()> {
        let n = self.seq.get();
        self.seq.set(n + 1);
        let v = serde_json::to_value(Framed { sequence_number: n, event }).expect("events serialize");
        conn.write_all(format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or("")).as_bytes())?;
        conn.flush()
    }

    fn response<'a>(&'a self, status: &'a str, output: Vec<Item<'a>>) -> ResponseObject<'a> {
        ResponseObject { id: &self.id, object: "response", created_at: self.created, model: &self.model, status, output, usage: None, incomplete_details: None, error: None }
    }

    fn msg_id(&self) -> String {
        format!("msg_{}", self.id)
    }

    fn message_item<'a>(&self, status: &'a str, content: Vec<Part<'a>>) -> Item<'a> {
        Item::Message { id: self.msg_id(), status, role: "assistant", content }
    }

    /// Set the ids; for a stream, also send the HTTP head and the opening events.
    pub fn start(&mut self, conn: &mut TcpStream, stream: bool, number: u64, created: u64, model: &str) -> std::io::Result<()> {
        (self.id, self.created, self.model) = (format!("resp_{created}_{number}"), created, model.to_string());
        if !stream {
            return Ok(());
        }
        conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
        self.event(conn, Event::Created { response: self.response("in_progress", Vec::new()) })?;
        self.event(conn, Event::InProgress { response: self.response("in_progress", Vec::new()) })
    }

    pub fn delta(&mut self, conn: &mut TcpStream, text: &str) -> std::io::Result<()> {
        let item = self.msg_id();
        if !self.text_open {
            self.text_open = true;
            self.event(conn, Event::ItemAdded { output_index: 0, item: self.message_item("in_progress", Vec::new()) })?;
            self.event(conn, Event::PartAdded { item_id: &item, output_index: 0, content_index: 0, part: Part::text("") })?;
        }
        self.event(conn, Event::TextDelta { item_id: &item, output_index: 0, content_index: 0, delta: text })
    }

    /// (is it a free-form tool, the payload to report): a custom tool's payload is its `input` argument.
    fn payload(&self, call: &Call) -> (bool, String) {
        if self.tools.custom.contains(&call.1) {
            (true, parse_json(call.2.as_bytes()).ok().map(|a| string(&a, "input")).unwrap_or_default())
        } else {
            (false, call.2.clone())
        }
    }

    /// A call as an output item; `shown` is what it carries as arguments or input.
    fn call_item<'a>(&'a self, call: &'a Call, custom: bool, status: &'a str, shown: &'a str) -> Item<'a> {
        let namespace = self.tools.spaces.iter().find(|x| x.0 == call.1).map(|x| x.1.as_str());
        let id = format!("fc_{}", call.0);
        if custom {
            Item::CustomToolCall { id, call_id: &call.0, name: &call.1, namespace, input: shown, status }
        } else {
            Item::FunctionCall { id, call_id: &call.0, name: &call.1, namespace, arguments: shown, status }
        }
    }

    /// The rest of the answer. `unsent` is the part of `text` a stream has not had yet.
    pub fn finish(&mut self, conn: &mut TcpStream, stream: bool, text: &str, unsent: &str, calls: &[Call], usage: Usage, cut: bool) -> std::io::Result<()> {
        let status = if cut { "incomplete" } else { "completed" };
        if stream && !unsent.is_empty() {
            self.delta(conn, unsent)?;
        }
        let msg_id = self.msg_id();
        let mut output = Vec::new();
        if !text.is_empty() || self.text_open {
            if stream {
                if !self.text_open {
                    self.delta(conn, "")?;
                }
                self.event(conn, Event::TextDone { item_id: &msg_id, output_index: 0, content_index: 0, text })?;
                self.event(conn, Event::PartDone { item_id: &msg_id, output_index: 0, content_index: 0, part: Part::text(text) })?;
                self.event(conn, Event::ItemDone { output_index: 0, item: self.message_item("completed", vec![Part::text(text)]) })?;
            }
            output.push(self.message_item("completed", vec![Part::text(text)]));
        }
        let payloads: Vec<(bool, String)> = calls.iter().map(|c| self.payload(c)).collect();
        for (call, (custom, value)) in calls.iter().zip(&payloads) {
            let index = output.len();
            if stream {
                let item_id = format!("fc_{}", call.0);
                self.event(conn, Event::ItemAdded { output_index: index, item: self.call_item(call, *custom, "in_progress", "") })?;
                if *custom {
                    self.event(conn, Event::InputDelta { item_id: &item_id, output_index: index, delta: value })?;
                    self.event(conn, Event::InputDone { item_id: &item_id, output_index: index, input: value })?;
                } else {
                    self.event(conn, Event::ArgsDelta { item_id: &item_id, output_index: index, delta: value })?;
                    self.event(conn, Event::ArgsDone { item_id: &item_id, output_index: index, arguments: value })?;
                }
                self.event(conn, Event::ItemDone { output_index: index, item: self.call_item(call, *custom, "completed", value) })?;
            }
            output.push(self.call_item(call, *custom, "completed", value));
        }
        let mut response = self.response(status, output);
        response.usage = Some(ResponseUsage::new(usage.input, usage.output));
        if cut {
            response.incomplete_details = Some(Incomplete { reason: "max_output_tokens" });
        }
        if stream {
            self.event(conn, if cut { Event::Incomplete { response } } else { Event::Completed { response } })
        } else {
            super::respond(conn, "200 OK", &json(&response))
        }
    }

    /// An error after `start`, or instead of it. `code` tells the client what it can do about it.
    pub fn fail(&mut self, conn: &mut TcpStream, stream: bool, code: &str, message: &str) {
        if stream {
            let mut response = self.response("failed", Vec::new());
            response.error = Some(ResponseError { code, message });
            self.event(conn, Event::Failed { response }).ok();
        } else {
            super::respond(conn, "400 Bad Request", &json(&ErrorBody::new("invalid_request_error", Some(code), message))).ok();
        }
    }
}
