//! Gemma 4 tool calling: the parts of the HF chat_template.jinja that carry tools, and the model's call syntax
//! `<|tool_call>call:name{key:<|"|>text<|"|>,n:1}<tool_call|>` read back into JSON.

use crate::json::Json;

const Q: &str = "<|\"|>";

/// One message of a conversation. `role` is "system" | "user" | "model" | "tool".
#[derive(Clone, Debug, Default)]
pub struct Msg {
    pub role: String,
    pub text: String,
    pub reasoning: String,
    /// calls made by a model message: (id, function name, arguments object)
    pub calls: Vec<(String, String, Json)>,
    /// for a tool message: which call it answers, and the function name if the client gave it
    pub call_id: String,
    pub name: String,
}

/// JSON text of a value.
pub fn dump(j: &Json) -> String {
    match j {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Num(v) if v.is_finite() => v.to_string(),
        Json::Num(_) => "null".into(),
        Json::Str(s) => quote(s),
        Json::Arr(a) => format!("[{}]", a.iter().map(dump).collect::<Vec<_>>().join(",")),
        Json::Obj(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}:{}", quote(k), dump(v))).collect::<Vec<_>>().join(",")),
    }
}

fn quote(s: &str) -> String {
    let mut o = String::from("\"");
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
    o.push('"');
    o
}

/// The template's `dictsort`: keys in case-insensitive order.
fn sorted(j: &Json) -> Vec<(&String, &Json)> {
    let Json::Obj(m) = j else { return Vec::new() };
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by_key(|(k, _)| k.to_lowercase());
    v
}

fn text<'a>(j: &'a Json, k: &str) -> &'a str {
    match j.get(k) {
        Some(Json::Str(s)) => s,
        _ => "",
    }
}

fn truthy(j: Option<&Json>) -> bool {
    match j {
        None | Some(Json::Null) => false,
        Some(Json::Bool(b)) => *b,
        Some(Json::Num(v)) => *v != 0.0,
        Some(Json::Str(s)) => !s.is_empty(),
        Some(Json::Arr(a)) => !a.is_empty(),
        Some(Json::Obj(m)) => !m.is_empty(),
    }
}

/// `format_argument`; `quote_keys` is the template's `escape_keys`.
fn argument(j: &Json, quote_keys: bool) -> String {
    match j {
        Json::Str(s) => format!("{Q}{s}{Q}"),
        Json::Arr(a) => format!("[{}]", a.iter().map(|v| argument(v, quote_keys)).collect::<Vec<_>>().join(",")),
        Json::Obj(_) => {
            let kv = sorted(j).into_iter().map(|(k, v)| {
                let k = if quote_keys { format!("{Q}{k}{Q}") } else { k.clone() };
                format!("{k}:{}", argument(v, quote_keys))
            });
            format!("{{{}}}", kv.collect::<Vec<_>>().join(","))
        }
        other => dump(other),
    }
}

fn type_name(j: &Json) -> String {
    text(j, "type").to_uppercase()
}

fn required_list(j: &Json) -> String {
    let Json::Arr(a) = j else { return String::new() };
    a.iter().map(|v| if let Json::Str(s) = v { format!("{Q}{s}{Q}") } else { dump(v) }).collect::<Vec<_>>().join(",")
}

/// `format_parameters`: the property list of a schema.
fn parameters(props: &Json, filter_keys: bool) -> String {
    const STANDARD: [&str; 5] = ["description", "type", "properties", "required", "nullable"];
    let mut out = Vec::new();
    for (key, v) in sorted(props) {
        if filter_keys && STANDARD.contains(&key.as_str()) {
            continue;
        }
        let mut f = Vec::new();
        if truthy(v.get("description")) {
            f.push(format!("description:{Q}{}{Q}", text(v, "description")));
        }
        let ty = type_name(v);
        if ty == "STRING" && truthy(v.get("enum")) {
            f.push(format!("enum:{}", argument(v.at("enum"), true)));
        } else if ty == "ARRAY" {
            if let Some(items @ Json::Obj(_)) = v.get("items").filter(|i| truthy(Some(i))) {
                let mut parts = Vec::new();
                for (k, x) in sorted(items) {
                    if matches!(x, Json::Null) {
                        continue;
                    }
                    parts.push(match k.as_str() {
                        "properties" => format!("properties:{{{}}}", parameters(x, false)),
                        "required" => format!("required:[{}]", required_list(x)),
                        "type" => match x {
                            Json::Str(s) => format!("type:{Q}{}{Q}", s.to_uppercase()),
                            Json::Arr(a) => format!("type:[{}]", a.iter().map(|t| if let Json::Str(s) = t { format!("{Q}{}{Q}", s.to_uppercase()) } else { dump(t) }).collect::<Vec<_>>().join(",")),
                            other => format!("type:{}", dump(other)),
                        },
                        _ => format!("{k}:{}", argument(x, true)),
                    });
                }
                f.push(format!("items:{{{}}}", parts.join(",")));
            }
        }
        if truthy(v.get("nullable")) {
            f.push("nullable:true".into());
        }
        if ty == "OBJECT" {
            match v.get("properties") {
                Some(p @ Json::Obj(_)) => f.push(format!("properties:{{{}}}", parameters(p, false))),
                _ => f.push(format!("properties:{{{}}}", parameters(v, true))),
            }
            if truthy(v.get("required")) {
                f.push(format!("required:[{}]", required_list(v.at("required"))));
            }
        }
        f.push(format!("type:{Q}{ty}{Q}"));
        out.push(format!("{key}:{{{}}}", f.join(",")));
    }
    out.join(",")
}

/// `format_function_declaration`; `function` is the object under `tools[i].function`.
fn declaration(function: &Json) -> String {
    let mut o = format!("declaration:{}{{description:{Q}{}{Q}", text(function, "name"), text(function, "description"));
    if let Some(p) = function.get("parameters").filter(|p| truthy(Some(p))) {
        o.push_str(",parameters:{");
        if let Some(props) = p.get("properties").filter(|x| truthy(Some(x))) {
            o.push_str(&format!("properties:{{{}}},", parameters(props, false)));
        }
        if truthy(p.get("required")) {
            o.push_str(&format!("required:[{}],", required_list(p.at("required"))));
        }
        if truthy(p.get("type")) {
            o.push_str(&format!("type:{Q}{}{Q}}}", type_name(p)));
        }
    }
    o.push('}');
    o.trim().to_string()
}

/// The prompt text (without BOS) of a conversation that may declare and use tools. `messages` holds at most one system
/// message, first. Ends where the model has to continue.
pub fn render(messages: &[Msg], tools: &[Json], think: bool) -> String {
    let mut o = String::new();
    let system = messages.first().filter(|m| m.role == "system");
    if think || !tools.is_empty() || system.is_some() {
        o.push_str("<|turn>system\n");
        if think {
            o.push_str("<|think|>\n");
        }
        if let Some(s) = system {
            o.push_str(s.text.trim());
        }
        for t in tools {
            o.push_str(&format!("<|tool>{}<tool|>", declaration(t)));
        }
        o.push_str("<turn|>\n");
    }
    let rest = &messages[system.is_some() as usize..];
    let last_user = rest.iter().rposition(|m| m.role == "user");
    let (mut previous, mut answered, mut pending) = ("", false, false);
    for (i, m) in rest.iter().enumerate() {
        if m.role == "tool" {
            continue;
        }
        (answered, pending) = (false, false);
        if !(m.role == "model" && previous == "model") {
            o.push_str(&format!("<|turn>{}\n", m.role));
        }
        if !m.reasoning.is_empty() && last_user.is_none_or(|u| i > u) {
            o.push_str(&format!("<|channel>thought\n{}\n<channel|>", m.reasoning));
        }
        for (_, name, args) in &m.calls {
            let kv: Vec<_> = sorted(args).into_iter().map(|(k, v)| format!("{k}:{}", argument(v, false))).collect();
            o.push_str(&format!("<|tool_call>call:{name}{{{}}}<tool_call|>", kv.join(",")));
        }
        if !m.calls.is_empty() {
            for r in rest[i + 1..].iter().take_while(|r| r.role == "tool") {
                let name = m.calls.iter().find(|c| c.0 == r.call_id).map(|c| c.1.as_str()).unwrap_or(if r.name.is_empty() { "unknown" } else { &r.name });
                o.push_str(&format!("<|tool_response>response:{name}{{value:{Q}{}{Q}}}<tool_response|>", r.text));
                answered = true;
            }
            pending = !answered;
        }
        let content = if m.role == "model" {
            m.text.split("<channel|>").map(|p| p.split("<|channel>").next().unwrap_or("")).collect::<String>()
        } else {
            m.text.clone()
        };
        let content = content.trim();
        o.push_str(content);
        let next = rest[i + 1..].iter().find(|r| r.role != "tool");
        let continues = m.role == "model" && next.is_some_and(|n| n.role == "model") && (m.calls.is_empty() || answered);
        if pending {
            o.push_str("<|tool_response>");
        } else if !continues && !(answered && content.is_empty() && next.is_none()) {
            o.push_str("<turn|>\n");
        }
        previous = &m.role;
    }
    if !answered && !pending {
        o.push_str("<|turn>model\n");
    } else if answered && think {
        o.push_str("<|channel>thought\n");
    }
    o
}

/// The text between `<|tool_call>` and `<tool_call|>`, i.e. `call:name{...}`, as (name, arguments object).
/// None when it is cut off or not in that form.
pub fn parse_call(s: &str) -> Option<(String, Json)> {
    let s = s.trim().strip_prefix("call:")?;
    let at = s.find('{')?;
    let name = s[..at].trim().to_string();
    let mut rest = &s[at..];
    let args = value(&mut rest, 0)?;
    (!name.is_empty() && rest.trim().is_empty()).then_some((name, args))
}

fn value(s: &mut &str, depth: usize) -> Option<Json> {
    if depth > 32 {
        return None;
    }
    *s = s.trim_start();
    if let Some(r) = s.strip_prefix(Q) {
        let end = r.find(Q)?;
        *s = &r[end + Q.len()..];
        return Some(Json::Str(r[..end].to_string()));
    }
    if let Some(r) = s.strip_prefix('{') {
        *s = r;
        let mut m = std::collections::BTreeMap::new();
        loop {
            *s = s.trim_start();
            if let Some(r) = s.strip_prefix('}') {
                *s = r;
                return Some(Json::Obj(m));
            }
            let key = if s.starts_with(Q) {
                let Json::Str(k) = value(s, depth + 1)? else { return None };
                k
            } else {
                let end = s.find(':')?;
                let k = s[..end].trim().trim_matches('"').to_string();
                *s = &s[end..];
                k
            };
            *s = s.trim_start().strip_prefix(':')?;
            m.insert(key, value(s, depth + 1)?);
            *s = s.trim_start();
            if let Some(r) = s.strip_prefix(',') {
                *s = r;
            } else if !s.starts_with('}') {
                return None;
            }
        }
    }
    if let Some(r) = s.strip_prefix('[') {
        *s = r;
        let mut a = Vec::new();
        loop {
            *s = s.trim_start();
            if let Some(r) = s.strip_prefix(']') {
                *s = r;
                return Some(Json::Arr(a));
            }
            a.push(value(s, depth + 1)?);
            *s = s.trim_start();
            if let Some(r) = s.strip_prefix(',') {
                *s = r;
            } else if !s.starts_with(']') {
                return None;
            }
        }
    }
    let end = s.find([',', '}', ']'])?;
    let word = s[..end].trim();
    *s = &s[end..];
    Some(match word {
        "true" => Json::Bool(true),
        "false" => Json::Bool(false),
        "null" => Json::Null,
        _ => word.parse::<f64>().ok().filter(|v| v.is_finite()).map_or_else(|| Json::Str(word.to_string()), Json::Num),
    })
}
