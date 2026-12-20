//! The OpenAI wire formats trit-serve answers with, as typed structs. Every answer is built from these and written by
//! serde, so escaping, `null`s and field names cannot drift from the API. (Requests are still read with `trit::json`,
//! which gives the precise error messages.)

use serde::Serialize;

// ------------------------------------------------------------------------------------------------ shared
#[derive(Serialize)]
pub struct ErrorBody<'a> {
    pub error: ErrorDetail<'a>,
}

#[derive(Serialize)]
pub struct ErrorDetail<'a> {
    pub message: &'a str,
    #[serde(rename = "type")]
    pub kind: &'a str,
    pub param: Option<&'a str>,
    pub code: Option<&'a str>,
}

impl<'a> ErrorBody<'a> {
    pub fn new(kind: &'a str, code: Option<&'a str>, message: &'a str) -> Self {
        ErrorBody { error: ErrorDetail { message, kind, param: None, code } }
    }
}

#[derive(Serialize)]
pub struct ModelList<'a> {
    pub object: &'static str,
    pub data: [ModelEntry<'a>; 1],
}

#[derive(Serialize)]
pub struct ModelEntry<'a> {
    pub id: &'a str,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: &'static str,
}

impl<'a> ModelList<'a> {
    pub fn one(id: &'a str, created: u64) -> Self {
        ModelList { object: "list", data: [ModelEntry { id, object: "model", created, owned_by: "trit" }] }
    }
}

/// One server-sent-events line: `data: <json>` and a blank line.
pub fn sse<T: Serialize>(v: &T) -> String {
    format!("data: {}\n\n", serde_json::to_string(v).expect("answers serialize"))
}

pub fn json<T: Serialize>(v: &T) -> String {
    serde_json::to_string(v).expect("answers serialize")
}

// ------------------------------------------------------------------------------------------------ chat completions
#[derive(Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl Usage {
    pub fn new(prompt: usize, completion: usize) -> Self {
        Usage { prompt_tokens: prompt, completion_tokens: completion, total_tokens: prompt + completion }
    }
}

#[derive(Serialize)]
pub struct FunctionCall<'a> {
    pub name: &'a str,
    pub arguments: &'a str,
}

#[derive(Serialize)]
pub struct ToolCall<'a> {
    pub id: &'a str,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: FunctionCall<'a>,
}

impl<'a> ToolCall<'a> {
    pub fn of(c: &'a (String, String, String)) -> Self {
        ToolCall { id: &c.0, kind: "function", function: FunctionCall { name: &c.1, arguments: &c.2 } }
    }
}

#[derive(Serialize)]
pub struct Message<'a> {
    pub role: &'static str,
    /// `null` when the turn is only tool calls
    pub content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall<'a>>,
}

#[derive(Serialize)]
pub struct Choice<'a> {
    pub index: usize,
    pub message: Message<'a>,
    pub finish_reason: &'a str,
}

#[derive(Serialize)]
pub struct Completion<'a> {
    pub id: &'a str,
    pub object: &'static str,
    pub created: u64,
    pub model: &'a str,
    pub choices: [Choice<'a>; 1],
    pub usage: Usage,
}

// streaming: a tool call is announced by one delta (id, type, name, empty arguments) and then filled by deltas that
// carry only `index` and a piece of `arguments`
#[derive(Serialize, Default)]
pub struct FunctionDelta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<&'a str>,
}

#[derive(Serialize)]
pub struct ToolCallDelta<'a> {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<&'a str>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: FunctionDelta<'a>,
}

#[derive(Serialize, Default)]
pub struct Delta<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<[ToolCallDelta<'a>; 1]>,
}

#[derive(Serialize)]
pub struct ChunkChoice<'a> {
    pub index: usize,
    pub delta: Delta<'a>,
    pub finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub struct Chunk<'a> {
    pub id: &'a str,
    pub object: &'static str,
    pub created: u64,
    pub model: &'a str,
    pub choices: Vec<ChunkChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// Identity of one streamed answer.
pub struct Stream<'a> {
    pub id: &'a str,
    pub created: u64,
    pub model: &'a str,
}

impl Stream<'_> {
    pub fn chunk(&self, delta: Delta, finish: Option<&'static str>) -> String {
        sse(&Chunk { id: self.id, object: "chat.completion.chunk", created: self.created, model: self.model, choices: vec![ChunkChoice { index: 0, delta, finish_reason: finish }], usage: None })
    }

    /// The closing chunk of `stream_options.include_usage`: no choices, only the counts.
    pub fn usage(&self, usage: Usage) -> String {
        sse(&Chunk { id: self.id, object: "chat.completion.chunk", created: self.created, model: self.model, choices: Vec::new(), usage: Some(usage) })
    }

    /// A finished call as the deltas a client reassembles: the header, then the arguments.
    pub fn call(&self, index: usize, c: &(String, String, String)) -> String {
        let head = ToolCallDelta { index, id: Some(&c.0), kind: Some("function"), function: FunctionDelta { name: Some(&c.1), arguments: Some("") } };
        let args = ToolCallDelta { index, id: None, kind: None, function: FunctionDelta { name: None, arguments: Some(&c.2) } };
        self.chunk(Delta { tool_calls: Some([head]), ..Delta::default() }, None) + &self.chunk(Delta { tool_calls: Some([args]), ..Delta::default() }, None)
    }
}

// ------------------------------------------------------------------------------------------------ responses
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part<'a> {
    OutputText { text: &'a str, annotations: Vec<()> },
}

impl<'a> Part<'a> {
    pub fn text(text: &'a str) -> Self {
        Part::OutputText { text, annotations: Vec::new() }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Item<'a> {
    Message { id: String, status: &'a str, role: &'static str, content: Vec<Part<'a>> },
    FunctionCall {
        id: String,
        call_id: &'a str,
        name: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace: Option<&'a str>,
        arguments: &'a str,
        status: &'a str,
    },
    CustomToolCall {
        id: String,
        call_id: &'a str,
        name: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        namespace: Option<&'a str>,
        input: &'a str,
        status: &'a str,
    },
}

#[derive(Serialize)]
pub struct InputDetails {
    pub cached_tokens: usize,
}

#[derive(Serialize)]
pub struct OutputDetails {
    pub reasoning_tokens: usize,
}

#[derive(Serialize)]
pub struct ResponseUsage {
    pub input_tokens: usize,
    pub input_tokens_details: InputDetails,
    pub output_tokens: usize,
    pub output_tokens_details: OutputDetails,
    pub total_tokens: usize,
}

impl ResponseUsage {
    pub fn new(input: usize, output: usize) -> Self {
        ResponseUsage { input_tokens: input, input_tokens_details: InputDetails { cached_tokens: 0 }, output_tokens: output, output_tokens_details: OutputDetails { reasoning_tokens: 0 }, total_tokens: input + output }
    }
}

#[derive(Serialize)]
pub struct Incomplete {
    pub reason: &'static str,
}

#[derive(Serialize)]
pub struct ResponseError<'a> {
    pub code: &'a str,
    pub message: &'a str,
}

#[derive(Serialize)]
pub struct ResponseObject<'a> {
    pub id: &'a str,
    pub object: &'static str,
    pub created_at: u64,
    pub model: &'a str,
    pub status: &'a str,
    pub output: Vec<Item<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ResponseUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<Incomplete>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ResponseError<'a>>,
}

/// The stream events; the `type` of each is also its SSE `event:` name.
#[derive(Serialize)]
#[serde(tag = "type")]
pub enum Event<'a> {
    #[serde(rename = "response.created")]
    Created { response: ResponseObject<'a> },
    #[serde(rename = "response.in_progress")]
    InProgress { response: ResponseObject<'a> },
    #[serde(rename = "response.completed")]
    Completed { response: ResponseObject<'a> },
    #[serde(rename = "response.incomplete")]
    Incomplete { response: ResponseObject<'a> },
    #[serde(rename = "response.failed")]
    Failed { response: ResponseObject<'a> },
    #[serde(rename = "response.output_item.added")]
    ItemAdded { output_index: usize, item: Item<'a> },
    #[serde(rename = "response.output_item.done")]
    ItemDone { output_index: usize, item: Item<'a> },
    #[serde(rename = "response.content_part.added")]
    PartAdded { item_id: &'a str, output_index: usize, content_index: usize, part: Part<'a> },
    #[serde(rename = "response.content_part.done")]
    PartDone { item_id: &'a str, output_index: usize, content_index: usize, part: Part<'a> },
    #[serde(rename = "response.output_text.delta")]
    TextDelta { item_id: &'a str, output_index: usize, content_index: usize, delta: &'a str },
    #[serde(rename = "response.output_text.done")]
    TextDone { item_id: &'a str, output_index: usize, content_index: usize, text: &'a str },
    #[serde(rename = "response.function_call_arguments.delta")]
    ArgsDelta { item_id: &'a str, output_index: usize, delta: &'a str },
    #[serde(rename = "response.function_call_arguments.done")]
    ArgsDone { item_id: &'a str, output_index: usize, arguments: &'a str },
    #[serde(rename = "response.custom_tool_call_input.delta")]
    InputDelta { item_id: &'a str, output_index: usize, delta: &'a str },
    #[serde(rename = "response.custom_tool_call_input.done")]
    InputDone { item_id: &'a str, output_index: usize, input: &'a str },
}

#[derive(Serialize)]
pub struct Framed<'a> {
    pub sequence_number: u64,
    #[serde(flatten)]
    pub event: Event<'a>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn call_streams_header_then_arguments() {
        let s = Stream { id: "c1", created: 7, model: "m" };
        let out = s.call(2, &("call_1".into(), "dir".into(), "{\"path\":\"a\\\"b\"}".into()));
        let lines: Vec<&str> = out.lines().filter(|l| !l.is_empty()).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("\"id\":\"call_1\"") && lines[0].contains("\"name\":\"dir\"") && lines[0].contains("\"arguments\":\"\""));
        assert!(lines[1].contains("\"index\":2") && !lines[1].contains("call_1") && lines[1].contains("\\\"path\\\""));
    }

    #[test]
    fn answer_without_text_has_null_content() {
        let calls = [("c".to_string(), "f".to_string(), "{}".to_string())];
        let a = Completion { id: "x", object: "chat.completion", created: 1, model: "m", choices: [Choice { index: 0, message: Message { role: "assistant", content: None, reasoning_content: None, tool_calls: calls.iter().map(ToolCall::of).collect() }, finish_reason: "tool_calls" }], usage: Usage::new(3, 4) };
        let j = json(&a);
        assert!(j.contains("\"content\":null") && j.contains("\"total_tokens\":7") && !j.contains("reasoning_content"));
    }

    #[test]
    fn event_carries_type_and_sequence() {
        let e = serde_json::to_value(Framed { sequence_number: 3, event: Event::TextDelta { item_id: "i", output_index: 0, content_index: 0, delta: "hi\n" } }).unwrap();
        assert_eq!(e["type"], "response.output_text.delta");
        assert_eq!(e["sequence_number"], 3);
        assert_eq!(e["delta"], "hi\n");
    }
}
