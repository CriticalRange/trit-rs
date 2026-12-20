//! Constrained output: a small GBNF grammar matcher, converters from "one of these strings" and a JSON Schema subset,
//! and the `Constraint` that keeps generation inside the grammar.
//!
//! GBNF subset: `name ::= ...`, "literals", [classes] / [^classes], (groups), `|`, `*` `+` `?`, `#` comments,
//! escapes \" \\ \n \r \t \xHH \uHHHH. The start rule is `root`. Left recursion is not supported.

use crate::json::Json;
use std::collections::{BTreeSet, HashMap};

#[derive(Clone, Debug)]
enum Elem {
    Class(Vec<(u32, u32)>, bool),
    Rule(usize),
}

pub struct Grammar {
    /// rule -> alternatives -> sequence of elements
    rules: Vec<Vec<Vec<Elem>>>,
    root: usize,
}

/// (rule, alternative, position) frames, innermost last; an empty stack = the text so far is complete
type Stack = Vec<(u32, u32, u32)>;

#[derive(Clone)]
pub struct State {
    stacks: BTreeSet<Stack>,
    pending: Vec<u8>, // bytes of a character split across tokens
}

struct Parser<'a> {
    s: &'a [char],
    i: usize,
    names: HashMap<String, usize>,
    rules: Vec<Vec<Vec<Elem>>>,
    defined: Vec<bool>,
    depth: usize,
}

impl Parser<'_> {
    fn space(&mut self, newlines: bool) {
        while self.i < self.s.len() {
            match self.s[self.i] {
                '#' => {
                    while self.i < self.s.len() && self.s[self.i] != '\n' {
                        self.i += 1;
                    }
                }
                ' ' | '\t' | '\r' => self.i += 1,
                '\n' if newlines => self.i += 1,
                _ => break,
            }
        }
    }
    fn name(&mut self) -> Option<String> {
        let start = self.i;
        while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == '-' || self.s[self.i] == '_') {
            self.i += 1;
        }
        (self.i > start).then(|| self.s[start..self.i].iter().collect())
    }
    fn id(&mut self, name: &str) -> usize {
        if let Some(&r) = self.names.get(name) {
            return r;
        }
        let r = self.fresh();
        self.defined[r] = false;
        self.names.insert(name.to_string(), r);
        r
    }
    fn fresh(&mut self) -> usize {
        self.rules.push(Vec::new());
        self.defined.push(true);
        self.rules.len() - 1
    }
    fn ch(&mut self) -> Result<u32, String> {
        let c = *self.s.get(self.i).ok_or("grammar ends inside a string or class")?;
        self.i += 1;
        if c != '\\' {
            return Ok(c as u32);
        }
        let e = *self.s.get(self.i).ok_or("grammar ends after a backslash")?;
        self.i += 1;
        let hex = |p: &mut Self, n: usize| -> Result<u32, String> {
            let t: String = p.s.get(p.i..p.i + n).ok_or("short hex escape")?.iter().collect();
            p.i += n;
            u32::from_str_radix(&t, 16).map_err(|_| "bad hex escape".to_string())
        };
        Ok(match e {
            'n' => '\n' as u32,
            'r' => '\r' as u32,
            't' => '\t' as u32,
            'x' => hex(self, 2)?,
            'u' => hex(self, 4)?,
            other => other as u32,
        })
    }
    /// alternatives up to a `)` or the start of the next rule
    fn alternatives(&mut self, nested: bool) -> Result<Vec<Vec<Elem>>, String> {
        self.depth += 1;
        if self.depth > 32 {
            return Err("grammar nested too deeply".into());
        }
        let mut alts = vec![Vec::new()];
        loop {
            self.space(nested);
            let Some(&c) = self.s.get(self.i) else { break };
            let mut item: Vec<Elem> = match c {
                '\n' => {
                    // a following line starting with `|` continues the rule
                    let save = self.i;
                    self.space(true);
                    if self.s.get(self.i) == Some(&'|') {
                        continue;
                    }
                    self.i = save;
                    break;
                }
                ')' => break,
                '|' => {
                    self.i += 1;
                    self.space(true);
                    alts.push(Vec::new());
                    continue;
                }
                '"' => {
                    self.i += 1;
                    let mut v = Vec::new();
                    while self.s.get(self.i) != Some(&'"') {
                        let x = self.ch()?;
                        v.push(Elem::Class(vec![(x, x)], false));
                    }
                    self.i += 1;
                    v
                }
                '[' => {
                    self.i += 1;
                    let neg = self.s.get(self.i) == Some(&'^');
                    self.i += neg as usize;
                    let mut r = Vec::new();
                    while self.s.get(self.i) != Some(&']') {
                        let a = self.ch()?;
                        let b = if self.s.get(self.i) == Some(&'-') && self.s.get(self.i + 1) != Some(&']') {
                            self.i += 1;
                            self.ch()?
                        } else {
                            a
                        };
                        r.push((a, b));
                    }
                    self.i += 1;
                    vec![Elem::Class(r, neg)]
                }
                '(' => {
                    self.i += 1;
                    let a = self.alternatives(true)?;
                    if self.s.get(self.i) != Some(&')') {
                        return Err("missing )".into());
                    }
                    self.i += 1;
                    let r = self.fresh();
                    self.rules[r] = a;
                    vec![Elem::Rule(r)]
                }
                _ => {
                    let name = self.name().ok_or_else(|| format!("unexpected character {c:?} in grammar"))?;
                    vec![Elem::Rule(self.id(&name))]
                }
            };
            while let Some(&op @ ('*' | '+' | '?')) = self.s.get(self.i) {
                self.i += 1;
                let inner = self.fresh();
                self.rules[inner] = vec![item.clone()];
                let r = self.fresh();
                self.rules[r] = match op {
                    '?' => vec![vec![Elem::Rule(inner)], vec![]],
                    _ => vec![vec![Elem::Rule(inner), Elem::Rule(r)], vec![]],
                };
                item = if op == '+' { vec![Elem::Rule(inner), Elem::Rule(r)] } else { vec![Elem::Rule(r)] };
            }
            alts.last_mut().unwrap().extend(item);
        }
        self.depth -= 1;
        Ok(alts)
    }
}

impl Grammar {
    pub fn parse(text: &str) -> Result<Grammar, String> {
        if text.len() > 64 << 10 {
            return Err("grammar is too large".into());
        }
        let s: Vec<char> = text.chars().collect();
        let mut p = Parser { s: &s, i: 0, names: HashMap::new(), rules: Vec::new(), defined: Vec::new(), depth: 0 };
        loop {
            p.space(true);
            if p.i >= s.len() {
                break;
            }
            let name = p.name().ok_or("expected a rule name")?;
            p.space(false);
            if !s[p.i..].starts_with(&[':', ':', '=']) {
                return Err(format!("expected ::= after rule {name}"));
            }
            p.i += 3;
            p.space(true);
            let r = p.id(&name);
            let alts = p.alternatives(false)?;
            if s.get(p.i) == Some(&')') {
                return Err("unmatched )".into());
            }
            p.rules[r] = alts;
            p.defined[r] = true;
        }
        if let Some((n, _)) = p.names.iter().find(|(_, &r)| !p.defined[r]) {
            return Err(format!("rule {n} is used but not defined"));
        }
        let root = *p.names.get("root").ok_or("the grammar needs a rule named root")?;
        let g = Grammar { rules: p.rules, root };
        if g.start().stacks.is_empty() {
            return Err("the grammar matches nothing (left recursion?)".into());
        }
        Ok(g)
    }

    /// Follow rule references until every stack is empty or has a character class next.
    fn close(&self, todo: Vec<Stack>) -> BTreeSet<Stack> {
        let (mut todo, mut out, mut seen) = (todo, BTreeSet::new(), BTreeSet::new());
        let mut steps = 0;
        while let Some(mut st) = todo.pop() {
            steps += 1;
            if steps > 20_000 || st.len() > 512 || out.len() > 256 {
                continue;
            }
            if !seen.insert(st.clone()) {
                continue;
            }
            let Some(&(r, a, i)) = st.last() else {
                out.insert(st);
                continue;
            };
            match self.rules[r as usize][a as usize].get(i as usize) {
                None => {
                    st.pop();
                    todo.push(st);
                }
                Some(Elem::Class(..)) => {
                    out.insert(st);
                }
                Some(&Elem::Rule(child)) => {
                    st.last_mut().unwrap().2 += 1;
                    for alt in 0..self.rules[child].len() {
                        let mut n = st.clone();
                        n.push((child as u32, alt as u32, 0));
                        todo.push(n);
                    }
                }
            }
        }
        out
    }

    pub fn start(&self) -> State {
        let todo = (0..self.rules[self.root].len()).map(|a| vec![(self.root as u32, a as u32, 0)]).collect();
        State { stacks: self.close(todo), pending: Vec::new() }
    }

    fn class(&self, st: &Stack) -> Option<(&[(u32, u32)], bool)> {
        let &(r, a, i) = st.last()?;
        match &self.rules[r as usize][a as usize][i as usize] {
            Elem::Class(v, n) => Some((v, *n)),
            Elem::Rule(_) => None,
        }
    }

    fn step(&self, stacks: &BTreeSet<Stack>, c: u32) -> BTreeSet<Stack> {
        let todo = stacks
            .iter()
            .filter(|st| self.class(st).is_some_and(|(v, neg)| v.iter().any(|&(a, b)| c >= a && c <= b) != neg))
            .map(|st| {
                let mut n = st.clone();
                n.last_mut().unwrap().2 += 1;
                n
            })
            .collect();
        self.close(todo)
    }

    /// The state after `bytes`, or None if the grammar does not allow them.
    pub fn advance(&self, s: &State, bytes: &[u8]) -> Option<State> {
        let mut n = s.clone();
        for &b in bytes {
            n.pending.push(b);
            match std::str::from_utf8(&n.pending) {
                Ok(t) => {
                    n.stacks = self.step(&n.stacks, t.chars().next()? as u32);
                    n.pending.clear();
                    if n.stacks.is_empty() {
                        return None;
                    }
                }
                Err(e) if e.error_len().is_some() => return None,
                Err(_) => {}
            }
        }
        if !n.pending.is_empty() {
            // unfinished character: some continuation of it must be allowed
            let p = &n.pending;
            let len = if p[0] >= 0xf0 { 4 } else if p[0] >= 0xe0 { 3 } else { 2 };
            let mut lo = (p[0] as u32) & (0xff >> (len + 1));
            for &b in &p[1..] {
                lo = (lo << 6) | (b as u32 & 0x3f);
            }
            let shift = 6 * (len - p.len()) as u32;
            let (lo, hi) = (lo << shift, (lo << shift) | ((1 << shift) - 1));
            let possible = n.stacks.iter().any(|st| {
                self.class(st).is_some_and(|(v, neg)| if neg { !v.iter().any(|&(a, b)| a <= lo && b >= hi) } else { v.iter().any(|&(a, b)| a <= hi && b >= lo) })
            });
            if !possible {
                return None;
            }
        }
        Some(n)
    }

    /// May the output end here?
    pub fn complete(&self, s: &State) -> bool {
        s.pending.is_empty() && s.stacks.iter().any(|st| st.is_empty())
    }
}

// --------------------------------------------------------------------------------------------- grammar sources
fn lit(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// The text must be exactly one of `choices`.
pub fn choice_gbnf(choices: &[String]) -> Result<String, String> {
    if choices.is_empty() || choices.iter().any(|c| c.is_empty()) {
        return Err("choices must be non-empty strings".into());
    }
    Ok(format!("root ::= {}\n", choices.iter().map(|c| lit(c)).collect::<Vec<_>>().join(" | ")))
}

const JSON_RULES: &str = r#"ws ::= ([ \n] ([ \t] ([ \t] [ \t]?)?)?)?
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" hex hex hex hex)
hex ::= [0-9a-fA-F]
integer ::= "-"? ("0" | [1-9] [0-9]*)
number ::= integer ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
boolean ::= "true" | "false"
null ::= "null"
value ::= object | array | string | number | boolean | null
object ::= "{" ws (string ws ":" ws value ws ("," ws string ws ":" ws value ws)*)? "}"
array ::= "[" ws (value ws ("," ws value ws)*)? "]"
"#;

fn json_text(v: &Json) -> String {
    let quote = |s: &str| {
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
    };
    match v {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => n.to_string(),
        Json::Str(s) => quote(s),
        Json::Arr(a) => format!("[{}]", a.iter().map(json_text).collect::<Vec<_>>().join(",")),
        Json::Obj(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}:{}", quote(k), json_text(v))).collect::<Vec<_>>().join(",")),
    }
}

/// JSON Schema subset: type (object, array, string, number, integer, boolean, null), properties (all of them are
/// written), items, enum, const, anyOf / oneOf. Anything else that would change the meaning is rejected.
fn schema_rule(s: &Json, rules: &mut Vec<String>, depth: usize) -> Result<String, String> {
    if depth > 16 {
        return Err("schema nested too deeply".into());
    }
    let Json::Obj(m) = s else { return Err("a schema must be an object".into()) };
    for k in m.keys() {
        if ["$ref", "allOf", "not", "pattern", "if", "patternProperties", "prefixItems"].contains(&k.as_str()) {
            return Err(format!("schema keyword {k} is not supported"));
        }
    }
    let body = if let Some(c) = m.get("const") {
        lit(&json_text(c))
    } else if let Some(Json::Arr(e)) = m.get("enum") {
        if e.is_empty() {
            return Err("enum must not be empty".into());
        }
        e.iter().map(|v| lit(&json_text(v))).collect::<Vec<_>>().join(" | ")
    } else if let Some(Json::Arr(a)) = m.get("anyOf").or_else(|| m.get("oneOf")) {
        a.iter().map(|x| schema_rule(x, rules, depth + 1)).collect::<Result<Vec<_>, _>>()?.join(" | ")
    } else {
        match m.get("type") {
            Some(Json::Str(t)) if t == "object" => match m.get("properties") {
                Some(Json::Obj(p)) if !p.is_empty() => {
                    let mut parts = Vec::new();
                    for (k, v) in p {
                        let r = schema_rule(v, rules, depth + 1)?;
                        parts.push(format!("{} ws \":\" ws {r} ws", lit(&json_text(&Json::Str(k.clone())))));
                    }
                    format!("\"{{\" ws {} \"}}\"", parts.join(" \",\" ws "))
                }
                _ => return Ok("object".into()),
            },
            Some(Json::Str(t)) if t == "array" => match m.get("items") {
                Some(items) => {
                    let r = schema_rule(items, rules, depth + 1)?;
                    format!("\"[\" ws ({r} ws (\",\" ws {r} ws)*)? \"]\"")
                }
                None => return Ok("array".into()),
            },
            Some(Json::Str(t)) if ["string", "number", "integer", "boolean", "null"].contains(&t.as_str()) => return Ok(t.clone()),
            None => return Ok("value".into()),
            _ => return Err("unsupported schema type".into()),
        }
    };
    let name = format!("s{}", rules.len());
    rules.push(String::new());
    let at = rules.len() - 1;
    rules[at] = format!("{name} ::= {body}\n");
    Ok(name)
}

/// Grammar for a reply that is one JSON value matching `schema` (None: any JSON object).
pub fn json_gbnf(schema: Option<&Json>) -> Result<String, String> {
    let mut rules = Vec::new();
    let root = match schema {
        Some(s) => schema_rule(s, &mut rules, 0)?,
        None => "object".into(),
    };
    Ok(format!("root ::= {root}\n{}{JSON_RULES}", rules.concat()))
}

/// Indices of at least min(k, n) of the largest logits (all of them when ties straddle the cut): a two-level radix
/// select on order-preserving keys of the float bits, two passes over the vocabulary.
fn top_candidates(logits: &[f32], k: usize) -> Vec<u32> {
    if logits.len() <= k {
        return (0..logits.len() as u32).collect();
    }
    let key = |v: f32| {
        let b = v.to_bits();
        if b >> 31 == 1 { !b } else { b | 0x8000_0000 }
    };
    // bucket (from the top) holding the k-th largest key, and how many keys lie above it
    let cut = |hist: &[u32]| {
        let mut above = 0usize;
        for bkt in (0..hist.len()).rev() {
            if above + hist[bkt] as usize >= k {
                return (bkt, above);
            }
            above += hist[bkt] as usize;
        }
        (0, above)
    };
    let mut h1 = vec![0u32; 2048];
    for &v in logits {
        h1[(key(v) >> 21) as usize] += 1;
    }
    let (b1, above1) = cut(&h1);
    let k2 = k - above1;
    let mut h2 = vec![0u32; 2048];
    for &v in logits {
        let kv = key(v);
        if (kv >> 21) as usize == b1 {
            h2[((kv >> 10) & 0x7ff) as usize] += 1;
        }
    }
    let (b2, _) = {
        let mut above = 0usize;
        let mut r = (0usize, 0usize);
        for bkt in (0..2048).rev() {
            if above + h2[bkt] as usize >= k2 {
                r = (bkt, above);
                break;
            }
            above += h2[bkt] as usize;
        }
        r
    };
    let mut out = Vec::with_capacity(k + 64);
    for (i, &v) in logits.iter().enumerate() {
        let kv = key(v);
        let hb = (kv >> 21) as usize;
        if hb > b1 || (hb == b1 && ((kv >> 10) & 0x7ff) as usize >= b2) {
            out.push(i as u32);
        }
    }
    out
}

// --------------------------------------------------------------------------------------------- generation
/// Keeps the reply inside a grammar. With thinking on, the reasoning block comes first and is not constrained.
pub struct Constraint<'a> {
    grammar: Grammar,
    state: State,
    bytes: Box<dyn Fn(u32) -> &'a [u8] + 'a>,
    eos: Vec<u32>,
    open: Option<u32>,
    close: Option<u32>,
    phase: Phase,
}

#[derive(PartialEq)]
enum Phase {
    Open,
    Thinking,
    Answer,
}

impl<'a> Constraint<'a> {
    /// `bytes`: the text of a token (empty for special tokens); `think`: (open, close) channel tokens if thinking.
    pub fn new(grammar: Grammar, bytes: Box<dyn Fn(u32) -> &'a [u8] + 'a>, eos: Vec<u32>, think: Option<(u32, u32)>) -> Self {
        let state = grammar.start();
        let phase = if think.is_some() { Phase::Open } else { Phase::Answer };
        Constraint { grammar, state, bytes, eos, open: think.map(|t| t.0), close: think.map(|t| t.1), phase }
    }

    fn allowed(&self, t: u32) -> bool {
        if self.eos.contains(&t) {
            return self.grammar.complete(&self.state);
        }
        let b = (self.bytes)(t);
        !b.is_empty() && self.grammar.advance(&self.state, b).is_some()
    }

    /// None = unconstrained; else the logits with everything but the best allowed tokens removed, and the best one.
    pub fn mask(&self, logits: &[f32]) -> Option<(Vec<f32>, u32)> {
        self.mask_n(logits, 64)
    }

    /// `mask` keeping the best `need` (<= 64) allowed tokens: 1 is enough for greedy decoding without penalties
    pub fn mask_n(&self, logits: &[f32], need: usize) -> Option<(Vec<f32>, u32)> {
        if self.phase == Phase::Thinking {
            return None;
        }
        let mut out = vec![f32::NEG_INFINITY; logits.len()];
        if self.phase == Phase::Open {
            let t = self.open.unwrap();
            out[t as usize] = 0.0;
            return Some((out, t));
        }
        let by_logit = |&a: &u32, &b: &u32| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b));
        // usually the allowed tokens are near the top: look there first (the ~2048 largest logits, found by a radix
        // select on the float bits, no sort of the whole vocabulary), sort everything only when needed
        let mut order = top_candidates(logits, 2048);
        order.sort_unstable_by(by_logit);
        order.truncate(2048);
        let head = order.len();
        // a token whose first byte the grammar rejects cannot fit (rejection is final): decided once per byte
        let mut first: [u8; 256] = [2; 256]; // 2 = unknown, 1 = may fit, 0 = rejected
        let mut fits = |t: u32| -> bool {
            if !self.eos.contains(&t) {
                let b = (self.bytes)(t);
                if b.is_empty() {
                    return false;
                }
                let f = &mut first[b[0] as usize];
                if *f == 2 {
                    *f = self.grammar.advance(&self.state, &b[..1]).is_some() as u8;
                }
                if *f == 0 {
                    return false;
                }
            }
            self.allowed(t)
        };
        let (mut found, mut best) = (0, None);
        for i in 0..logits.len() {
            if i == head {
                if found > 0 {
                    break;
                }
                let seen: std::collections::HashSet<u32> = order.iter().copied().collect();
                let mut rest: Vec<u32> = (0..logits.len() as u32).filter(|t| !seen.contains(t)).collect();
                rest.sort_unstable_by(by_logit);
                order.extend(rest);
            }
            let t = order[i];
            if fits(t) {
                out[t as usize] = logits[t as usize];
                best = best.or(Some(t));
                found += 1;
                if found == need.clamp(1, 64) {
                    break;
                }
            }
        }
        let best = best.unwrap_or_else(|| {
            // nothing fits (should not happen): end the reply
            let t = self.eos[0];
            out[t as usize] = 0.0;
            t
        });
        Some((out, best))
    }

    pub fn accept(&mut self, t: u32) {
        match self.phase {
            Phase::Open => self.phase = Phase::Thinking,
            Phase::Thinking => {
                if self.close == Some(t) {
                    self.phase = Phase::Answer;
                }
            }
            Phase::Answer => {
                if let Some(s) = self.grammar.advance(&self.state, (self.bytes)(t)) {
                    self.state = s;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(g: &Grammar, s: &str) -> bool {
        g.advance(&g.start(), s.as_bytes()).is_some_and(|st| g.complete(&st))
    }

    #[test]
    fn choices_and_json_schema() {
        let g = Grammar::parse(&choice_gbnf(&["red".into(), "green".into(), "Gölü".into()]).unwrap()).unwrap();
        assert!(matches(&g, "red") && matches(&g, "Gölü") && !matches(&g, "blue") && !matches(&g, "re"));
        // a multi-byte character split across two tokens
        let half = g.advance(&g.start(), &"Gö".as_bytes()[..2]).unwrap();
        assert!(g.advance(&half, &"Gölü".as_bytes()[2..]).is_some_and(|s| g.complete(&s)));
        let schema = Json::parse(r#"{"type":"object","properties":{"age":{"type":"integer"},"tag":{"enum":["a","b"]}}}"#).unwrap();
        let g = Grammar::parse(&json_gbnf(Some(&schema)).unwrap()).unwrap();
        assert!(matches(&g, r#"{"age": 36, "tag": "b"}"#) && !matches(&g, r#"{"age": "x", "tag": "b"}"#) && !matches(&g, r#"{"age": 1}"#));
        let any = Grammar::parse(&json_gbnf(None).unwrap()).unwrap();
        assert!(matches(&any, r#"{"a":[1,2.5,true,null,{"b":"\n"}]}"#) && !matches(&any, "[1]"));
        assert!(Grammar::parse("root ::= root \"a\"").is_err() && Grammar::parse("root ::= x").is_err());
    }
}
