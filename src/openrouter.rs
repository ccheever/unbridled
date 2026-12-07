//! OpenRouter API client (SSE streaming chat completions, `/api/v1/models`, `/api/v1/key`)
//! plus a pluggable `LlmBackend` trait for offline/deterministic testing.

use crate::config::Effort;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub const OPENROUTER_API_BASE: &str = "https://openrouter.ai/api/v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub context_length: u64,
    pub prompt_price_per_m: f64,
    pub completion_price_per_m: f64,
}

impl ModelInfo {
    pub fn price_summary(&self) -> String {
        if self.prompt_price_per_m <= 0.0 && self.completion_price_per_m <= 0.0 {
            format!("{}k ctx", self.context_length / 1000)
        } else {
            format!(
                "{}k ctx · ${:.2}/${:.2} per 1M",
                self.context_length / 1000,
                self.prompt_price_per_m,
                self.completion_price_per_m
            )
        }
    }
}

/// Curated fallback models shown immediately before `/api/v1/models` finishes loading.
pub fn curated_fallback_models() -> Vec<ModelInfo> {
    vec![
        ModelInfo {
            id: "anthropic/claude-fable-5.2".into(),
            name: "Anthropic: Claude Fable 5.2".into(),
            context_length: 1_000_000,
            prompt_price_per_m: 0.0,
            completion_price_per_m: 0.0,
        },
        ModelInfo {
            id: "anthropic/claude-mythos-5.2".into(),
            name: "Anthropic: Claude Mythos 5.2".into(),
            context_length: 1_000_000,
            prompt_price_per_m: 0.0,
            completion_price_per_m: 0.0,
        },
        ModelInfo {
            id: "openai/gpt-6.2-astra".into(),
            name: "OpenAI: GPT-6.2 Astra".into(),
            context_length: 1_048_576,
            prompt_price_per_m: 0.0,
            completion_price_per_m: 0.0,
        },
        ModelInfo {
            id: "openai/gpt-6.2-astra-pro".into(),
            name: "OpenAI: GPT-6.2 Astra Pro".into(),
            context_length: 1_048_576,
            prompt_price_per_m: 0.0,
            completion_price_per_m: 0.0,
        },
        ModelInfo {
            id: "google/gemini-4-carbon".into(),
            name: "Google: Gemini 4 Carbon".into(),
            context_length: 1_048_576,
            prompt_price_per_m: 0.0,
            completion_price_per_m: 0.0,
        },
        ModelInfo {
            id: "google/gemini-4-neon".into(),
            name: "Google: Gemini 4 Neon".into(),
            context_length: 1_048_576,
            prompt_price_per_m: 0.0,
            completion_price_per_m: 0.0,
        },
        ModelInfo {
            id: "deepseek/deepseek-v4.1-flash".into(),
            name: "DeepSeek: V4.1 Flash".into(),
            context_length: 256_000,
            prompt_price_per_m: 0.0,
            completion_price_per_m: 0.0,
        },
    ]
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Default)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct ChatCompletion {
    pub text: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    pub usage: Usage,
    pub cancelled: bool,
}

#[derive(Clone, Debug)]
pub enum StreamDelta {
    Text(String),
    Reasoning(String),
    ToolCallStart { name: String },
}

#[derive(Clone, Debug)]
pub struct ChatRequest {
    pub api_key: String,
    pub model: String,
    pub effort: Effort,
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
}

#[derive(Clone, Debug, Default)]
pub struct KeyUsageInfo {
    pub label: String,
    pub usage_usd: f64,
    pub limit_usd: Option<f64>,
    pub remaining_usd: Option<f64>,
    pub is_free_tier: bool,
}

/// Pluggable LLM backend (real OpenRouter client in production, mock in tests).
pub trait LlmBackend: Send + Sync {
    fn stream_chat(
        &self,
        req: &ChatRequest,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<ChatCompletion, String>;

    fn fetch_models(&self, api_key: Option<&str>) -> Result<Vec<ModelInfo>, String>;

    fn fetch_key_usage(&self, api_key: &str) -> Result<KeyUsageInfo, String>;
}

/// Real OpenRouter HTTP/SSE backend.
#[derive(Clone, Debug)]
pub struct OpenRouterClient {
    base_url: String,
}

impl Default for OpenRouterClient {
    fn default() -> Self {
        Self {
            base_url: OPENROUTER_API_BASE.to_string(),
        }
    }
}

impl OpenRouterClient {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
        }
    }

    fn agent(&self, timeout: Duration) -> ureq::Agent {
        ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(20))
            .timeout_read(timeout)
            .timeout_write(Duration::from_secs(30))
            .build()
    }
}

/// Build the single `bash` tool schema in OpenAI/OpenRouter tool format.
pub fn bash_tool_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command (bash -lc) in the session working directory. Returns combined stdout+stderr and the exit code; the process group is killed after timeout_s seconds. For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 & then read LOG later.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The shell command to execute with bash -lc."
                    },
                    "description": {
                        "type": "string",
                        "description": "Concise active-voice summary of what this command does."
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "Optional timeout in seconds before the process group is killed."
                    }
                },
                "required": ["command", "description"]
            }
        }
    })
}

impl LlmBackend for OpenRouterClient {
    fn stream_chat(
        &self,
        req: &ChatRequest,
        cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<ChatCompletion, String> {
        let mut body = json!({
            "model": req.model,
            "messages": req.messages,
            "stream": true,
            "stream_options": { "include_usage": true },
        });
        if let Some(tools) = &req.tools {
            if !tools.is_empty() {
                body["tools"] = Value::Array(tools.clone());
            }
        }
        if req.effort != Effort::None {
            body["reasoning"] = json!({ "effort": req.effort.as_str() });
        }

        let url = format!("{}/chat/completions", self.base_url.trim_end_matches('/'));
        let agent = self.agent(Duration::from_secs(180));
        let response = agent
            .post(&url)
            .set("Authorization", &format!("Bearer {}", req.api_key))
            .set("Content-Type", "application/json")
            .set("HTTP-Referer", "https://github.com/ccheever/unbridled")
            .set("X-Title", "unbridled")
            .send_json(body)
            .map_err(format_ureq_error)?;

        let reader = BufReader::new(response.into_reader());
        parse_sse_stream(reader, cancel, on_delta)
    }

    fn fetch_models(&self, api_key: Option<&str>) -> Result<Vec<ModelInfo>, String> {
        let url = format!("{}/models", self.base_url.trim_end_matches('/'));
        let agent = self.agent(Duration::from_secs(20));
        let mut req = agent
            .get(&url)
            .set("HTTP-Referer", "https://github.com/ccheever/unbridled")
            .set("X-Title", "unbridled");
        if let Some(key) = api_key.filter(|k| !k.is_empty()) {
            req = req.set("Authorization", &format!("Bearer {key}"));
        }
        let resp = req.call().map_err(format_ureq_error)?;
        let root: Value = resp
            .into_json()
            .map_err(|e| format!("parse /models response: {e}"))?;
        let Some(arr) = root.get("data").and_then(Value::as_array) else {
            return Err("unexpected /models JSON (missing data array)".into());
        };
        let mut models = Vec::with_capacity(arr.len());
        for item in arr {
            let Some(id) = item.get("id").and_then(Value::as_str) else {
                continue;
            };
            // Skip noisy routing suffixes in the picker (users can still type them directly).
            if id.ends_with(":batch") || id.ends_with(":tee") {
                continue;
            }
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or(id)
                .to_string();
            let context_length = item
                .get("context_length")
                .and_then(Value::as_u64)
                .unwrap_or(128_000);
            let prompt_price = parse_price_per_m(item.pointer("/pricing/prompt"));
            let completion_price = parse_price_per_m(item.pointer("/pricing/completion"));
            models.push(ModelInfo {
                id: id.to_string(),
                name,
                context_length,
                prompt_price_per_m: prompt_price,
                completion_price_per_m: completion_price,
            });
        }
        // Put well-known frontier providers first while preserving OpenRouter recency order within.
        models.sort_by_key(|m| provider_rank(&m.id));
        Ok(models)
    }

    fn fetch_key_usage(&self, api_key: &str) -> Result<KeyUsageInfo, String> {
        let url = format!("{}/key", self.base_url.trim_end_matches('/'));
        let agent = self.agent(Duration::from_secs(15));
        let resp = agent
            .get(&url)
            .set("Authorization", &format!("Bearer {api_key}"))
            .set("HTTP-Referer", "https://github.com/ccheever/unbridled")
            .set("X-Title", "unbridled")
            .call()
            .map_err(format_ureq_error)?;
        let root: Value = resp
            .into_json()
            .map_err(|e| format!("parse /key response: {e}"))?;
        let data = root.get("data").unwrap_or(&root);
        Ok(KeyUsageInfo {
            label: data
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            usage_usd: data.get("usage").and_then(Value::as_f64).unwrap_or(0.0),
            limit_usd: data.get("limit").and_then(Value::as_f64),
            remaining_usd: data.get("limit_remaining").and_then(Value::as_f64),
            is_free_tier: data
                .get("is_free_tier")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
    }
}

fn provider_rank(id: &str) -> u8 {
    if id.starts_with("anthropic/") {
        0
    } else if id.starts_with("openai/") {
        1
    } else if id.starts_with("google/") {
        2
    } else if id.starts_with("deepseek/") {
        3
    } else if id.starts_with("x-ai/") {
        4
    } else {
        5
    }
}

fn parse_price_per_m(val: Option<&Value>) -> f64 {
    let raw = match val {
        Some(Value::String(s)) => s.parse::<f64>().unwrap_or(0.0),
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        _ => 0.0,
    };
    if raw > 0.0 {
        raw * 1_000_000.0
    } else {
        0.0
    }
}

fn format_ureq_error(err: ureq::Error) -> String {
    match err {
        ureq::Error::Status(code, resp) => {
            let body = resp.into_string().unwrap_or_default();
            if let Ok(v) = serde_json::from_str::<Value>(&body) {
                if let Some(msg) = v.pointer("/error/message").and_then(Value::as_str) {
                    return format!("OpenRouter HTTP {code}: {msg}");
                }
            }
            let snippet = body.trim();
            if snippet.is_empty() {
                format!("OpenRouter HTTP {code}")
            } else {
                format!(
                    "OpenRouter HTTP {code}: {}",
                    &snippet[..snippet.len().min(300)]
                )
            }
        }
        ureq::Error::Transport(t) => format!("OpenRouter network error: {t}"),
    }
}

/// Parse an OpenRouter OpenAI-compatible SSE stream into a `ChatCompletion`.
pub fn parse_sse_stream<R: BufRead>(
    mut reader: R,
    cancel: &Arc<AtomicBool>,
    on_delta: &mut dyn FnMut(StreamDelta),
) -> Result<ChatCompletion, String> {
    let mut out = ChatCompletion::default();
    let mut tool_map: BTreeMap<usize, ToolCall> = BTreeMap::new();
    let mut line = String::new();

    loop {
        if cancel.load(Ordering::Relaxed) {
            out.cancelled = true;
            break;
        }
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("SSE read error: {e}"))?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            continue;
        }
        let Some(payload) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload == "[DONE]" {
            break;
        }
        let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
            continue;
        };
        if let Some(err) = chunk.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("stream error");
            return Err(format!("OpenRouter stream error: {msg}"));
        }
        if let Some(usage) = chunk.get("usage") {
            if let Some(p) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                out.usage.prompt_tokens = p;
            }
            if let Some(c) = usage.get("completion_tokens").and_then(Value::as_u64) {
                out.usage.completion_tokens = c;
            }
            if let Some(cached) = usage
                .pointer("/prompt_tokens_details/cached_tokens")
                .and_then(Value::as_u64)
            {
                out.usage.cached_tokens = cached;
            }
            if let Some(cost) = usage.get("cost").and_then(Value::as_f64) {
                out.usage.cost_usd = Some(cost);
            }
        }
        let Some(delta) = chunk.pointer("/choices/0/delta") else {
            continue;
        };
        if let Some(reasoning) = delta
            .get("reasoning")
            .or_else(|| delta.get("reasoning_content"))
            .and_then(Value::as_str)
        {
            if !reasoning.is_empty() {
                out.reasoning.push_str(reasoning);
                on_delta(StreamDelta::Reasoning(reasoning.to_string()));
            }
        }
        if let Some(content) = delta.get("content").and_then(Value::as_str) {
            if !content.is_empty() {
                out.text.push_str(content);
                on_delta(StreamDelta::Text(content.to_string()));
            }
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let idx = tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let entry = tool_map.entry(idx).or_default();
                if let Some(id) = tc.get("id").and_then(Value::as_str) {
                    if !id.is_empty() {
                        entry.id = id.to_string();
                    }
                }
                if let Some(func) = tc.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        let was_empty = entry.name.is_empty();
                        entry.name.push_str(name);
                        if was_empty && !entry.name.is_empty() {
                            on_delta(StreamDelta::ToolCallStart {
                                name: entry.name.clone(),
                            });
                        }
                    }
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(args);
                    }
                }
            }
        }
    }

    out.tool_calls = tool_map
        .into_values()
        .filter(|tc| !tc.name.is_empty())
        .enumerate()
        .map(|(i, mut tc)| {
            if tc.id.is_empty() {
                tc.id = format!("call_{i}");
            }
            tc
        })
        .collect();

    Ok(out)
}
