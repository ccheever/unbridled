//! FreeHand-inspired session & model-editable `transcript.json` store.
//!
//! After every turn the harness persists `transcript.json`. If the model edits
//! `transcript.json` on disk (to compact, trim, reorganize, or add an `image_url`
//! part), the harness detects the change and reloads the model's version before
//! the next API request.

use crate::openrouter::{ToolCall, Usage};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
pub struct SessionStats {
    pub turns: u64,
    pub last_context_tokens: u64,
    pub context_window: u64,
    pub total_prompt_tokens: u64,
    pub total_cached_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_cost_usd: f64,
    pub started_at: Instant,
}

impl Default for SessionStats {
    fn default() -> Self {
        Self {
            turns: 0,
            last_context_tokens: 0,
            context_window: 1_000_000,
            total_prompt_tokens: 0,
            total_cached_tokens: 0,
            total_completion_tokens: 0,
            total_cost_usd: 0.0,
            started_at: Instant::now(),
        }
    }
}

impl SessionStats {
    pub fn record_usage(&mut self, usage: &Usage, fallback_prompt_price_per_m: f64, fallback_completion_price_per_m: f64) {
        self.turns += 1;
        if usage.prompt_tokens > 0 {
            self.last_context_tokens = usage.prompt_tokens + usage.completion_tokens;
        }
        self.total_prompt_tokens += usage.prompt_tokens;
        self.total_cached_tokens += usage.cached_tokens;
        self.total_completion_tokens += usage.completion_tokens;
        let step_cost = usage.cost_usd.unwrap_or_else(|| {
            (usage.prompt_tokens as f64 / 1_000_000.0) * fallback_prompt_price_per_m
                + (usage.completion_tokens as f64 / 1_000_000.0) * fallback_completion_price_per_m
        });
        self.total_cost_usd += step_cost;
    }

    pub fn telemetry_line(&self) -> String {
        let mins = self.started_at.elapsed().as_secs_f64() / 60.0;
        format!(
            "[harness] turn {} | context {} / {} tokens | total in {} (cached {}) out {} | ${:.2} | {:.1} min elapsed",
            self.turns,
            fmt_commas(self.last_context_tokens),
            fmt_commas(self.context_window),
            fmt_commas(self.total_prompt_tokens),
            fmt_commas(self.total_cached_tokens),
            fmt_commas(self.total_completion_tokens),
            self.total_cost_usd,
            mins
        )
    }
}

pub fn fmt_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

/// Model-editable conversation transcript backed by `transcript.json`.
#[derive(Clone, Debug)]
pub struct TranscriptStore {
    pub session_id: String,
    pub path: Option<PathBuf>,
    pub messages: Vec<Value>,
    last_written_hash: u64,
}

impl TranscriptStore {
    pub fn new(config_dir: Option<&Path>) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let pid = std::process::id();
        let session_id = format!("{now}-{pid:x}");
        let path = config_dir.map(|d| {
            d.join("sessions")
                .join(&session_id)
                .join("transcript.json")
        });
        let mut store = Self {
            session_id,
            path,
            messages: Vec::new(),
            last_written_hash: 0,
        };
        let _ = store.save();
        store
    }

    pub fn transcript_path_display(&self) -> String {
        self.path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(in-memory)".to_string())
    }

    pub fn push_user(&mut self, text: &str) {
        self.messages.push(json!({
            "role": "user",
            "content": text,
        }));
    }

    pub fn push_assistant(&mut self, text: &str, tool_calls: &[ToolCall]) {
        let mut msg = json!({
            "role": "assistant",
            "content": if text.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(text.to_string()) },
        });
        if !tool_calls.is_empty() {
            let calls: Vec<Value> = tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect();
            msg["tool_calls"] = Value::Array(calls);
        }
        self.messages.push(msg);
    }

    pub fn has_tool_call(&self, tool_call_id: &str) -> bool {
        self.messages.iter().any(|m| {
            m.get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|calls| {
                    calls
                        .iter()
                        .any(|c| c.get("id").and_then(Value::as_str) == Some(tool_call_id))
                })
        })
    }

    pub fn push_tool_result(&mut self, tool_call_id: &str, content: &str) {
        if self.has_tool_call(tool_call_id) {
            self.messages.push(json!({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
            }));
        } else {
            self.messages.push(json!({
                "role": "user",
                "content": format!("[bash result]
{content}"),
            }));
        }
    }

    pub fn push_harness_note(&mut self, note: &str) {
        self.messages.push(json!({
            "role": "user",
            "content": note,
        }));
    }

    /// Persist `transcript.json` to disk and record its content hash.
    pub fn save(&mut self) -> Result<(), String> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create session dir {}: {e}", parent.display()))?;
        }
        let doc = json!({ "messages": self.messages });
        let serialized = serde_json::to_string_pretty(&doc)
            .map_err(|e| format!("serialize transcript.json: {e}"))?;
        std::fs::write(path, format!("{serialized}\n"))
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        self.last_written_hash = fnv1a_64(serialized.as_bytes());
        Ok(())
    }

    /// Check whether the model edited `transcript.json` on disk; if so, reload it
    /// and return `Some((old_count, new_count))`.
    pub fn reload_if_modified(&mut self) -> Result<Option<(usize, usize)>, String> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        let Ok(raw) = std::fs::read_to_string(path) else {
            return Ok(None);
        };
        let hash = fnv1a_64(raw.trim_end().as_bytes());
        if hash == self.last_written_hash {
            return Ok(None);
        }
        let parsed: Value = serde_json::from_str(&raw)
            .map_err(|e| format!("model edited transcript.json with invalid JSON: {e}"))?;
        let new_messages = if let Some(arr) = parsed.as_array() {
            arr.clone()
        } else if let Some(arr) = parsed.get("messages").and_then(Value::as_array) {
            arr.clone()
        } else {
            return Err("transcript.json must be a JSON array or {\"messages\": [...]}".into());
        };
        let old_len = self.messages.len();
        let new_len = new_messages.len();
        self.messages = new_messages;
        self.last_written_hash = hash;
        Ok(Some((old_len, new_len)))
    }
}

/// Build the concise FreeHand-style system prompt (~200 words) plus optional `/goal`.
pub fn build_system_prompt(
    cwd: &str,
    transcript_path: &str,
    bash_timeout_s: u64,
    goal: &str,
) -> String {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/bash".into());
    let mut prompt = format!(
        "You are a coding agent running inside unbridled, a minimal FreeHand-inspired harness: one loop sends this conversation to you, runs the tools you call, and appends their results. Nothing else is decided for you — how you plan, organize, build helper scripts, and manage context is up to you.\n\
\n\
Tool: bash (runs `bash -lc` in `{cwd}`, default timeout {bash_timeout_s}s; for background jobs use `nohup CMD > LOG 2>&1 &` and read LOG later).\n\
\n\
Your editable context is stored at `{transcript_path}` (`{{\"messages\": [...]}}`). The harness writes it after every turn; if you edit the file on disk to prune, summarize, or reorganize history, your version is loaded before the next API call. To inspect an image, add an OpenAI-format `image_url` content part to `transcript.json` and you will see it on the next turn.\n\
\n\
After each turn the harness appends a one-line status summary (turn, context tokens, cost, elapsed time). A reply without a tool call ends your turn and is shown to the user. Give brief one-sentence progress updates at key moments while working.\n\
\n\
<environment>\n\
cwd: {cwd}\n\
os: {os} ({arch})\n\
shell: {shell}\n\
</environment>"
    );

    let trimmed_goal = goal.trim();
    if !trimmed_goal.is_empty() {
        prompt.push_str(&format!(
            "\n\n<goal>\n{trimmed_goal}\n</goal>\nKeep this persistent session goal in mind across turns and context edits."
        ));
    }
    prompt
}

/// Build the system prompt for a forked `/btw` side question.
pub fn build_btw_system_prompt(cwd: &str, goal: &str) -> String {
    let mut prompt = format!(
        "You are answering a quick `/btw` side question forked from an active coding-agent session in `{cwd}`.\n\
The preceding conversation is a read-only snapshot of the main session. You have no tools here, and this exchange will NOT be added to the main session's context or interrupt the active agent.\n\
Answer the user's side question directly, accurately, and concisely."
    );
    let trimmed_goal = goal.trim();
    if !trimmed_goal.is_empty() {
        prompt.push_str(&format!("\n\nActive session goal: {trimmed_goal}"));
    }
    prompt
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
