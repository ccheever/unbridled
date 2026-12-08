//! `w2w2` — minimal FreeHand-inspired coding-agent TUI harness on `expo/exact3`
//! using OpenRouter API keys.

pub mod agent;
pub mod config;
pub mod openrouter;
pub mod session;
pub mod tools;

/// Build-time generated product links for `terminal.contract`.
#[allow(clippy::all)]
pub mod terminal_links {
    include!(concat!(env!("OUT_DIR"), "/terminal_links.rs"));
}

use agent::{spawn_agent_turn, spawn_btw, AgentEvent, EventBus, TurnContext};
use config::{default_config_dir, Effort, Keys, Settings};
use exact_markdown::Segment;
use exact_plan::{Items, Value};
use exact_terminal::CallHandler;
use openrouter::{curated_fallback_models, LlmBackend, ModelInfo, OpenRouterClient};
use session::{fmt_commas, SessionStats, TranscriptStore};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Maximum mounted inline transcript entries before scrollback retirement advances.
pub const INLINE_ENTRIES: usize = 32;

/// Maximum model choices rendered in the `/model` dialog at once.
const MAX_VISIBLE_MODELS: usize = 40;

/// Path to `terminal.contract` (used by tests).
pub fn terminal_contract_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("terminal.contract")
}

#[derive(Clone, Debug)]
pub struct Block {
    pub id: String,
    pub kind: String,
    pub lang: String,
    pub body: String,
}

#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub id: String,
    pub kind: String,
    pub busy: bool,
    pub title: String,
    pub status: String,
    pub model: String,
    pub meta: String,
    pub blocks: Vec<Block>,
    /// Accumulated streaming text for `assistant` entries.
    pub raw_text: String,
}

#[derive(Clone, Debug, Default)]
pub struct BtwView {
    pub id: u64,
    pub active: bool,
    pub busy: bool,
    pub question: String,
    pub model: String,
    pub answer: String,
    pub error: String,
}

#[derive(Clone)]
pub struct Options {
    pub config_dir: Option<PathBuf>,
    pub cwd: PathBuf,
    pub model_override: Option<String>,
    pub effort_override: Option<Effort>,
    pub goal: String,
    pub allow_env_key: bool,
    pub fetch_models_on_boot: bool,
    pub backend: Arc<dyn LlmBackend>,
}

impl Default for Options {
    fn default() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self {
            config_dir: default_config_dir(),
            cwd,
            model_override: None,
            effort_override: None,
            goal: String::new(),
            allow_env_key: true,
            fetch_models_on_boot: true,
            backend: Arc::new(OpenRouterClient::default()),
        }
    }
}

impl Options {
    pub fn offline(config_dir: Option<PathBuf>, cwd: PathBuf, backend: Arc<dyn LlmBackend>) -> Self {
        Self {
            config_dir,
            cwd,
            model_override: None,
            effort_override: None,
            goal: String::new(),
            allow_env_key: false,
            fetch_models_on_boot: false,
            backend,
        }
    }
}

struct AppState {
    config_dir: Option<PathBuf>,
    cwd: PathBuf,
    settings: Settings,
    keys: Keys,
    goal: String,
    backend: Arc<dyn LlmBackend>,
    transcript: Arc<Mutex<TranscriptStore>>,
    stats: SessionStats,
    transcript_len: usize,
    busy: bool,
    phase: String,
    entries: Vec<Entry>,
    models: Vec<ModelInfo>,
    btw: BtwView,
    btw_seq: u64,
    btw_cancel: Arc<AtomicBool>,
    turn_cancel: Arc<AtomicBool>,
    queued: Arc<Mutex<VecDeque<String>>>,
    next_entry_id: Arc<Mutex<u64>>,
    retired: usize,
    epoch: usize,
    toast: String,
    last_action_seq: i64,
    last_printed: String,
    bus: EventBus,
}

impl AppState {
    fn new(opts: Options) -> Self {
        let mut settings = Settings::load(opts.config_dir.as_deref());
        if let Some(m) = opts.model_override {
            settings.model = m;
        }
        if let Some(ef) = opts.effort_override {
            settings.effort = ef.as_str().to_string();
        }
        let keys = Keys::load(opts.config_dir.clone(), opts.allow_env_key);
        let models = curated_fallback_models();
        let mut stats = SessionStats::default();
        if let Some(m) = models.iter().find(|m| m.id == settings.model) {
            stats.context_window = m.context_length;
        }
        let transcript = TranscriptStore::new(opts.config_dir.as_deref());
        let bus = EventBus::default();

        if opts.fetch_models_on_boot {
            let backend = opts.backend.clone();
            let key = keys.openrouter().map(str::to_string);
            let bus_bg = bus.clone();
            std::thread::spawn(move || {
                if let Ok(list) = backend.fetch_models(key.as_deref()) {
                    if !list.is_empty() {
                        bus_bg.push(AgentEvent::ModelsLoaded(list));
                    }
                }
            });
        }

        let mut state = Self {
            config_dir: opts.config_dir,
            cwd: opts.cwd,
            settings,
            keys,
            goal: opts.goal,
            backend: opts.backend,
            transcript: Arc::new(Mutex::new(transcript)),
            stats,
            transcript_len: 0,
            busy: false,
            phase: "idle".into(),
            entries: Vec::new(),
            models,
            btw: BtwView::default(),
            btw_seq: 0,
            btw_cancel: Arc::new(AtomicBool::new(false)),
            turn_cancel: Arc::new(AtomicBool::new(false)),
            queued: Arc::new(Mutex::new(VecDeque::new())),
            next_entry_id: Arc::new(Mutex::new(0)),
            retired: 0,
            epoch: 1,
            toast: String::new(),
            last_action_seq: 0,
            last_printed: String::new(),
            bus,
        };
        state.push_banner();
        state
    }

    fn alloc_id(&self) -> String {
        let mut g = self.next_entry_id.lock().unwrap();
        *g += 1;
        g.to_string()
    }

    fn push_entry(&mut self, mut entry: Entry) -> String {
        if entry.id.is_empty() {
            entry.id = self.alloc_id();
        }
        let id = entry.id.clone();
        self.entries.push(entry);
        id
    }

    fn push_banner(&mut self) {
        let key_note = if self.keys.has_openrouter() {
            "OpenRouter ready"
        } else {
            "no OpenRouter key — run `/settings` or set `OPENROUTER_API_KEY`"
        };
        let body = format!(
            "**w2w2** · `{}` · effort `{}` · `{}` · {}",
            self.settings.model,
            self.settings.effort,
            self.cwd.display(),
            key_note
        );
        self.push_entry(Entry {
            kind: "banner".into(),
            busy: false,
            blocks: vec![Block {
                id: "b0".into(),
                kind: "text".into(),
                lang: String::new(),
                body,
            }],
            ..Entry::default()
        });
    }

    fn push_notice_md(&mut self, md: &str) {
        let scrubbed = self.keys.scrub(md);
        self.push_entry(Entry {
            kind: "notice".into(),
            busy: false,
            blocks: markdown_to_blocks(&scrubbed),
            ..Entry::default()
        });
    }

    fn push_error(&mut self, msg: &str) {
        let scrubbed = self.keys.scrub(msg);
        self.push_entry(Entry {
            kind: "error".into(),
            busy: false,
            blocks: vec![Block {
                id: "b0".into(),
                kind: "text".into(),
                lang: String::new(),
                body: scrubbed,
            }],
            ..Entry::default()
        });
    }

    fn retire_through(&mut self, printed_id: &str) {
        if printed_id.is_empty() || printed_id == self.last_printed {
            return;
        }
        self.last_printed = printed_id.to_string();
        if let Some(pos) = self.entries.iter().position(|e| e.id == printed_id) {
            let cut = pos + 1;
            if self.entries[..cut].iter().all(|e| !e.busy) {
                self.entries.drain(..cut);
                self.retired += cut;
            }
        }
    }

    fn drain_events(&mut self) {
        for ev in self.bus.drain() {
            match ev {
                AgentEvent::TurnPhase(p) => {
                    self.phase = p;
                }
                AgentEvent::AssistantStart { entry_id, model } => {
                    self.push_entry(Entry {
                        id: entry_id,
                        kind: "assistant".into(),
                        busy: true,
                        model,
                        meta: "thinking…".into(),
                        blocks: vec![Block {
                            id: "b0".into(),
                            kind: "text".into(),
                            lang: String::new(),
                            body: String::new(),
                        }],
                        ..Entry::default()
                    });
                }
                AgentEvent::AssistantReasoningChars { entry_id, chars } => {
                    if let Some(e) = self.entries.iter_mut().find(|e| e.id == entry_id) {
                        e.meta = format!("thinking ({chars} chars)…");
                    }
                }
                AgentEvent::AssistantTextDelta { entry_id, delta } => {
                    let scrubbed = self.keys.scrub(&delta);
                    if let Some(e) = self.entries.iter_mut().find(|e| e.id == entry_id) {
                        e.raw_text.push_str(&scrubbed);
                        e.blocks = markdown_to_blocks(&e.raw_text);
                    }
                }
                AgentEvent::AssistantDone {
                    entry_id,
                    text,
                    reasoning_chars,
                    cancelled,
                } => {
                    let scrubbed = self.keys.scrub(&text);
                    if scrubbed.trim().is_empty() && !cancelled {
                        // Tool-only turn with no assistant commentary: drop empty placeholder.
                        self.entries.retain(|e| e.id != entry_id);
                    } else if let Some(e) = self.entries.iter_mut().find(|e| e.id == entry_id) {
                        e.busy = false;
                        e.raw_text = scrubbed;
                        e.meta = if cancelled {
                            "interrupted".into()
                        } else if reasoning_chars > 0 {
                            format!("thought {reasoning_chars} chars")
                        } else {
                            String::new()
                        };
                        e.blocks = markdown_to_blocks(&e.raw_text);
                    }
                }
                AgentEvent::ToolStart {
                    entry_id,
                    command,
                    description,
                } => {
                    let scrubbed_desc = self.keys.scrub(&description);
                    let scrubbed_cmd = self.keys.scrub(&command);
                    let title = if scrubbed_desc.is_empty() {
                        format!("bash: {scrubbed_cmd}")
                    } else {
                        scrubbed_desc
                    };
                    self.push_entry(Entry {
                        id: entry_id,
                        kind: "tool".into(),
                        busy: true,
                        title,
                        status: "running".into(),
                        meta: "0.0s".into(),
                        blocks: Vec::new(),
                        ..Entry::default()
                    });
                }
                AgentEvent::ToolProgress {
                    entry_id,
                    preview,
                    elapsed_s,
                } => {
                    let scrubbed = self.keys.scrub(&preview);
                    if let Some(e) = self.entries.iter_mut().find(|e| e.id == entry_id) {
                        e.meta = format!("{elapsed_s:.1}s");
                        if !scrubbed.is_empty() {
                            e.blocks = vec![Block {
                                id: "b0".into(),
                                kind: "text".into(),
                                lang: String::new(),
                                body: scrubbed,
                            }];
                        }
                    }
                }
                AgentEvent::ToolDone {
                    entry_id,
                    output,
                    exit_code,
                    timed_out,
                    cancelled,
                    elapsed_s,
                } => {
                    let scrubbed = self.keys.scrub(&output);
                    if let Some(e) = self.entries.iter_mut().find(|e| e.id == entry_id) {
                        e.busy = false;
                        e.status = if cancelled {
                            "cancelled".into()
                        } else if timed_out || exit_code != 0 {
                            "error".into()
                        } else {
                            "ok".into()
                        };
                        e.meta = if cancelled {
                            format!("cancelled · {elapsed_s:.1}s")
                        } else if timed_out {
                            format!("timed out · {elapsed_s:.1}s")
                        } else {
                            format!("exit {exit_code} · {elapsed_s:.1}s")
                        };
                        let trimmed = scrubbed.trim();
                        if trimmed.is_empty() {
                            e.blocks.clear();
                        } else {
                            e.blocks = vec![Block {
                                id: "b0".into(),
                                kind: "text".into(),
                                lang: String::new(),
                                body: trimmed.to_string(),
                            }];
                        }
                    }
                }
                AgentEvent::ContextEdited {
                    old_count,
                    new_count,
                } => {
                    self.push_notice_md(&format!(
                        "Model edited `transcript.json` ({old_count} → {new_count} messages)"
                    ));
                }
                AgentEvent::StatsUpdated {
                    stats,
                    transcript_len,
                } => {
                    self.stats = stats;
                    self.transcript_len = transcript_len;
                }
                AgentEvent::TurnFinished { cancelled, error } => {
                    self.busy = false;
                    self.phase = "idle".into();
                    if let Some(err) = error {
                        self.push_error(&err);
                    } else if cancelled {
                        self.toast = "Interrupted".into();
                    }
                    // If a follow-up message was queued right as the turn wrapped up, run it.
                    let next = self.queued.lock().unwrap().pop_front();
                    if let Some(msg) = next {
                        if !cancelled {
                            self.start_agent_turn(msg);
                        }
                    }
                }
                AgentEvent::BtwStart {
                    id,
                    question,
                    model,
                } => {
                    if id == self.btw_seq {
                        self.btw = BtwView {
                            id,
                            active: true,
                            busy: true,
                            question: self.keys.scrub(&question),
                            model,
                            answer: String::new(),
                            error: String::new(),
                        };
                    }
                }
                AgentEvent::BtwTextDelta { id, delta } => {
                    if id == self.btw_seq && self.btw.active {
                        self.btw.answer.push_str(&self.keys.scrub(&delta));
                    }
                }
                AgentEvent::BtwDone { id, text, error } => {
                    if id == self.btw_seq && self.btw.active {
                        self.btw.busy = false;
                        if !text.is_empty() {
                            self.btw.answer = self.keys.scrub(&text);
                        }
                        if let Some(err) = error {
                            self.btw.error = self.keys.scrub(&err);
                        }
                    }
                }
                AgentEvent::ModelsLoaded(list) => {
                    if let Some(m) = list.iter().find(|m| m.id == self.settings.model) {
                        self.stats.context_window = m.context_length;
                    }
                    self.models = list;
                }
                AgentEvent::KeyUsageLoaded(res) => match res {
                    Ok(info) => {
                        let limit = info
                            .limit_usd
                            .map(|l| format!("${l:.2}"))
                            .unwrap_or_else(|| "unlimited".into());
                        let rem = info
                            .remaining_usd
                            .map(|r| format!(" · remaining `${r:.2}`"))
                            .unwrap_or_default();
                        let label = if info.label.is_empty() {
                            String::new()
                        } else {
                            format!(" (`{}`)", info.label)
                        };
                        self.push_notice_md(&format!(
                            "**OpenRouter key**{label}: usage `${:.4}` / limit `{limit}`{rem}",
                            info.usage_usd
                        ));
                    }
                    Err(err) => {
                        self.push_notice_md(&format!("OpenRouter key lookup: {err}"));
                    }
                },
            }
        }
    }

    fn handle_action(&mut self, kind: &str, a1: &str, a2: &str) {
        self.toast.clear();
        match kind {
            "submit" => self.submit(a1),
            "setModel" => self.set_model(a1),
            "setEffort" => self.set_effort(a1),
            "setKey" => self.set_key(a1),
            "setTimeout" => self.set_timeout(a1),
            "toggleToolOutput" => self.toggle_tool_output(),
            "setGoal" => self.set_goal(a1),
            "btw" => self.start_btw(a1),
            "dismissBtw" => self.dismiss_btw(),
            "interrupt" => self.interrupt(),
            _ => {
                let _ = a2;
            }
        }
    }

    fn submit(&mut self, raw: &str) {
        let text = self.keys.scrub(raw.trim());
        if text.is_empty() {
            return;
        }
        if let Some(cmd_body) = text.strip_prefix('/') {
            let mut parts = cmd_body.splitn(2, char::is_whitespace);
            let cmd = parts.next().unwrap_or("");
            let rest = parts.next().map(str::trim).unwrap_or("");
            self.run_command(cmd, rest);
            return;
        }
        if self.busy {
            self.queued.lock().unwrap().push_back(text);
            self.toast = "Queued for next step".into();
            return;
        }
        self.start_agent_turn(text);
    }

    fn run_command(&mut self, cmd: &str, rest: &str) {
        match cmd {
            "model" => {
                if rest.is_empty() {
                    self.toast = "Type /model to open picker, or /model <provider/model>".into();
                } else {
                    self.set_model(rest);
                }
            }
            "effort" => {
                if rest.is_empty() {
                    self.toast = format!(
                        "Current effort: {} (options: none, minimal, low, medium, high, xhigh)",
                        self.settings.effort
                    );
                } else {
                    self.set_effort(rest);
                }
            }
            "btw" => {
                if rest.eq_ignore_ascii_case("clear") || rest.eq_ignore_ascii_case("dismiss") {
                    self.dismiss_btw();
                } else if !rest.is_empty() {
                    self.start_btw(rest);
                } else {
                    self.toast = "Usage: /btw <side question>".into();
                }
            }
            "usage" => self.show_usage(),
            "settings" => {
                self.push_notice_md(&format!(
                    "**Settings**\n\n- Model: `{}`\n- Effort: `{}`\n- OpenRouter key: `{}`\n- Bash timeout: `{}s`\n- Tool output: `{}`",
                    self.settings.model,
                    self.settings.effort,
                    self.keys.source_label(),
                    self.settings.bash_timeout_s,
                    if self.settings.show_tool_output { "full" } else { "compact" }
                ));
            }
            "goal" => {
                if rest.eq_ignore_ascii_case("clear") || rest.eq_ignore_ascii_case("off") {
                    self.set_goal("");
                } else if rest.is_empty() {
                    if self.goal.is_empty() {
                        self.toast = "No active goal. Use /goal <objective>".into();
                    } else {
                        self.push_notice_md(&format!("**Goal**: {}", self.goal));
                    }
                } else {
                    self.set_goal(rest);
                }
            }
            "new" | "clear" => self.reset_session(),
            "help" => {
                let md = "**w2w2 commands**\n\n\
- `/model [slug]` — choose OpenRouter model (`Ctrl+P`)\n\
- `/effort [level]` — set reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`)\n\
- `/btw <question>` — ask a forked side question without interrupting or polluting `transcript.json`\n\
- `/usage` — session context, tokens, cost & OpenRouter key balance\n\
- `/settings` — configure OpenRouter API key (`0600`), bash timeout, tool output (`Ctrl+O`)\n\
- `/goal [text|clear]` — pin a persistent session goal across turns and context edits\n\
- `/new` — start a fresh session (`transcript.json`)\n\
- `/quit` — exit";
                self.push_notice_md(md);
            }
            other => {
                self.push_error(&format!(
                    "Unknown command `/{other}`. Try `/help` for available commands."
                ));
            }
        }
    }

    fn start_agent_turn(&mut self, text: String) {
        let Some(api_key) = self.keys.openrouter().map(str::to_string) else {
            self.push_error(
                "No OpenRouter API key configured. Run `/settings` or set `OPENROUTER_API_KEY`.",
            );
            return;
        };

        // Render user message in transcript UI.
        self.push_entry(Entry {
            kind: "user".into(),
            busy: false,
            blocks: markdown_to_blocks(&text),
            ..Entry::default()
        });

        // Append to editable transcript.json.
        {
            let mut store = self.transcript.lock().unwrap();
            store.push_user(&text);
            let _ = store.save();
            self.transcript_len = store.messages.len();
        }

        self.busy = true;
        self.phase = "thinking".into();
        self.turn_cancel = Arc::new(AtomicBool::new(false));

        let (prompt_price, completion_price) = self
            .models
            .iter()
            .find(|m| m.id == self.settings.model)
            .map(|m| (m.prompt_price_per_m, m.completion_price_per_m))
            .unwrap_or((0.0, 0.0));

        let ctx = TurnContext {
            backend: self.backend.clone(),
            api_key,
            model: self.settings.model.clone(),
            model_prompt_price: prompt_price,
            model_completion_price: completion_price,
            effort: self.settings.effort_enum(),
            cwd: self.cwd.clone(),
            settings: self.settings.clone(),
            goal: self.goal.clone(),
            transcript: self.transcript.clone(),
            stats: self.stats.clone(),
            cancel: self.turn_cancel.clone(),
            next_entry_id: self.next_entry_id.clone(),
            queued_user_messages: self.queued.clone(),
            bus: self.bus.clone(),
        };
        spawn_agent_turn(ctx);
    }

    fn start_btw(&mut self, question: &str) {
        let q = self.keys.scrub(question.trim());
        if q.is_empty() {
            return;
        }
        let Some(api_key) = self.keys.openrouter().map(str::to_string) else {
            self.push_error(
                "No OpenRouter API key configured for `/btw`. Run `/settings` or set `OPENROUTER_API_KEY`.",
            );
            return;
        };

        // Cancel only any prior in-flight `/btw`, never the main agent turn!
        self.btw_cancel.store(true, Ordering::Relaxed);
        let btw_cancel = Arc::new(AtomicBool::new(false));
        self.btw_cancel = btw_cancel.clone();
        self.btw_seq += 1;
        let id = self.btw_seq;

        // Snapshot current transcript read-only without mutating transcript.json.
        let snapshot = {
            let store = self.transcript.lock().unwrap();
            store.messages.clone()
        };

        self.btw = BtwView {
            id,
            active: true,
            busy: true,
            question: q.clone(),
            model: self.settings.model.clone(),
            answer: String::new(),
            error: String::new(),
        };

        spawn_btw(
            id,
            self.backend.clone(),
            api_key,
            self.settings.model.clone(),
            self.settings.effort_enum(),
            self.cwd.clone(),
            self.goal.clone(),
            snapshot,
            q,
            btw_cancel,
            self.bus.clone(),
        );
    }

    fn dismiss_btw(&mut self) {
        self.btw_cancel.store(true, Ordering::Relaxed);
        self.btw = BtwView::default();
    }

    fn show_usage(&mut self) {
        let transcript_path = self.transcript.lock().unwrap().transcript_path_display();
        let pct = if self.stats.context_window > 0 {
            (self.stats.last_context_tokens as f64 / self.stats.context_window as f64) * 100.0
        } else {
            0.0
        };
        let mins = self.stats.started_at.elapsed().as_secs_f64() / 60.0;
        let md = format!(
            "**Session usage**\n\n\
- Model: `{}` (effort `{}`)\n\
- Context: `{} / {}` tokens (`{pct:.1}%`)\n\
- Totals: `{} in` (`{} cached`) · `{} out` across `{}` turns\n\
- Session cost: `${:.4}` · `{mins:.1} min` elapsed\n\
- Transcript: `{}` (`{}` messages)",
            self.settings.model,
            self.settings.effort,
            fmt_commas(self.stats.last_context_tokens),
            fmt_commas(self.stats.context_window),
            fmt_commas(self.stats.total_prompt_tokens),
            fmt_commas(self.stats.total_cached_tokens),
            fmt_commas(self.stats.total_completion_tokens),
            self.stats.turns,
            self.stats.total_cost_usd,
            transcript_path,
            self.transcript_len,
        );
        self.push_notice_md(&md);

        if let Some(api_key) = self.keys.openrouter().map(str::to_string) {
            let backend = self.backend.clone();
            let bus = self.bus.clone();
            std::thread::spawn(move || {
                let res = backend.fetch_key_usage(&api_key);
                bus.push(AgentEvent::KeyUsageLoaded(res));
            });
        }
    }

    fn set_model(&mut self, slug: &str) {
        let slug = slug.trim();
        if slug.is_empty() {
            return;
        }
        self.settings.model = slug.to_string();
        if let Some(m) = self.models.iter().find(|m| m.id == slug) {
            self.stats.context_window = m.context_length;
        }
        let _ = self.settings.save(self.config_dir.as_deref());
        self.toast = format!("Model → {slug}");
    }

    fn set_effort(&mut self, level: &str) {
        let Some(ef) = Effort::parse(level) else {
            self.push_error(&format!(
                "Unknown effort `{level}`. Expected one of: none, minimal, low, medium, high, xhigh."
            ));
            return;
        };
        self.settings.effort = ef.as_str().to_string();
        let _ = self.settings.save(self.config_dir.as_deref());
        self.toast = format!("Reasoning effort → {}", ef.as_str());
    }

    fn set_key(&mut self, value: &str) {
        match self.keys.set_openrouter(value) {
            Ok(()) => {
                self.toast = if value.trim().is_empty() {
                    "Cleared OPENROUTER_API_KEY".into()
                } else {
                    "Saved OPENROUTER_API_KEY (mode 0600)".into()
                };
            }
            Err(err) => self.push_error(&err),
        }
    }

    fn set_timeout(&mut self, secs_str: &str) {
        if let Ok(secs) = secs_str.trim().parse::<u64>() {
            if secs >= 5 {
                self.settings.bash_timeout_s = secs;
                let _ = self.settings.save(self.config_dir.as_deref());
                self.toast = format!("Bash timeout → {secs}s");
            }
        }
    }

    fn toggle_tool_output(&mut self) {
        self.settings.show_tool_output = !self.settings.show_tool_output;
        let _ = self.settings.save(self.config_dir.as_deref());
        self.toast = if self.settings.show_tool_output {
            "Tool output → full".into()
        } else {
            "Tool output → compact preview".into()
        };
    }

    fn set_goal(&mut self, goal: &str) {
        self.goal = self.keys.scrub(goal.trim());
        self.toast = if self.goal.is_empty() {
            "Cleared session goal".into()
        } else {
            format!("Goal set: {}", self.goal)
        };
    }

    fn reset_session(&mut self) {
        if self.busy {
            self.toast = "Can't start a new session while a turn is running — Esc to interrupt".into();
            return;
        }
        let fresh = TranscriptStore::new(self.config_dir.as_deref());
        let ctx_win = self.stats.context_window;
        *self.transcript.lock().unwrap() = fresh;
        self.transcript_len = 0;
        self.stats = SessionStats {
            context_window: ctx_win,
            ..SessionStats::default()
        };
        self.entries.clear();
        self.epoch += 1;
        self.last_printed.clear();
        self.queued.lock().unwrap().clear();
        self.push_banner();
        self.toast = "Started a fresh session".into();
    }

    fn interrupt(&mut self) {
        if self.busy {
            self.turn_cancel.store(true, Ordering::Relaxed);
            self.queued.lock().unwrap().clear();
            self.phase = "interrupting".into();
        }
    }

    fn filtered_models(&self, filter: &str) -> Vec<&ModelInfo> {
        let q = filter.trim().to_ascii_lowercase();
        self.models
            .iter()
            .filter(|m| {
                q.is_empty()
                    || m.id.to_ascii_lowercase().contains(&q)
                    || m.name.to_ascii_lowercase().contains(&q)
            })
            .take(MAX_VISIBLE_MODELS)
            .collect()
    }

    fn to_value(&self, inline: bool, model_filter: &str) -> Value {
        let slice = if inline && self.entries.len() > INLINE_ENTRIES {
            &self.entries[..INLINE_ENTRIES]
        } else {
            &self.entries[..]
        };

        let entries: Vec<Value> = slice
            .iter()
            .map(|e| {
                let blocks: Vec<Value> = e
                    .blocks
                    .iter()
                    .map(|b| {
                        Value::Record(Items::from(vec![
                            Value::str(&b.id),
                            Value::str(&b.kind),
                            Value::str(&b.lang),
                            Value::str(&b.body),
                        ]))
                    })
                    .collect();
                Value::Record(Items::from(vec![
                    Value::str(&e.id),
                    Value::str(&e.kind),
                    Value::Bool(e.busy),
                    Value::str(&e.title),
                    Value::str(&e.status),
                    Value::str(&e.model),
                    Value::str(&e.meta),
                    Value::List(Items::from(blocks)),
                ]))
            })
            .collect();

        let models: Vec<Value> = self
            .filtered_models(model_filter)
            .into_iter()
            .map(|m| {
                Value::Record(Items::from(vec![
                    Value::str(&m.id),
                    Value::str(&m.name),
                    Value::str(&m.price_summary()),
                ]))
            })
            .collect();

        let efforts: Vec<Value> = Effort::ALL
            .iter()
            .map(|ef| {
                Value::Record(Items::from(vec![
                    Value::str(ef.as_str()),
                    Value::str(ef.label()),
                ]))
            })
            .collect();

        let btw = Value::Record(Items::from(vec![
            Value::Bool(self.btw.active),
            Value::Bool(self.btw.busy),
            Value::str(&self.btw.question),
            Value::str(&self.btw.model),
            Value::str(&self.btw.answer),
            Value::str(&self.btw.error),
        ]));

        let queued: Vec<Value> = self
            .queued
            .lock()
            .unwrap()
            .iter()
            .map(|q| Value::str(q))
            .collect();

        let ctx_summary = format!(
            "{}k/{}k",
            self.stats.last_context_tokens / 1000,
            self.stats.context_window / 1000
        );
        let cost_summary = format!("${:.2}", self.stats.total_cost_usd);

        Value::Record(Items::from(vec![
            Value::str(&self.settings.model),
            Value::str(&self.settings.effort),
            Value::str(&self.cwd.display().to_string()),
            Value::str(&self.goal),
            Value::Bool(self.busy),
            Value::str(&self.phase),
            Value::Bool(self.keys.has_openrouter()),
            Value::str(self.keys.source_label()),
            Value::Number(self.settings.bash_timeout_s as f64),
            Value::Bool(self.settings.show_tool_output),
            Value::str(&ctx_summary),
            Value::str(&cost_summary),
            Value::Number(self.stats.turns as f64),
            Value::Number(self.retired as f64),
            Value::Number(self.epoch as f64),
            Value::str(&self.toast),
            Value::List(Items::from(entries)),
            Value::List(Items::from(models)),
            Value::List(Items::from(efforts)),
            btw,
            Value::List(Items::from(queued)),
        ]))
    }
}

/// Thread-safe handle implementing `exact_terminal::CallHandler`.
#[derive(Clone)]
pub struct W2w2Data {
    inner: Arc<Mutex<AppState>>,
    bus: EventBus,
}

impl W2w2Data {
    pub fn new(opts: Options) -> Self {
        let state = AppState::new(opts);
        let bus = state.bus.clone();
        Self {
            inner: Arc::new(Mutex::new(state)),
            bus,
        }
    }

    pub fn retired_count(&self) -> usize {
        self.inner.lock().unwrap().retired
    }

    pub fn entry_count(&self) -> usize {
        self.inner.lock().unwrap().entries.len()
    }

    pub fn is_busy(&self) -> bool {
        self.inner.lock().unwrap().busy
    }

    pub fn btw_active(&self) -> bool {
        self.inner.lock().unwrap().btw.active
    }

    pub fn btw_busy(&self) -> bool {
        self.inner.lock().unwrap().btw.busy
    }

    pub fn goal(&self) -> String {
        self.inner.lock().unwrap().goal.clone()
    }

    pub fn model(&self) -> String {
        self.inner.lock().unwrap().settings.model.clone()
    }

    pub fn effort(&self) -> String {
        self.inner.lock().unwrap().settings.effort.clone()
    }

    pub fn transcript_len(&self) -> usize {
        self.inner
            .lock()
            .unwrap()
            .transcript
            .lock()
            .unwrap()
            .messages
            .len()
    }

    pub fn transcript_path(&self) -> Option<PathBuf> {
        self.inner
            .lock()
            .unwrap()
            .transcript
            .lock()
            .unwrap()
            .path
            .clone()
    }
}

impl CallHandler for W2w2Data {
    fn call(&mut self, source: &str, args: &[Value]) -> Result<Value, String> {
        if source != "session" {
            return Err(format!("unknown call `{source}`"));
        }
        let mut s = self.inner.lock().unwrap();
        s.drain_events();

        let mode = args.first().and_then(Value::as_str).unwrap_or("inline");
        let printed = args.get(1).and_then(Value::as_str).unwrap_or("");
        let action_seq = args.get(3).and_then(Value::as_number).unwrap_or(0.0) as i64;
        let action_kind = args.get(4).and_then(Value::as_str).unwrap_or("");
        let action_arg1 = args.get(5).and_then(Value::as_str).unwrap_or("");
        let action_arg2 = args.get(6).and_then(Value::as_str).unwrap_or("");
        let model_filter = args.get(7).and_then(Value::as_str).unwrap_or("");

        let inline = mode != "fullscreen";
        if inline {
            s.retire_through(printed);
        }
        if action_seq != s.last_action_seq {
            s.last_action_seq = action_seq;
            s.handle_action(action_kind, action_arg1, action_arg2);
        }

        Ok(s.to_value(inline, model_filter))
    }

    fn poll_changed(&mut self) -> bool {
        self.bus.take_dirty()
    }

    fn poll_interval_ms(&self) -> u64 {
        let s = self.inner.lock().unwrap();
        if s.busy || s.btw.busy {
            33
        } else {
            60
        }
    }
}

/// Convert Markdown source into closed-variant `Block`s using `exact3/markdown`.
pub fn markdown_to_blocks(md: &str) -> Vec<Block> {
    let mut out = Vec::new();
    let mut push = |kind: &str, lang: &str, body: &str| {
        let id = format!("b{}", out.len());
        out.push(Block {
            id,
            kind: kind.to_string(),
            lang: lang.to_string(),
            body: body.to_string(),
        });
    };
    for seg in exact_markdown::segments(md, 0) {
        match seg {
            Segment::Table { rows } => {
                let formatted = rows
                    .iter()
                    .map(|r| {
                        r.iter()
                            .map(|c| exact_markdown::plain(c))
                            .collect::<Vec<_>>()
                            .join(" │ ")
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                push("text", "", &formatted);
            }
            Segment::Image { caption, src } => {
                push("text", "", &format!("[image: {caption} ({src})]"));
            }
            Segment::Video { caption, src } => {
                push("text", "", &format!("[video: {caption} ({src})]"));
            }
            Segment::Embed { caption, embed } => {
                push("text", "", &format!("[embed: {caption} ({})]", embed.url));
            }
            Segment::Fence { lang, body, .. } => {
                push("code", lang, body.trim_end_matches('\n'));
            }
            Segment::Widget { kind, body, .. } => {
                push("code", kind, body.trim_end_matches('\n'));
            }
            Segment::Text(raw) => {
                let mut text_buf = String::new();
                let mut code_buf = String::new();
                let mut in_fence = false;
                let mut fence_lang = String::new();
                for line in raw.lines() {
                    let trimmed = line.trim_start();
                    if let Some(rest) = trimmed.strip_prefix("```") {
                        if in_fence {
                            push("code", &fence_lang, code_buf.trim_end_matches('\n'));
                            code_buf.clear();
                            fence_lang.clear();
                            in_fence = false;
                        } else {
                            let t = text_buf.trim();
                            if !t.is_empty() {
                                push("text", "", t);
                            }
                            text_buf.clear();
                            fence_lang = rest.trim().to_string();
                            in_fence = true;
                        }
                    } else if in_fence {
                        code_buf.push_str(line);
                        code_buf.push('\n');
                    } else {
                        text_buf.push_str(line);
                        text_buf.push('\n');
                    }
                }
                if in_fence && !code_buf.is_empty() {
                    push("code", &fence_lang, code_buf.trim_end_matches('\n'));
                } else {
                    let t = text_buf.trim();
                    if !t.is_empty() {
                        push("text", "", t);
                    }
                }
            }
        }
    }
    if out.is_empty() {
        out.push(Block {
            id: "b0".into(),
            kind: "text".into(),
            lang: String::new(),
            body: String::new(),
        });
    }
    out
}
