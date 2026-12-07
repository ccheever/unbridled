//! Persistent configuration and `0600` OpenRouter API key storage.
//!
//! Layout under `$HOME/.config/unbridled`:
//! - `keys` (`OPENROUTER_API_KEY=...`, mode `0600`; env var takes precedence)
//! - `config.json` (default model, reasoning effort, bash timeout, display preferences)

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

pub const OPENROUTER_KEY_VAR: &str = "OPENROUTER_API_KEY";
pub const DEFAULT_MODEL: &str = "anthropic/claude-fable-5.2";
pub const DEFAULT_EFFORT: &str = "medium";
pub const DEFAULT_BASH_TIMEOUT_S: u64 = 120;
pub const DEFAULT_MAX_TOOL_OUTPUT_BYTES: usize = 32_768;

/// Default config directory: `$HOME/.config/unbridled`.
pub fn default_config_dir() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").filter(|h| !h.is_empty())?;
    Some(Path::new(&home).join(".config").join("unbridled"))
}

/// Supported OpenRouter `reasoning.effort` values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

impl Effort {
    pub const ALL: [Effort; 6] = [
        Effort::None,
        Effort::Minimal,
        Effort::Low,
        Effort::Medium,
        Effort::High,
        Effort::XHigh,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Effort::None => "none",
            Effort::Minimal => "minimal",
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Effort::None => "none — disable reasoning",
            Effort::Minimal => "minimal — lightest thinking",
            Effort::Low => "low — fast reasoning",
            Effort::Medium => "medium — balanced default",
            Effort::High => "high — deep reasoning",
            Effort::XHigh => "xhigh — maximum reasoning",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" => Some(Effort::None),
            "minimal" | "min" => Some(Effort::Minimal),
            "low" => Some(Effort::Low),
            "medium" | "med" | "default" => Some(Effort::Medium),
            "high" => Some(Effort::High),
            "xhigh" | "max" | "extra" | "extra-high" => Some(Effort::XHigh),
            _ => None,
        }
    }
}

/// Persistent user preferences stored in `config.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub model: String,
    pub effort: String,
    pub bash_timeout_s: u64,
    pub show_tool_output: bool,
    pub max_tool_output_bytes: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model: DEFAULT_MODEL.to_string(),
            effort: DEFAULT_EFFORT.to_string(),
            bash_timeout_s: DEFAULT_BASH_TIMEOUT_S,
            show_tool_output: false,
            max_tool_output_bytes: DEFAULT_MAX_TOOL_OUTPUT_BYTES,
        }
    }
}

impl Settings {
    pub fn load(dir: Option<&Path>) -> Self {
        let Some(dir) = dir else {
            return Self::default();
        };
        let path = dir.join("config.json");
        std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<Settings>(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, dir: Option<&Path>) -> Result<(), String> {
        let Some(dir) = dir else {
            return Ok(());
        };
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let path = dir.join("config.json");
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("serialize config.json: {e}"))?;
        std::fs::write(&path, format!("{body}\n"))
            .map_err(|e| format!("write {}: {e}", path.display()))
    }

    pub fn effort_enum(&self) -> Effort {
        Effort::parse(&self.effort).unwrap_or(Effort::Medium)
    }
}

/// Environment + mode-0600 disk-backed OpenRouter API key store.
#[derive(Clone, Default)]
pub struct Keys {
    openrouter: Option<String>,
    from_env: bool,
    dir: Option<PathBuf>,
}

impl std::fmt::Debug for Keys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Keys")
            .field("has_openrouter", &self.openrouter.is_some())
            .field("from_env", &self.from_env)
            .finish()
    }
}

fn parse_env_file(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|line| {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                return None;
            }
            let (k, v) = trimmed
                .strip_prefix("export ")
                .unwrap_or(trimmed)
                .split_once('=')?;
            let v = v.trim().trim_matches(['"', '\'']).trim();
            (!v.is_empty()).then(|| (k.trim().to_string(), v.to_string()))
        })
        .collect()
}

impl Keys {
    pub fn load(dir: Option<PathBuf>, allow_env: bool) -> Self {
        let env_val = if allow_env {
            std::env::var(OPENROUTER_KEY_VAR)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        } else {
            None
        };
        if let Some(key) = env_val {
            return Self {
                openrouter: Some(key),
                from_env: true,
                dir,
            };
        }
        let file_val = dir
            .as_ref()
            .and_then(|d| std::fs::read_to_string(d.join("keys")).ok())
            .and_then(|t| parse_env_file(&t).remove(OPENROUTER_KEY_VAR));
        Self {
            openrouter: file_val,
            from_env: false,
            dir,
        }
    }

    pub fn has_openrouter(&self) -> bool {
        self.openrouter.as_deref().is_some_and(|k| !k.is_empty())
    }

    pub fn openrouter(&self) -> Option<&str> {
        self.openrouter.as_deref().filter(|k| !k.is_empty())
    }

    pub fn source_label(&self) -> &'static str {
        if !self.has_openrouter() {
            "not configured"
        } else if self.from_env {
            "OPENROUTER_API_KEY env"
        } else {
            "~/.config/unbridled/keys (0600)"
        }
    }

    pub fn set_openrouter(&mut self, value: &str) -> Result<(), String> {
        let value = value.trim();
        if value.is_empty() {
            self.openrouter = None;
            self.from_env = false;
        } else {
            self.openrouter = Some(value.to_string());
            self.from_env = false;
        }
        let Some(dir) = &self.dir else {
            return Ok(());
        };
        write_key_line(dir, OPENROUTER_KEY_VAR, value)
    }

    pub fn scrub(&self, text: &str) -> String {
        let Some(secret) = self.openrouter.as_deref() else {
            return text.to_string();
        };
        if secret.len() < 6 || !text.contains(secret) {
            return text.to_string();
        }
        text.replace(secret, "[redacted]")
    }
}

/// Rewrite `<dir>/keys` with `name=value` (or delete when empty), preserving all other
/// lines and enforcing mode `0600` on Unix.
pub fn write_key_line(dir: &Path, name: &str, value: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    #[cfg(unix)]
    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
    let path = dir.join("keys");
    let old = std::fs::read_to_string(&path).unwrap_or_default();
    let mut lines: Vec<String> = Vec::new();
    let mut placed = false;
    for line in old.lines() {
        let t = line.trim_start();
        let key = t.strip_prefix("export ").unwrap_or(t);
        let mine =
            key.split_once('=').is_some_and(|(k, _)| k.trim() == name) && !t.starts_with('#');
        if !mine {
            lines.push(line.to_string());
        } else if !placed && !value.is_empty() {
            lines.push(format!("{name}={value}"));
            placed = true;
        }
    }
    if !placed && !value.is_empty() {
        lines.push(format!("{name}={value}"));
    }
    let mut text = lines.join("\n");
    if !text.is_empty() {
        text.push('\n');
    }
    let fail = |e: std::io::Error| format!("cannot write {}: {e}", path.display());
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    opts.mode(0o600);
    let mut file = opts.open(&path).map_err(fail)?;
    #[cfg(unix)]
    file.set_permissions(std::fs::Permissions::from_mode(0o600))
        .map_err(fail)?;
    file.write_all(text.as_bytes()).map_err(fail)
}
