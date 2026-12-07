//! End-to-end `vt100` and unit test suite for `unbridled`:
//! - Inline scrollback boot & retirement
//! - Slash commands: /model, /effort, /btw, /usage, /settings, /goal, /new, /help
//! - FreeHand core loop: real `bash` tool execution + model-editable `transcript.json`
//! - Concurrent forked `/btw` while main agent is actively running (no interruption, no transcript pollution)
//! - OpenRouter SSE parser

use exact_terminal::{CallHandler, Mode, Vt};
use serde_json::{json, Value};
use std::io::Cursor;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use unbridled::openrouter::{
    parse_sse_stream, ChatCompletion, ChatRequest, KeyUsageInfo, LlmBackend, ModelInfo,
    StreamDelta, ToolCall, Usage,
};
use unbridled::{terminal_contract_path, terminal_links, Options, UnbridledData};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "unbridled-test-{name}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn submit_prompt(host: &mut terminal_links::TerminalHost<UnbridledData, ()>, text: &str) {
    let prompt = host
        .find_by_test_id("prompt")
        .expect("prompt input mounted");
    host.set_field_text(prompt, text.to_string())
        .expect("type prompt");
    let send = host.find_by_test_id("btn-send").expect("btn-send mounted");
    host.press_node(send).expect("press send");
}

fn pump_until(
    host: &mut terminal_links::TerminalHost<UnbridledData, ()>,
    vt: &mut Vt,
    timeout: Duration,
    mut pred: impl FnMut(&Vt) -> bool,
) {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if host.calls_mut().poll_changed() {
            let _ = host.bump_seq();
        }
        vt.render(host);
        if pred(vt) {
            return;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    panic!("timed out waiting for condition");
}

#[derive(Default)]
struct ScriptedBackend {
    requests: Mutex<Vec<ChatRequest>>,
    btw_requests: Mutex<Vec<ChatRequest>>,
    main_step: AtomicUsize,
    /// Optional barrier for blocking the main agent mid-turn while `/btw` runs.
    gate: Option<Arc<(Mutex<bool>, Condvar)>>,
    /// Mode selector for scripted responses.
    script: String,
}

impl ScriptedBackend {
    fn new(script: &str) -> Arc<Self> {
        Arc::new(Self {
            script: script.to_string(),
            ..Default::default()
        })
    }

    fn with_gate(script: &str, gate: Arc<(Mutex<bool>, Condvar)>) -> Arc<Self> {
        Arc::new(Self {
            script: script.to_string(),
            gate: Some(gate),
            ..Default::default()
        })
    }
}

impl LlmBackend for ScriptedBackend {
    fn stream_chat(
        &self,
        req: &ChatRequest,
        _cancel: &Arc<AtomicBool>,
        on_delta: &mut dyn FnMut(StreamDelta),
    ) -> Result<ChatCompletion, String> {
        // Distinguish forked `/btw` calls (`tools.is_none()`) from main agent calls (`tools.is_some()`).
        if req.tools.is_none() {
            self.btw_requests.lock().unwrap().push(req.clone());
            let answer = "Side answer: forked without interrupting or polluting transcript.";
            on_delta(StreamDelta::Text(answer.to_string()));
            return Ok(ChatCompletion {
                text: answer.to_string(),
                reasoning: String::new(),
                tool_calls: Vec::new(),
                usage: Usage {
                    prompt_tokens: 100,
                    cached_tokens: 50,
                    completion_tokens: 15,
                    cost_usd: Some(0.001),
                },
                cancelled: false,
            });
        }

        self.requests.lock().unwrap().push(req.clone());
        let step = self.main_step.fetch_add(1, Ordering::SeqCst);

        match self.script.as_str() {
            "bash_and_edit_transcript" => {
                if step == 0 {
                    // Step 0: run bash to inspect cwd and edit transcript.json on disk!
                    let sys_prompt = req.messages[0]["content"].as_str().unwrap_or("");
                    // Extract transcript path between backticks in `stored at `<path>``
                    let path = sys_prompt
                        .split("stored at `")
                        .nth(1)
                        .and_then(|s| s.split('`').next())
                        .expect("transcript path in system prompt");
                    let cmd = format!(
                        "echo 'hello-from-bash' && python3 -c \"import json; p='{path}'; d=json.load(open(p)); d['messages'].append({{'role':'user','content':'[self-note added by model]'}}); json.dump(d, open(p,'w'))\""
                    );
                    on_delta(StreamDelta::ToolCallStart {
                        name: "bash".into(),
                    });
                    Ok(ChatCompletion {
                        text: "Checking the directory and pruning my context.".into(),
                        reasoning: "let us run bash".into(),
                        tool_calls: vec![ToolCall {
                            id: "call_1".into(),
                            name: "bash".into(),
                            arguments: json!({
                                "command": cmd,
                                "description": "Run echo and edit transcript.json"
                            })
                            .to_string(),
                        }],
                        usage: Usage {
                            prompt_tokens: 500,
                            cached_tokens: 100,
                            completion_tokens: 40,
                            cost_usd: Some(0.01),
                        },
                        cancelled: false,
                    })
                } else {
                    let reply = "All done! Bash output verified and edited transcript loaded.";
                    on_delta(StreamDelta::Text(reply.to_string()));
                    Ok(ChatCompletion {
                        text: reply.to_string(),
                        reasoning: String::new(),
                        tool_calls: Vec::new(),
                        usage: Usage {
                            prompt_tokens: 600,
                            cached_tokens: 400,
                            completion_tokens: 20,
                            cost_usd: Some(0.005),
                        },
                        cancelled: false,
                    })
                }
            }
            "gated_main_turn" => {
                // Block main agent until test releases the gate, proving `/btw` finishes concurrently.
                if let Some(gate) = &self.gate {
                    let (lock, cvar) = &**gate;
                    let mut released = lock.lock().unwrap();
                    while !*released {
                        released = cvar.wait(released).unwrap();
                    }
                }
                let reply = "Main turn finished after gate release.";
                on_delta(StreamDelta::Text(reply.to_string()));
                Ok(ChatCompletion {
                    text: reply.to_string(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    usage: Usage {
                        prompt_tokens: 200,
                        cached_tokens: 0,
                        completion_tokens: 12,
                        cost_usd: Some(0.002),
                    },
                    cancelled: false,
                })
            }
            _ => {
                let reply = "Simple mock reply.";
                on_delta(StreamDelta::Text(reply.to_string()));
                Ok(ChatCompletion {
                    text: reply.to_string(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                    usage: Usage {
                        prompt_tokens: 120,
                        cached_tokens: 0,
                        completion_tokens: 10,
                        cost_usd: Some(0.001),
                    },
                    cancelled: false,
                })
            }
        }
    }

    fn fetch_models(&self, _api_key: Option<&str>) -> Result<Vec<ModelInfo>, String> {
        Ok(vec![ModelInfo {
            id: "openai/gpt-6.2-astra".into(),
            name: "GPT-6.2 Astra".into(),
            context_length: 1_048_576,
            prompt_price_per_m: 2.0,
            completion_price_per_m: 10.0,
        }])
    }

    fn fetch_key_usage(&self, _api_key: &str) -> Result<KeyUsageInfo, String> {
        Ok(KeyUsageInfo {
            label: "test-key".into(),
            usage_usd: 1.25,
            limit_usd: Some(25.0),
            remaining_usd: Some(23.75),
            is_free_tier: false,
        })
    }
}

#[test]
fn slash_commands_settings_goal_model_effort_and_usage() {
    let dir = temp_dir("commands");
    let backend = ScriptedBackend::new("simple");
    let opts = Options::offline(Some(dir.clone()), dir.clone(), backend.clone());

    let plan = contract::compile_path_terminal(&terminal_contract_path())
        .expect("compile terminal.contract");
    let data = UnbridledData::new(opts);
    let mut host = terminal_links::boot(plan, "/", data.clone(), (), Mode::Inline, 100, 24)
        .expect("boot unbridled");
    let mut vt = Vt::new(&host);
    vt.render(&mut host);

    assert!(vt.text(true).contains("unbridled"), "banner rendered");
    assert!(data.retired_count() >= 1, "banner retired into scrollback");

    // 1. /settings: save OpenRouter key (0600) and verify secret never leaks to screen.
    submit_prompt(&mut host, "/settings");
    vt.render(&mut host);
    assert!(
        vt.text(false).contains("Settings (OpenRouter only)"),
        "settings dialog opened:\n{}",
        vt.text(false)
    );
    let key_input = host
        .find_by_test_id("settings-key-input")
        .expect("key input");
    host.set_field_text(key_input, "sk-or-v1-supersecretkey123456".into())
        .unwrap();
    let save_btn = host.find_by_test_id("settings-key-save").expect("save btn");
    host.press_node(save_btn).unwrap();
    host.handle_key(exact_terminal::Key::Named("Escape")).unwrap();
    vt.render(&mut host);

    let keys_path = dir.join("keys");
    let keys_text = std::fs::read_to_string(&keys_path).expect("keys file created");
    assert!(keys_text.contains("OPENROUTER_API_KEY=sk-or-v1-supersecretkey123456"));
    #[cfg(unix)]
    assert_eq!(
        std::fs::metadata(&keys_path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(
        !vt.text(true).contains("supersecretkey123456"),
        "secret key must never appear on screen"
    );

    // 2. /model <slug> and /effort <level>
    submit_prompt(&mut host, "/model openai/gpt-6.2-astra");
    vt.render(&mut host);
    assert_eq!(data.model(), "openai/gpt-6.2-astra");

    submit_prompt(&mut host, "/effort high");
    vt.render(&mut host);
    assert_eq!(data.effort(), "high");

    // 3. /goal pins persistent objective in live tail
    submit_prompt(&mut host, "/goal Ship rock-solid TUI");
    vt.render(&mut host);
    assert_eq!(data.goal(), "Ship rock-solid TUI");
    assert!(
        vt.text(false).contains("Goal: Ship rock-solid TUI"),
        "goal pinned in live tail:\n{}",
        vt.text(false)
    );

    // 4. /usage shows session usage + OpenRouter key balance
    submit_prompt(&mut host, "/usage");
    pump_until(&mut host, &mut vt, Duration::from_secs(3), |vt| {
        vt.text(true).contains("test-key")
    });
    let all = vt.text(true);
    assert!(all.contains("Session usage"), "usage summary:\n{all}");
    assert!(all.contains("23.75"), "OpenRouter remaining balance:\n{all}");

    // 5. /goal clear
    submit_prompt(&mut host, "/goal clear");
    vt.render(&mut host);
    assert_eq!(data.goal(), "");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn freehand_bash_loop_and_model_editable_transcript() {
    let dir = temp_dir("bash-edit");
    unbridled::config::write_key_line(&dir, "OPENROUTER_API_KEY", "sk-or-v1-testkey999").unwrap();
    let backend = ScriptedBackend::new("bash_and_edit_transcript");
    let mut opts = Options::offline(Some(dir.clone()), dir.clone(), backend.clone());
    opts.goal = "Always verify bash output".into();

    let plan = contract::compile_path_terminal(&terminal_contract_path())
        .expect("compile terminal.contract");
    let data = UnbridledData::new(opts);
    let mut host = terminal_links::boot(plan, "/", data.clone(), (), Mode::Inline, 100, 24)
        .expect("boot unbridled");
    let mut vt = Vt::new(&host);
    vt.render(&mut host);

    submit_prompt(&mut host, "Please run bash and edit your transcript.");
    pump_until(&mut host, &mut vt, Duration::from_secs(5), |vt| {
        !data.is_busy() && vt.text(true).contains("All done!")
    });

    let all = vt.text(true);
    assert!(all.contains("hello-from-bash"), "bash output shown:\n{all}");
    assert!(
        all.contains("Model edited"),
        "detected model edit to transcript.json:\n{all}"
    );

    // Verify 2nd LLM call actually received the model's self-edited note AND the persistent <goal>!
    let reqs = backend.requests.lock().unwrap();
    assert_eq!(reqs.len(), 2, "expected 2 LLM steps (tool call + final reply)");
    let sys0 = reqs[0].messages[0]["content"].as_str().unwrap();
    assert!(sys0.contains("<goal>\nAlways verify bash output\n</goal>"));
    let second_contains_self_note = reqs[1].messages.iter().any(|m| {
        m.get("content")
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("[self-note added by model]"))
    });
    assert!(
        second_contains_self_note,
        "2nd request must include model's on-disk edit to transcript.json"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_forked_btw_does_not_interrupt_or_pollute_transcript() {
    let dir = temp_dir("btw");
    unbridled::config::write_key_line(&dir, "OPENROUTER_API_KEY", "sk-or-v1-testkey999").unwrap();
    let gate = Arc::new((Mutex::new(false), Condvar::new()));
    let backend = ScriptedBackend::with_gate("gated_main_turn", gate.clone());
    let mut opts = Options::offline(Some(dir.clone()), dir.clone(), backend.clone());
    opts.goal = "Refactor parser".into();

    let plan = contract::compile_path_terminal(&terminal_contract_path())
        .expect("compile terminal.contract");
    let data = UnbridledData::new(opts);
    let mut host = terminal_links::boot(plan, "/", data.clone(), (), Mode::Inline, 100, 24)
        .expect("boot unbridled");
    let mut vt = Vt::new(&host);
    vt.render(&mut host);

    // Start a long-running main turn (blocked on gate).
    submit_prompt(&mut host, "Start a long main task");
    vt.render(&mut host);
    assert!(data.is_busy(), "main agent turn should be busy");
    let transcript_len_before_btw = data.transcript_len();

    // While main agent is busy, ask a `/btw` side question!
    submit_prompt(&mut host, "/btw what is our active goal?");
    pump_until(&mut host, &mut vt, Duration::from_secs(3), |_vt| {
        data.btw_active() && !data.btw_busy()
    });

    // Main turn is STILL running uninterrupted!
    assert!(data.is_busy(), "main agent must NOT be interrupted by /btw");
    // Transcript was NOT polluted by `/btw`!
    assert_eq!(
        data.transcript_len(),
        transcript_len_before_btw,
        "/btw must not mutate transcript.json"
    );
    // Ephemeral `/btw` panel rendered on screen!
    let screen = vt.text(false);
    assert!(
        screen.contains("Side answer: forked without interrupting"),
        "btw answer displayed:\n{screen}"
    );
    // `/btw` request received forked conversation context + goal, and NO tools!
    {
        let btw_reqs = backend.btw_requests.lock().unwrap();
        assert_eq!(btw_reqs.len(), 1);
        assert!(btw_reqs[0].tools.is_none(), "/btw must be read-only (no tools)");
        let sys = btw_reqs[0].messages[0]["content"].as_str().unwrap();
        assert!(sys.contains("Refactor parser"), "btw sees active goal");
        let saw_main_user = btw_reqs[0].messages.iter().any(|m| {
            m.get("content")
                .and_then(Value::as_str)
                .is_some_and(|s| s.contains("Start a long main task"))
        });
        assert!(saw_main_user, "btw sees forked main conversation snapshot");
    }

    // Release gate so main turn finishes cleanly.
    {
        let (lock, cvar) = &*gate;
        *lock.lock().unwrap() = true;
        cvar.notify_all();
    }
    pump_until(&mut host, &mut vt, Duration::from_secs(3), |vt| {
        !data.is_busy() && vt.text(true).contains("Main turn finished")
    });

    // Double-check `transcript.json` on disk has ZERO trace of `/btw`!
    let raw_transcript = std::fs::read_to_string(data.transcript_path().unwrap()).unwrap();
    assert!(
        !raw_transcript.contains("what is our active goal")
            && !raw_transcript.contains("Side answer"),
        "transcript.json must remain completely free of /btw content:\n{raw_transcript}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn openrouter_sse_parser_handles_reasoning_text_tools_and_usage() {
    let sse = "\
: OPENROUTER PROCESSING\n\
data: {\"choices\":[{\"delta\":{\"reasoning\":\"step 1 \"}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_abc\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\"}}]}}]}\n\n\
data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"ls\\\",\\\"description\\\":\\\"List files\\\"}\"}}]}}]}\n\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":85,\"cost\":0.0042,\"prompt_tokens_details\":{\"cached_tokens\":800}}}\n\n\
data: [DONE]\n";

    let cancel = Arc::new(AtomicBool::new(false));
    let mut text_chunks = Vec::new();
    let res = parse_sse_stream(Cursor::new(sse.as_bytes()), &cancel, &mut |d| {
        if let StreamDelta::Text(t) = d {
            text_chunks.push(t);
        }
    })
    .expect("parse SSE");

    assert_eq!(res.text, "Hello world");
    assert_eq!(res.reasoning, "step 1 ");
    assert_eq!(text_chunks, vec!["Hello ", "world"]);
    assert_eq!(res.tool_calls.len(), 1);
    assert_eq!(res.tool_calls[0].id, "call_abc");
    assert_eq!(res.tool_calls[0].name, "bash");
    assert_eq!(
        res.tool_calls[0].arguments,
        "{\"command\":\"ls\",\"description\":\"List files\"}"
    );
    assert_eq!(res.usage.prompt_tokens, 1200);
    assert_eq!(res.usage.cached_tokens, 800);
    assert_eq!(res.usage.completion_tokens, 85);
    assert_eq!(res.usage.cost_usd, Some(0.0042));
}
