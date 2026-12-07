//! Single `bash` tool runner (FreeHand philosophy).
//!
//! Runs `bash -lc <command>` in the session working directory inside its own Unix
//! process group so timeouts and user interrupts cleanly terminate the whole tree.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct BashResult {
    pub output: String,
    pub exit_code: i32,
    pub timed_out: bool,
    pub cancelled: bool,
    pub elapsed_s: f64,
}

impl BashResult {
    /// Format the tool result text returned to the model.
    pub fn format_for_model(&self) -> String {
        let footer = if self.cancelled {
            format!("[cancelled after {:.1}s]", self.elapsed_s)
        } else if self.timed_out {
            format!("[timed out after {:.1}s, process group killed]", self.elapsed_s)
        } else {
            format!("[exit {}, {:.1}s]", self.exit_code, self.elapsed_s)
        };
        if self.output.is_empty() {
            footer
        } else if self.output.ends_with('\n') {
            format!("{}{footer}", self.output)
        } else {
            format!("{}\n{footer}", self.output)
        }
    }
}

/// Run `bash -lc <command>` in `cwd`, capturing combined stdout+stderr, respecting
/// `timeout` and `cancel`. Calls `on_output` periodically with the latest tail.
pub fn run_bash<F>(
    command: &str,
    cwd: &Path,
    timeout: Duration,
    max_output_bytes: usize,
    cancel: &Arc<AtomicBool>,
    mut on_output: F,
) -> BashResult
where
    F: FnMut(&str, f64),
{
    let start = Instant::now();
    let mut cmd = Command::new("bash");
    cmd.arg("-lc")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Put child in its own process group so killpg terminates subprocesses too.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            return BashResult {
                output: format!("failed to spawn bash: {err}"),
                exit_code: 127,
                timed_out: false,
                cancelled: false,
                elapsed_s: start.elapsed().as_secs_f64(),
            };
        }
    };

    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let buf = Arc::new(Mutex::new(Vec::<u8>::new()));
    let cap = max_output_bytes.max(4096);

    let spawn_reader = |stream: Option<Box<dyn Read + Send>>, shared: Arc<Mutex<Vec<u8>>>| {
        std::thread::spawn(move || {
            let Some(mut r) = stream else {
                return;
            };
            let mut chunk = [0u8; 4096];
            loop {
                match r.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        let mut guard = shared.lock().unwrap();
                        if guard.len() < cap * 4 {
                            guard.extend_from_slice(&chunk[..n]);
                        }
                    }
                }
            }
        })
    };

    let t_out = spawn_reader(stdout.map(|s| Box::new(s) as Box<dyn Read + Send>), buf.clone());
    let t_err = spawn_reader(stderr.map(|s| Box::new(s) as Box<dyn Read + Send>), buf.clone());

    let mut timed_out = false;
    let mut cancelled = false;
    let mut exit_code = -1;
    let mut last_len = 0usize;
    let mut last_tick = Instant::now();

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code().unwrap_or(-1);
                break;
            }
            Ok(None) => {
                if cancel.load(Ordering::Relaxed) {
                    cancelled = true;
                    kill_process_group(pid, &mut child);
                    break;
                }
                if start.elapsed() >= timeout {
                    timed_out = true;
                    kill_process_group(pid, &mut child);
                    break;
                }
                if last_tick.elapsed() >= Duration::from_millis(120) {
                    last_tick = Instant::now();
                    let snapshot = {
                        let guard = buf.lock().unwrap();
                        if guard.len() != last_len {
                            last_len = guard.len();
                            Some(String::from_utf8_lossy(&guard).into_owned())
                        } else {
                            None
                        }
                    };
                    if let Some(text) = snapshot {
                        on_output(&tail_preview(&text, 12), start.elapsed().as_secs_f64());
                    } else {
                        on_output("", start.elapsed().as_secs_f64());
                    }
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => {
                kill_process_group(pid, &mut child);
                break;
            }
        }
    }

    let _ = t_out.join();
    let _ = t_err.join();

    let raw = {
        let guard = buf.lock().unwrap();
        String::from_utf8_lossy(&guard).into_owned()
    };
    let output = truncate_head_tail(&raw, cap);

    BashResult {
        output,
        exit_code,
        timed_out,
        cancelled,
        elapsed_s: start.elapsed().as_secs_f64(),
    }
}

fn kill_process_group(pid: u32, child: &mut std::process::Child) {
    #[cfg(unix)]
    unsafe {
        let pgid = -(pid as libc::pid_t);
        libc::kill(pgid, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_millis(400);
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    #[cfg(unix)]
    unsafe {
        let pgid = -(pid as libc::pid_t);
        libc::kill(pgid, libc::SIGKILL);
    }
    let _ = child.kill();
    let _ = child.wait();
}

pub fn tail_preview(text: &str, max_lines: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= max_lines {
        text.trim_end().to_string()
    } else {
        let skipped = lines.len() - max_lines;
        let tail = lines[lines.len() - max_lines..].join("\n");
        format!("… ({skipped} earlier lines)\n{tail}")
    }
}

pub fn truncate_head_tail(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let half = max_bytes / 2;
    let head_end = floor_char_boundary(text, half);
    let tail_start = ceil_char_boundary(text, text.len().saturating_sub(half));
    let omitted = tail_start.saturating_sub(head_end);
    format!(
        "{}\n\n... [truncated {omitted} bytes; redirect output to a file to inspect in full] ...\n\n{}",
        &text[..head_end],
        &text[tail_start..]
    )
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}
