# unbridled

A minimal [FreeHand](https://github.com/microsoft/FreeHand)-inspired coding-agent TUI harness built on [`expo/exact3`](https://github.com/expo/exact3)'s terminal host (`exact-terminal` + `.contract`) and OpenRouter.

## Philosophy

Leave the decisions to the model:
- One concise runtime prompt (~200 words).
- One tool: `bash` (`bash -lc` in your working directory, process-group timeout & cancellation, detached jobs via `nohup`).
- Model-owned context: `transcript.json` is written after every turn; if the model edits it on disk (to compact, trim, reorganize, or add an `image_url` part), `unbridled` reloads the edited version before the next API call.
- OpenRouter-only: one API key (`OPENROUTER_API_KEY` or saved `0600` under `~/.config/unbridled/keys`), live model catalog (`/api/v1/models`), unified `reasoning.effort`, and real cost/token telemetry.

## Slash Commands

| Command | Description |
|---|---|
| `/model [slug]` | Choose an OpenRouter model (searchable picker, or pass any `provider/model` slug directly; `Ctrl+P`) |
| `/effort [level]` | Set OpenRouter `reasoning.effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`) |
| `/btw <question>` | Ask a forked, read-only side question concurrently without interrupting the active agent or polluting `transcript.json` |
| `/usage` | Show session context, token/cache totals, cost, `transcript.json` path, and OpenRouter key balance |
| `/settings` | Configure `OPENROUTER_API_KEY` (mode `0600`), bash timeout, and compact vs full tool output (`Ctrl+O`) |
| `/goal [text\|clear]` | Pin a persistent session objective shown above the prompt and injected into every turn (survives `transcript.json` edits) |
| `/new` | Start a fresh session |
| `/help` | Show commands and shortcuts |
| `/quit` | Exit |

## Build & Run

If you have a local sibling checkout of `expo/exact3` at `../exact3`, copy the local Cargo patch first:

```bash
cp .cargo/config.toml.example .cargo/config.toml
```

Build and run:

```bash
cargo run --release
```

CLI options:
- `unbridled --fullscreen` (`-f`) — alternate-screen fullscreen mode (default is inline scrollback)
- `unbridled --model <provider/model>` (`-m`) — override model
- `unbridled --effort <level>` (`-e`) — override reasoning effort
- `unbridled --goal "<objective>"` (`-g`) — set initial persistent goal
- `unbridled -p "<prompt>"` — headless one-shot mode

## Tests

```bash
cargo test
```
