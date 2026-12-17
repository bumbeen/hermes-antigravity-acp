# Hermes Antigravity ACP

> [!IMPORTANT]
> **This plugin was entirely vibe coded** using Claude (Anthropic), Gemini (Google), and ChatGPT / Codex (OpenAI). Before installing or trusting it with your setup, have your own AI agent review the source code against how you use Hermes to make sure it actually helps your workflow and behaves the way you expect.
>
> **Not actively maintained:** This repository is shared as-is to show what is possible with Hermes and Antigravity ACP. Pull requests and issues are turned off — please **fork this repo** if you want additional functionality or customization.

Standalone **Hermes Agent v1.0.0** `kind: model-provider` plugin that drives the official, unmodified Google Antigravity CLI (`agy acp`) over persistent stateful **Agent Client Protocol (ACP)** sessions.

Works across **Hermes Desktop**, **Ink TUI**, **CLI**, **Discord**, **Telegram**, **Slack**, **WhatsApp**, and **Memory Providers** (built-in memory + external providers like Honcho, Mem0, and Hindsight) with **zero core Hermes patches**.

---

## Google Antigravity Terms & Acceptable-Use Alignment

This plugin is built to work through the official Antigravity CLI rather than bypass it (this is a factual design summary, not legal advice — review Google's current Antigravity Terms, including Section 6 Acceptable Use, for your own account):

- **Unmodified official CLI only:** Launches `agy acp` as a normal local subprocess using your existing OS user login (`agy login`), without modifying, patching, or replacing the official binary.
- **Documented stateful ACP sessions:** Uses the standard `initialize` → `session/new` → `session/prompt` (and `session/resume` / `session/fork`) ACP lifecycle rather than scraping CLI output or emulating an unofficial stateless API proxy.
- **No credential extraction or proxying:** Never reads, copies, exports, relays, or intercepts Antigravity OAuth tokens, cookies, or refresh credentials. Strips unrelated provider API keys (`GEMINI_*`, `GOOGLE_*`, `OPENAI_*`, `ANTHROPIC_*`, etc.) from the spawned `agy` environment.
- **`--agent` hard-blocked:** Passing `--agent` or `--agent=...` (via `HERMES_ANTIGRAVITY_ACP_ARGS` or custom CLI args) is rejected up front because it triggers 4× quota billing and carries Terms risk.
- **Human-in-the-loop approval for ACP permission requests:** Under `default_mode: default` (the default) and `plan`, the plugin **never** auto-approves native `agy` tools (`run_command`, `write_file`, `edit_file`, etc.) — every permission request emitted by `agy` escalates through Hermes's interactive approval gate (`approval.gate.request_tool_approval`) using strictly one-time `allow_once` / `reject_once` picks. Note that `agy >= 1.5.30` also honors saved allow/deny/ask permission rules in your Antigravity `settings.json` before escalating prompts to Hermes, and `default_mode: accept-edits` / `auto` plus Hermes's `/yolo` or `approvals.mode` settings still apply.
- **Personal single-user access only:** Your Antigravity CLI login is a personal entitlement. When running Hermes messaging gateways (Discord, Telegram, Slack, WhatsApp), restrict access via `allowed_users` strictly to the account owner — do not share, resell, or redistribute a personal Antigravity login across multiple users.
- **Opt-in auxiliary calls & billing transparency:** `allow_aux_calls` defaults to `false` (opt-in) so background title/summary tasks fall back to Hermes's configured auxiliary provider unless explicitly enabled. Hermes reports Antigravity usage as subscription-included (`$0` / `included`), though Google AI plan overage credits may apply if enabled on your Google account.

---

## Prerequisites

1. **Hermes Agent >= 1.0.0**
2. **Google Antigravity CLI (`agy`)** installed and signed in:
   ```bash
   agy --version
   agy login
   ```
   Claude models (Claude Opus, Claude Sonnet) require **`agy >= 1.5.1`**.

---

## Installation

Install directly from a local checkout or Git URL using the stock Hermes plugin manager:

```bash
hermes plugins install --enable /path/to/hermes-antigravity-acp
# or from a git repository:
hermes plugins install --enable https://github.com/bumbeen/hermes-antigravity-acp
```

---

## Selecting Antigravity ACP

### Hermes Desktop
1. Open **Settings → Models** (or the in-chat **Model Picker**).
2. Choose **Antigravity ACP** and select one of your account's discovered models (for example `gemini-4-neon`, `gemini-4-hydrogen`, `claude-opus-5-5`, or `claude-sonnet-5-5`).
3. Optional: adjust reasoning effort — the picker offers only the levels the selected model supports (see [Per-Model Thinking Levels](#per-model-thinking-levels)).

### Hermes CLI / TUI
```bash
hermes model
```
Pick **Antigravity ACP** from the provider list. Hermes checks `agy` availability and login status via a zero-inference handshake, lists your account's live models, and saves your selection.

You can also inspect or manage sign-in directly through Hermes's auth CLI (or **Hermes Desktop → Settings → Accounts**):
```bash
hermes auth status antigravity-acp
hermes auth add antigravity-acp
hermes auth logout antigravity-acp
```

You can also use short model aliases in `/model`:
- `neon` → `gemini-4-neon`
- `hydrogen` → `gemini-4-hydrogen`
- `carbon` → `gemini-4-carbon`
- `opus` → `claude-opus-5-5`
- `sonnet` → `claude-sonnet-5-5`

An effort suffix selects the model and its thinking level in one step (`opus-high`, `neon-xhigh`, `claude-opus-5-5-high`), clamped to what the target model supports.

---

## Configuration Reference

Configure plugin settings in `~/.hermes/config.yaml` (or **Hermes Desktop → Capabilities → Plugins → antigravity-acp**):

```yaml
plugins:
  entries:
    antigravity-acp:
      settings:
        # Optional explicit path to `agy` (overrides PATH; env vars still win)
        binary: ""
        # Default model when a Hermes turn does not specify one
        default_model: ""
        # Default thinking effort: "", "low", "medium", "high", "xhigh"
        # (clamped to the active model's supported levels)
        default_thinking: ""
        # ACP permission mode: "default", "accept-edits", "auto", "plan"
        # ("default"/"plan" enforce Hermes human-in-the-loop approval;
        # "accept-edits"/"auto" auto-approve native edits/tools inside `agy`)
        default_mode: "default"
        # Optional `--gemini-dir` passed to `agy acp` (empty = ~/.gemini).
        # When set, /usage quota bars are skipped (`agy usage` cannot target it).
        gemini_dir: ""
        # Keep false (recommended) so Hermes owns instructions & bridged tools cleanly
        include_default_customizations: false
        # Fallback CWD when no session workspace is set
        workspace_dir: ""

        # Hermes tools exposed to `agy` over the local loopback MCP bridge.
        # Leave empty for the curated stock v1.0.0 default set (memory,
        # session_search, skills, cron, browser, web, media, clarify, todos,
        # Discord, connectors, desktop preview/UI — each automatically gated by
        # the active session's toolsets and requirements). Native shell/file/
        # subagent tools are never bridged.
        hermes_tools: []

        # Direct ACP MCP servers passed straight to `agy acp` (names from
        # Hermes `mcp_servers` or inline {name, command/url} dicts).
        extra_mcp_servers: []

        # Automatically expose all enabled MCP servers configured in the active
        # Hermes profile via the 2-tool lazy proxy (`mcp_list` + `mcp_call`).
        # Servers in `extra_mcp_servers` are excluded to avoid duplicates.
        bridge_all_hermes_mcp: true

        # Explicit additional Hermes MCP servers to expose via `mcp_list` +
        # `mcp_call`. Supports `"*"` as an explicit wildcard equivalent to
        # `bridge_all_hermes_mcp: true`.
        bridged_mcp_servers: []

        # Approval policy
        auto_approve_mcp: true
        auto_approve_servers: []
        ask_tools: ["computer_use", "browser_vault", "manage_catalog", "discord_admin"]

        # Pool & timeout controls
        max_concurrent_sessions: 4
        session_idle_ttl_seconds: 1800
        turn_inactivity_timeout_seconds: 1800

        # Auxiliary calls (session titles, compression summaries, etc.)
        # Opt-in (defaults to false so background tasks fall back to Hermes's
        # configured auxiliary provider; Google AI plan overage credits may apply
        # if enabled on your account).
        aux_model: ""
        allow_aux_calls: false

        # Cross-restart session resume (opaque session IDs under <hermes_home>/cache/)
        persist_sessions: true

        # Share Hermes attachment & media cache dirs (`attachments`, `cache/documents`,
        # `cache/images`, `cache/audio`) via ACP `additionalDirectories` when supported
        share_hermes_attachment_dirs: true
```

### Persistent Sessions, Native `/branch` Forking & Live Mode Sync
- **Cross-restart session resume (`persist_sessions: true`):** Opaque Antigravity session IDs and transcript fingerprints are persisted under `<hermes_home>/cache/antigravity-acp/`. Restarting Hermes or reopening a conversation automatically resumes the existing Antigravity session via `session/resume` without resending prior history or losing the prompt cache.
- **Native `/branch` session forking & graceful close:** Branched Hermes conversations fork directly from the parent Antigravity session via ACP `session/fork` (when supported by `agy`) while preserving prompt cache continuity, and idle or evicted sessions shut down cleanly via `session/close`.
- **Live mode & `/yolo` sync:** Changes to `default_mode` apply to live pooled sessions between turns with zero restart overhead, while Hermes `/yolo` and `approvals.mode: off` stay strictly live per-tool-call through Hermes's approval gate.
- **Sessions survive `/stop`, interrupts & mid-turn redirects:** When `agy` acknowledges `session/cancel` in time, the Antigravity session (and its resume record) stays alive, and the next turn sends only your new message — so `/stop`, Desktop stop, and redirecting a turn mid-flight keep the full context and prompt cache. Crashes, cancel timeouts, `/undo`, and edited history still start from a fresh or reseeded session.
- **Native mid-turn `/busy steer` (`agy >= 1.5.0`):** With `/busy steer` (`display.busy_input_mode: steer`) or `/steer`, a message sent while a turn runs reaches `agy` right away as another `session/prompt` on the same session, never `session/cancel`: `agy` finishes its current step, picks up your message, and the same turn carries on (steers can chain). The reply streams as one message, token usage is counted once across the steered turn, and the next turn reuses the same session. A steer waits while a permission prompt is open; one `agy` refuses, or that arrives after the turn's last step, is delivered by Hermes after the turn instead. On `agy < 1.5.0` steers always wait for the turn's end. `/busy queue` (run as the next turn) and `/busy interrupt` (stop, then send) work as before.

### Live Plan Checklists, Redacted Tool Cards & Inline Edit Diffs
- **Live task checklists:** Antigravity ACP `plan` updates and `agy`'s own `update_steps` checklist calls (shown as the checklist, not as raw-JSON tool cards) sync live into Hermes's task store (`todo_list` / Desktop task panel) with monotonic revision tracking and clean fallbacks when no task store is attached.
- **Readable shell cards:** native `run_command` cards show the command line and the tail of its output with the exit code.
- **Long-running commands:** while a native command or subagent call is still running, the inactivity timeout waits up to `max(2 × turn_inactivity_timeout_seconds, 1 hour)` of silence before giving up.
- **Background work that outlives the prompt:** when `agy` ends its prompt while a background command (not a daemon), a scheduled wake, or a subagent it started is still running, the turn stays open, approval prompts included, until that work finishes and `agy`'s own follow-up reply ends (at most 30 minutes). Late replies stream into the same message, permission requests still reach you, a steer goes in as a new prompt without stopping the running work, and `/stop` cancels it. Turns with no such work end at once.
- **Redacted tool cards & mid-tool progress:** Tool arguments, titles, locations, and intermediate progress updates are redacted before reaching Hermes UIs (covering credentials, headers, tokens, and API keys) and bounded against oversized payloads.
- **Inline unified edit diffs:** Successful native Antigravity file edits (`edit_file`, `replace_file_content`, `multi_replace_file_content`, `kind: "edit"`) surface capped unified diffs inline in Hermes Desktop, TUI, and CLI, while denied or failed edits report their actual error message without rendering a fake diff.

### Usage, Cache Hits, Thinking Tokens & `/usage` Parity
- **Per-turn token accounting:** Accurately reports prompt, completion, cached-read, cache-write, and thinking/reasoning tokens per turn, syncing the live context window advertised by `agy` directly to Hermes without double-counting multi-tool turns.
- **Subscription-included cost & `/usage`:** Reports Antigravity usage as subscription-included (`$0` / `included` in Hermes) and integrates with Hermes `/usage` to display your active Antigravity plan, CLI version, and available model count. Note that Google AI plan overage credits may still apply on your Google account if you have overage credits enabled.
- **Real 5-hour & weekly quota bars:** `/usage` shows each model group's 5-hour and weekly plan quota (percent left and reset time) from the official, read-only `agy usage --json` command (zero inference, cached for 60 seconds). With a custom `gemini_dir`, quota is skipped rather than shown for the wrong account, since `agy usage` always reports the default login.
- **Plan-limit exhaustion:** When a turn fails and `agy usage --json` shows the active model's quota group used up, Hermes reports a plan-limit error with the reset time and skips provider fallback, so the turn is never silently moved to another (possibly paid API) provider. The message suggests a `/model` from the other model group when it still has quota.
- **Hidden upstream failures, refusal accuracy & truncation warnings:** Quota refusals (`stopReason: "refusal"` paired with a quota/429 step error, quota refusal wording such as `"5-hour usage limit reached"`, `"5-hour third-party usage limit reached"`, `"Usage Limit Reached"`, `"You have reached your current quota"`, or `"third-party quota reached"`, or an exhausted quota group confirmed by `agy usage --json`) are treated as plan limits (no provider fallback), while genuine content/safety refusals pass through cleanly as `content_filter`. Silent connection-loss replies anchored at the start of the assistant text (`"Agent connection was lost and could not be re-established:"`) are caught as retryable errors instead of normal replies. After each turn, the plugin also reads only the newest step of that session's own local log (`antigravity-cli/conversations/<session>.db`, strictly read-only, links refused, silently skipped if unreadable): `QUOTA_EXHAUSTED`, `"5-hour ... usage limit reached"`, and `"third-party quota reached"` become plan limits, 429/`RESOURCE_EXHAUSTED` a rate limit, 5xx and a 404 after the reply started a retryable error, and Claude's `INVALID_THINKING_SIGNATURE` drops the broken session (and its resume record) so the retry starts fresh. When `agy` emits a message truncation notice (e.g., `"Your message was truncated ... N bytes"`, or `<truncated N bytes>` on a `user_message_chunk`), a warning is logged.

### Cross-Platform Support & Resilience (Linux, macOS, Windows)
- **Desktop GUI binary discovery & Windows `.cmd` support:** Automatically discovers `agy` across common macOS, Linux, and Windows GUI install paths (Homebrew, mise, npm, bun, Volta, asdf, Scoop, WinGet, `~/.hermes/bin`), expands `$VAR`/`%VAR%` paths, prefers Windows `.exe`/`.cmd`/`.bat` executables over extensionless POSIX shims, wraps `.cmd`/`.bat` shims via `cmd.exe`, and cleans up full Windows child process trees (`taskkill /T`).
- **Clean `/stop` interrupts & pre-delta crash recovery:** User interrupts (`/stop` / Desktop stop) cancel the active ACP turn cleanly via `session/cancel` without spurious retries or error logs (keeping the session, as above), and an unexpected `agy` transport crash before the first output delta automatically invalidates the dead session and retries once on a fresh or resumed session.

### Multimodal & Attachment Parity
- **Images (`image_url`, `input_image`, `image`):** Base64 data URLs and safe local image paths or `file://` URIs (checked against Hermes's file-safety rules, image MIME type, and a 15 MB size limit) are sent as native ACP image blocks whenever the active session advertises image input; remote HTTP/HTTPS URLs and blocked/oversized paths fall back cleanly to safe text references.
- **Audio (`input_audio`, `audio`):** OpenAI `input_audio` (`wav`, `mp3`, `ogg`, `flac`, `m4a`, etc.) and ACP audio blocks forward natively when `agy` advertises `promptCapabilities.audio`, falling back cleanly to text otherwise.
- **Files (`file`, `input_file`):** Inline text and base64 files forward as ACP embedded-context `resource` blocks when `agy` advertises `promptCapabilities.embeddedContext`, with safe filename/URI text fallbacks otherwise.
- **Hermes attachment directories (`share_hermes_attachment_dirs: true`):** Hermes's attachment and media cache directories (`attachments`, `cache/documents`, `cache/images`, `cache/audio` — honoring populated legacy `document_cache`, `image_cache`, `audio_cache` layouts under `<hermes_home>`) are passed via ACP `additionalDirectories` (when supported by `agy`) on both `session/new` and `session/resume` so Antigravity can read attached files directly without restarting the session.

### Bridged Media Auto-Attach
Files produced by bridged Hermes media tools (`image_generate`, `video_generate`, `text_to_speech`) are attached to the reply automatically: at the end of a completed turn, the plugin appends a `MEDIA:` line for each produced file the model's reply does not already include, mirroring stock Hermes auto-attach. Voice-compatible speech also gets `[[audio_as_voice]]`, so it arrives as a voice bubble.
- **Where:** messaging platforms (Discord, Telegram, Slack, WhatsApp, Signal, Matrix, …), cron deliveries, and Hermes Desktop (which renders `MEDIA:` files inline but would print `[[audio_as_voice]]` as text, so it is left out there). Not on CLI/TUI, `api_server`, ACP, batch, subagent, or webhook surfaces, where a `MEDIA:` tag would print as text or expose a host file path.
- **Not on** failed tool results or interrupted turns.
- **`agy`'s native `generate_image`** is attached the same way when its `imagePath` is a local regular file that passes Hermes's file-safety guard, the 15 MB limit, and a PNG/JPEG/GIF/WebP magic-byte check (anything else is not attached). Only `agy`'s own `generate_image` tool can attach this way: an `imagePath` returned by an MCP tool or any other tool is ignored.

### Per-Model Thinking Levels
Thinking levels follow the selected model, as `agy` advertises them for that model:

| Models | Levels |
| --- | --- |
| Gemini 4 Neon, Gemini 4 Hydrogen | `low`, `medium`, `high`, `xhigh` |
| Gemini 4 Carbon, Claude Opus, Claude Sonnet | `low`, `medium`, `high` |
| Orchestrator models (`gemini-pro-orchestrator-*`) | no thinking control |

- A level the model does not support steps down to the nearest one it does (`xhigh` on Opus runs at `high`); on models with no thinking control the level is ignored. If `agy` rejects a requested thinking level (for example with a JSON-RPC `-32602` invalid-param error), the plugin logs a warning and keeps the session's current/default reasoning effort rather than failing the turn.
- `/reasoning none` (reasoning disabled) lowers the session to the model's lowest supported level; Antigravity has no "off" setting.
- Leaving reasoning unset keeps the session's current level.

### Memory Providers
Built-in Hermes `memory` (both `memory` and `user` targets), `session_search`, and active external **Memory Providers** (e.g., Honcho, Mem0, Hindsight) are discovered dynamically per turn and bridged automatically through the local loopback MCP server. Writes to built-in `memory` mirror to active external memory providers identically to stock Hermes.

### `extra_mcp_servers` vs `bridge_all_hermes_mcp` / `bridged_mcp_servers` (`agy`'s 127-Tool Cap)
Antigravity CLI enforces a **127-tool cap** across all attached MCP servers:
- By default (**`bridge_all_hermes_mcp: true`**), every enabled MCP server configured in your active Hermes profile is automatically exposed through just **2 compact lazy-bridge tools** (`mcp_list` and `mcp_call`), keeping tool counts well below 127 while reusing Hermes's existing MCP connections, OAuth sessions, `tools.include` / `tools.exclude` filters, and per-session `enabled_toolsets` / `disabled_toolsets` restrictions. `mcp_list` and `mcp_call` remain registered under auto-bridging even when zero MCP servers are enabled at session start (unless an agent explicitly restricts `enabled_toolsets` to empty), so servers added or enabled mid-session via `manage_connections` or `hermes mcp add` work immediately without restarting the ACP session.
- Set **`bridge_all_hermes_mcp: false`** to bridge only the servers listed in **`bridged_mcp_servers`** (or include `"*"` in `bridged_mcp_servers` as an explicit wildcard). When `bridge_all_hermes_mcp: false` and `bridged_mcp_servers` is empty, `mcp_list` and `mcp_call` are omitted completely.
- Use **`extra_mcp_servers`** only for small, credential-free local stdio or unauthenticated HTTP MCP servers you want attached directly to `agy acp`. Any `extra_mcp_servers` entry containing credential-bearing HTTP headers (`Authorization`, `Cookie`, `X-Api-Key`, etc.), URL userinfo (`https://user:pass@...`), or secret/provider environment variables (`GEMINI_*`, `GOOGLE_*`, `OPENAI_*`, `ANTHROPIC_*`, `*_API_KEY`, `*_TOKEN`, `*_SECRET`, etc.) is skipped with a warning directing you to `bridged_mcp_servers` / `bridge_all_hermes_mcp`. Servers listed in `extra_mcp_servers` are automatically excluded from the lazy bridge so they are never double-exposed. Note that Hermes `tools.include` / `tools.exclude` filters do not apply to directly attached `extra_mcp_servers`; keep servers on the lazy bridge when tool filtering or authentication is needed.

### Approval Policy
- **Native `agy` tools** (`run_command`, `write_file`, `edit_file`, etc.) escalate every permission request emitted by `agy` through Hermes's approval gate under `default_mode: default` and `plan` — the plugin never auto-approves native tools and only selects one-time `allow_once` / `reject_once` options (cancelling if none are offered). Note that `agy >= 1.5.30` honors saved allow/deny/ask permission rules in your Antigravity `settings.json` before escalating prompts to Hermes, and `default_mode: accept-edits` / `auto` plus Hermes's `/yolo` or `approvals.mode: off` also apply (live per tool call). `default_mode: auto` lets `agy` approve its own native tools directly without ever consulting Hermes's approval gate or command guards, so keep the default `default` mode if you want Hermes to gate native tool approvals.
- **Hermes command guards on shell requests:** Every `execute` permission request is first checked against Hermes's non-bypassable command floor (hardline blocks, the `sudo -S` guard, and your `approvals.deny` rules), so `/yolo` and `approvals.mode: off` can never approve a command Hermes would refuse. A guard error, or a shell request with no readable command while approvals are bypassed, is refused.
- **Grant scopes & visibility:** Native shell/execute approval prompts display the full redacted command and working directory (`cwd`); a request too long to show in full (over 4096 characters) is refused rather than truncated. Grants are scoped per command, arguments, and `cwd` so distinct commands or directories never share a grant key. Edit/write and MCP tools are scoped per-tool.
- **Bridged Hermes MCP tools** auto-approve when `auto_approve_mcp: true`, except tools listed in `ask_tools` (default: `["computer_use", "browser_vault", "manage_catalog", "discord_admin"]`).
- **`extra_mcp_servers`** require approval unless their server name is explicitly added to `auto_approve_servers`.
- **`agy` multiple-choice questions** (`interaction_*` requests) are asked through Hermes's clarify prompt with the option labels as choices and are never answered automatically, not even under `/yolo` or `approvals.mode: off`; a question that looks like it asks for a secret, or one nobody answers, is cancelled.
- **Secret requests are refused (chat-safety guardrail):** Form elicitations and bridged `clarify` prompts requesting secrets, passwords, PINs, OTPs, cookies, API keys, or recovery phrases are automatically refused. This is a chat-safety guardrail, not a Google ToS rule: `clarify` answers and ACP form replies travel through plaintext chat transcripts and model context. Keep secrets in Hermes's encrypted local vault, `.env`, or Hermes Desktop's masked skill-secret overlay instead.

### Environment Overrides
- `HERMES_ANTIGRAVITY_ACP_COMMAND` or `AGY_COMMAND`: override the `agy` executable path.
- `HERMES_ANTIGRAVITY_ACP_ARGS`: extra CLI arguments passed to `agy acp` (shell-split). `--agent` and `--agent=...` are hard-blocked (disallowed due to 4× quota billing and Google Antigravity Terms risk).

---

## Troubleshooting

- **`Antigravity CLI (agy) was not found`:** Ensure `agy` is installed and on `PATH`, or set `plugins.entries.antigravity-acp.settings.binary` / `HERMES_ANTIGRAVITY_ACP_COMMAND` (environment variables such as `%APPDATA%\npm\agy.cmd` and `$HOME/.local/bin/agy` are supported).
- **`Antigravity CLI is installed but not signed in`:** Run `hermes auth add antigravity-acp` (or `agy login`) as the same OS user running Hermes.
- **Session pool full:** Raise `max_concurrent_sessions` if you run many simultaneous chats, or wait for active turns to finish (idle sessions are evicted automatically).
- **Pool diagnostics:** `/usage` includes a compact, count-only pool diagnostics summary (live sessions, active processes, total turns, process starts/restarts, and failure counts by category — zero PIDs, session IDs, prompts, or credentials). Full structured diagnostics (including local `active_pids`) are available programmatically via `diagnostics_summary()`.
- **Auxiliary calls (titles/summaries):** `allow_aux_calls` defaults to `false` (opt-in) so background title and summary tasks fall back to Hermes's configured auxiliary provider. Set `allow_aux_calls: true` (and optionally `aux_model: gemini-4-hydrogen`) only if you want Antigravity to run auxiliary tasks (note that Google AI plan overage credits may apply if enabled on your account).

---

## Development & Testing

Syntax and lint checks:
```bash
python3 -m py_compile *.py
ruff check --select F,E9,RUF006 .
```

Run tests with pytest (using an isolated temporary `HERMES_HOME`):
```bash
pytest
```

## License

MIT — see [LICENSE](LICENSE).
