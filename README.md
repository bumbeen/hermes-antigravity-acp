# Hermes Antigravity ACP

Standalone **Hermes Agent v1.0.0** `kind: model-provider` plugin that drives the official, unmodified Google Antigravity CLI (`agy acp`) over persistent stateful **Agent Client Protocol (ACP)** sessions.

Works across **Hermes Desktop**, **Ink TUI**, **CLI**, **Discord**, **Telegram**, **Slack**, **WhatsApp**, and **Memory Providers** (built-in memory + external providers like Honcho, Mem0, and Hindsight) with **zero core Hermes patches**.

---

## Google Antigravity ToS Safety

This plugin is designed to stay strictly within Google Antigravity's intended usage model:

- **Unmodified official CLI only:** Launches `agy acp` as a normal local subprocess using your existing OS user login (`agy login`).
- **True persistent stateful ACP sessions:** Follows the standard `initialize` → `session/new` → `session/prompt` (and `session/resume`) lifecycle. Never fakes a stateless completions proxy or scrapes `<tool_call>` tags.
- **No credential extraction or proxying:** Never reads, exports, relays, or intercepts Antigravity OAuth tokens, cookies, or refresh credentials. Strips unrelated API keys (`GEMINI_*`, `GOOGLE_*`, `OPENAI_*`, `ANTHROPIC_*`, etc.) from the spawned `agy` environment.
- **Human-in-the-loop approval for native tools:** Under `default_mode: default` (the default) and `plan`, native `agy` tools (`run_command`, `write_file`, `edit_file`, etc.) **never** auto-approve; every native permission request escalates through Hermes's own interactive approval gate (`approval.gate.request_tool_approval`). Setting `default_mode: accept-edits` or `default_mode: auto` instructs `agy` itself to auto-approve edits or all native tools internally. Form elicitations requesting secrets/passwords/OTPs are automatically declined.

---

## Prerequisites

1. **Hermes Agent >= 1.0.0**
2. **Google Antigravity CLI (`agy`)** installed and signed in:
   ```bash
   agy --version
   agy login
   ```

---

## Installation

Install directly from a local checkout or Git URL using the stock Hermes plugin manager:

```bash
hermes plugins install --enable /path/to/hermes-antigravity-acp
# or from a git repository:
hermes plugins install --enable https://github.com/bumbeen/hermes-antigravity-acp
```

Or drop/symlink the repository into `~/.hermes/plugins/model-providers/antigravity-acp`.

---

## Selecting Antigravity ACP

### Hermes Desktop
1. Open **Settings → Models** (or the in-chat **Model Picker**).
2. Choose **Antigravity ACP** and select one of your account's discovered models (for example `gemini-4-neon`, `gemini-4-hydrogen`, `claude-opus-5-5`, or `claude-sonnet-5-5`).
3. Optional: adjust reasoning effort (`low`, `medium`, `high`, `xhigh`).

### Hermes CLI / TUI
```bash
hermes model
```
Pick **Antigravity ACP** from the provider list. Hermes checks `agy` availability and login status via a zero-inference handshake, lists your account's live models, and saves your selection.

You can also use short model aliases in `/model`:
- `neon` → `gemini-4-neon`
- `hydrogen` → `gemini-4-hydrogen`
- `carbon` → `gemini-4-carbon`
- `opus` → `claude-opus-5-5`
- `sonnet` → `claude-sonnet-5-5`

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
        default_thinking: ""
        # ACP permission mode: "default", "accept-edits", "auto", "plan"
        # ("default"/"plan" enforce Hermes human-in-the-loop approval;
        # "accept-edits"/"auto" auto-approve native edits/tools inside `agy`)
        default_mode: "default"
        # Optional `--gemini-dir` passed to `agy acp` (empty = ~/.gemini)
        gemini_dir: ""
        # Keep false (recommended) so Hermes owns instructions & bridged tools cleanly
        include_default_customizations: false
        # Fallback CWD when no session workspace is set
        workspace_dir: ""

        # Hermes tools exposed to `agy` over the local loopback MCP bridge
        # Leave empty for the curated default set (memory, session_search,
        # skills, cron, browser, media, web). Native shell/file/subagent tools
        # are never bridged.
        hermes_tools: []

        # Direct ACP MCP servers passed straight to `agy acp` (names from
        # Hermes `mcp_servers` or inline {name, command/url} dicts).
        extra_mcp_servers: []

        # Lazy-bridged Hermes MCP servers exposed via 2 compact tools
        # (`mcp_list` + `mcp_call`) — ideal for OAuth servers or staying under
        # `agy`'s 127-tool limit.
        bridged_mcp_servers: []

        # Approval policy
        auto_approve_mcp: true
        auto_approve_servers: []
        ask_tools: ["computer_use", "browser_vault"]

        # Pool & timeout controls
        max_concurrent_sessions: 4
        session_idle_ttl_seconds: 1800
        turn_inactivity_timeout_seconds: 1800

        # Auxiliary calls (session titles, compression summaries, etc.)
        aux_model: ""
        allow_aux_calls: true

        # Cross-restart session resume (opaque session IDs under <hermes_home>/cache/)
        persist_sessions: true
```

### Memory Providers
Built-in Hermes `memory` (both `memory` and `user` targets), `session_search`, and active external **Memory Providers** (e.g., Honcho, Mem0, Hindsight) are discovered dynamically per turn and bridged automatically through the local loopback MCP server. Writes to built-in `memory` mirror to active external memory providers identically to stock Hermes.

### `extra_mcp_servers` vs `bridged_mcp_servers` (`agy`'s 127-Tool Cap)
Antigravity CLI enforces a **127-tool cap** across all attached MCP servers:
- Use **`extra_mcp_servers`** for small local stdio or unauthenticated HTTP MCP servers you want attached directly to `agy acp`. Note that Hermes `tools.include` / `tools.exclude` filters do not apply to directly attached `extra_mcp_servers`; use `bridged_mcp_servers` when tool filtering is needed.
- Use **`bridged_mcp_servers`** for large MCP servers, OAuth-authenticated Hermes `mcp_servers` entries, or servers requiring `tools.include` / `tools.exclude` filtering. All listed servers share just **2 compact bridge tools** (`mcp_list` and `mcp_call`), keeping tool counts well below 127 while reusing Hermes's existing MCP connections and OAuth sessions.

### Approval Policy
- **Native `agy` tools** (`run_command`, `write_file`, `edit_file`, etc.) prompt via Hermes's approval gate under `default_mode: default` and `plan` — the plugin never auto-approves native tools. Hermes `/yolo` and `approvals.mode: off` work live per-tool-call through Hermes's own approval gate (so turning `/yolo` off takes effect immediately, even mid-turn). Setting `default_mode: accept-edits` or `default_mode: auto` enables `agy`'s own internal auto-approval for native edits or all native tools.
- **Grant scopes:** Native shell/execute commands (`kind == "execute"`) are scoped per-command (keyed by raw title and input), while edit/write and MCP tools are scoped per-tool.
- **Bridged Hermes MCP tools** auto-approve when `auto_approve_mcp: true`, except tools listed in `ask_tools` (default: `["computer_use", "browser_vault"]`).
- **`extra_mcp_servers`** require approval unless their server name is explicitly added to `auto_approve_servers`.

### Environment Overrides
- `HERMES_ANTIGRAVITY_ACP_COMMAND` or `AGY_COMMAND`: override the `agy` executable path.
- `HERMES_ANTIGRAVITY_ACP_ARGS`: extra CLI arguments passed to `agy acp` (shell-split).

---

## Troubleshooting

- **`Antigravity CLI (agy) was not found`:** Ensure `agy` is installed and on `PATH`, or set `plugins.entries.antigravity-acp.settings.binary` / `HERMES_ANTIGRAVITY_ACP_COMMAND`.
- **`Antigravity CLI is installed but not signed in`:** Run `agy login` as the same OS user running Hermes.
- **Session pool full:** Raise `max_concurrent_sessions` if you run many simultaneous chats, or wait for active turns to finish (idle sessions are evicted automatically).
- **Auxiliary calls (titles/summaries) failing or unwanted:** Set `aux_model` to a fast model (such as `gemini-4-hydrogen`) or set `allow_aux_calls: false` so Hermes falls back to another configured auxiliary provider.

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
