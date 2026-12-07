# Open Chaos — Design Document

Goal: keep the core small as it is today, and route all extensibility through three open doors:

1. **MCP**: users can attach any MCP server.
2. **Plugins**: written by users or by the model itself.
3. **Providers**: run against any model or endpoint.

## 1. Core (Unchanged)

**The core contains:**
- Session loop.
- Built-in tools: file read/edit, shell command, web, subagent.
- Three approval modes.
- Sandbox.
- Session persistence.
- Context summarization.
- Skills.

**The core knows nothing about any specific plugin.** Plugins must never be able to:
- change the approval mode;
- read API keys;
- disable the sandbox;
- mutate an already-approved command.

These existing security tests remain unchanged.

## 2. Arbitrary MCP Servers

**Already implemented:**
- `stdio` and `http` transports.
- Paste Claude Code or Cursor style JSON config.
- Enable/disable toggles and connection testing.
- Project `.mcp.json` requires trust-by-digest.
- `replace` field to substitute a built-in tool with an MCP tool.

**Planned additions:**

| Item | Design |
|---|---|
| Per-server tool filtering | `"tools": {"allow": [...], "deny": [...]}` in config. Filtered tools are not sent to the model, saving context tokens. |
| Tool kind → approval mode | `"kinds": {"search_docs": "read", "deploy": "exec"}`. Undeclared tools default to `exec` (always gated like shell commands). |
| Server prompts | Each prompt becomes a `/mcp:server:prompt` command. |
| Server resources | `mcp_resource(server, uri)` tool reads resources. Resources are treated as untrusted external content and pass through the taint guard. |
| Returned images | Passed to the model if it supports vision; otherwise replaced with `"[image omitted]"` as today. |
| `notifications/tools/list_changed` | Reloads that server's tool list live without restarting the session. |
| Timeout & restart | Per-server `"timeout"`. If a server crashes mid-session, restart it once automatically before reporting an error. |
| UI | MCP panel lists each server's tools with per-tool switches that write back to `allow`/`deny`. |

## 3. Plugins — Two Tiers

Key decision: Tier 1 **is `create`**—keep the existing ergonomics and extend it.

### Tier 1: `create` (Model-Authored Tools)

**Already implemented:**
- The model writes a Python function and invokes it like a normal tool.
- Inside, `tools.<name>(...)` can call any other tool (built-in, created, plugin, or MCP), enabling multi-step workflows in a single call.
- Runs inside the sandbox and requires approval like a command.
- Saved to `~/.manga-agent/tools/` for reuse across sessions.
- Supports one-shot mode (`keep: false`).

**Planned additions:**

| Item | Design |
|---|---|
| `kind` | `create(..., kind="read")` declares a read-only tool. The harness enforces this: if a `read` tool attempts to invoke a write or exec tool, it is blocked so `read` cannot bypass approval. Defaults to `exec`. |
| `scope` | `user` (default) or `workspace`. Workspace tools live in `.agents/tools/` and can be committed with the repo; opening someone else's workspace requires trust-by-digest, matching `.mcp.json`. |
| Dependencies | Created tools can import one another as modules (already supported). Extra packages can be installed via `run_command` (`pip install`, gated by approval); no separate `requires` field yet. |
| Management | `/tools` lists, inspects, and deletes created tools, mirrored in the UI. |
| Export to MCP | `/tools export <name>` packages a tool as an MCP server for reuse in Claude Code or Cursor. |

**Approval:** running a tool follows its `kind`. Creating or editing a tool does not prompt because execution is sandboxed; workspace tools authored by others require trust first.

### Tier 2: In-Process Plugins (`register(api)`)

**When to use:** hooking into the harness itself rather than only adding a tool:
- lifecycle hooks;
- `/` slash commands;
- system prompt extensions;
- custom model providers;
- custom agent loops.

**Location & trust:**
- Located in `~/.manga-agent/plugins/` or `.agents/plugins/`.
- Executes only after explicit trust-by-digest.

**API change:** plugins no longer receive the raw `session`; they receive a stable `api` object with `api.version = 1`:

```python
def register(api):
    api.tool(spec, handler, kind="read")          # handler(ctx, args) -> str
    api.command("name", "description", handler)   # /name
    api.on("pre_tool", fn)    # block by returning a reason string
    api.on("post_tool", fn)   # append text to tool output
    api.on("session_start" | "turn_end" | "before_model" | "after_model", fn)
    api.prompt(fn)                                # append section to system prompt
    api.provider("protocol_name", adapter)        # see section 4
    api.loop("name", fn)
    api.config     # "plugins": {"<name>": {...}} entry in profile.json
    api.state      # plugin-private JSON store
    api.log(msg)
```

**Handler `ctx`:** `ctx` is a stable API surface, not a sandbox (in-process code can reach the process; the real security boundary is trust-by-digest). `ctx` exposes only clean capabilities:
- workspace root;
- `ctx.call(tool, args)`: invoke any tool through normal approval and hooks;
- `ctx.run(cmd)`: run a command through the sandbox and approval;
- `ctx.read(path)`;
- `ctx.ask_user(q)`;
- `ctx.emit(kind, data)`;
- custom loop primitives: `ctx.turn()`, `ctx.run_calls(calls)`, `ctx.append(msg)`, `ctx.default_loop(n)`.

`ctx` does not expose API keys, `mode`, or `registry`.

**Model-authored Tier 2 plugins:**
- **Authored via `plugin_write`**, separated from `create` so the two privilege levels never blur.
- **Always prompts for approval** in every mode, including auto-approve.
- **Approval card clearly warns** that the code runs with harness privileges.
- **Once approved:** digest is recorded and the plugin hot-reloads (`/plugins reload`).

**Load errors:** the harness returns the traceback to the model.

## 4. Any Model

**Already implemented:**
- OpenAI-compatible protocol (covers Ollama, LM Studio, vLLM, llama.cpp, OpenRouter, DeepSeek, Groq, etc.).
- Gemini protocol.
- Automatic fallback to text tool calls when a model lacks native tool calling.
- Multiple keys and fallback models.

**Planned additions:**

| Item | Design |
|---|---|
| Single protocol | Standardize on OpenAI-style chat completions since nearly every model/server supports it (OpenAI, Gemini, Claude compatibility layer, Ollama, LM Studio, vLLM, OpenRouter, DeepSeek, etc.) instead of maintaining per-vendor adapters. |
| Path auto-discovery | Accept any pasted URL (bare host, `/v1`, or full endpoint). On HTTP 404, probe `{base}/chat/completions`, `/v1/chat/completions`, `/api/v1/...`, `/openai/v1/...`, `/v1beta/openai/...` in sequence and cache the working path (works even for servers without `/models`). |
| Custom protocol escape hatch | `api.provider(name, adapter)` in plugins, where `adapter(ctx, request) -> {"text", "calls", "usage"}` and `request` contains `model`, `messages`, `tools`, `api_key`, `api_base`. Activated by matching provider ID or `"adapters": {"<provider id>": "<name>"}` in `profile.json`. |
| Model capability table | `profile.json` → `models."<model regex>"` declares `tools` (`native`/`text`), `vision`, `context_window`, `max_output`, `direct_tools` alongside existing `request` and `prompt_extra`. Missing entries are inferred and self-corrected on the first error. |
| Tool exposure to models | Compact default toolset (`read`, `edit`, `run`, `create`); MCP and plugin tools are invoked via `create` code (discovered with `tools._search`). Models strong at tool calling but weak at coding can set `direct_tools: true` to receive MCP/plugin tools directly. |
| Vendor-neutral prompt | System prompt makes no vendor assumptions; model-specific guidance lives in `models.<id>.prompt` or a plugin. |

## 5. Implementation Order

Each step ships with tests, 4 sanity scripts, and UI screenshots before moving on:

1. **Plugin API v1:**
   - Replace raw `session` with `api`/`ctx`.
   - Add the 4 new lifecycle events.
   - Add `api.config` and `api.state`.
   - Security tests verifying plugins cannot reach keys, `mode`, or `registry`.
2. **Extend `create`:** enforced `kind`, workspace `scope` with trust, `/tools` command, MCP export.
3. **MCP additions:** tool filtering, kinds, prompts, resources, image returns, `list_changed`, auto-restart, per-tool UI switches.
4. **Providers:**
   - Chat path probing on 404 with caching.
   - `api.provider`.
   - Capability table and `direct_tools`.
5. **Model-authored Tier 2:** `plugin_write`, mandatory approval, hot reload.
6. **Extensions UI:** unified panel for MCP servers, created tools, and plugins showing status, trust, toggles, and errors.

## 6. Decisions Locked In

1. Tier 1 is `create`, extended per section 3.
2. **Approvals:**
   - `create`: no prompt when creating or editing a tool.
   - `plugin_write`: always prompts, since in-process plugins run with harness privileges.
3. Migrate cleanly to the new API without keeping a legacy compatibility shim.
4. Standardize on OpenAI-style chat completions with path probing; non-standard protocols go through plugins.
