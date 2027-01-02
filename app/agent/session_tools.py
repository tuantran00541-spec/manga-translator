from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


from app.agent import (
    agents,
    create_contract,
    chaincheck,
    gitguard,
    models,
    process,
    registry,
    repl,
    skills,
)
from app.agent.session_config import *  # noqa: F401, F403
from app.agent.session_config import _as_function, _signature
from app.agent.tools import KIND, SPECS, ToolError, Workspace


def _ses(name: str):
    return getattr(sys.modules["app.agent.session"], name)


PINNED_CREATED_TOOLS = ("readf", "grep_src", "grep_any", "lsdir", "fts_scan")
MAX_SAVED_TOOLS = 25
_SHIMS_LOCK = threading.Lock()


class AgentToolsMixin:
    """Tool specification, approval, created tools, and chain setup for AgentSession."""

    def specs(self, listed: list[dict] | None = None) -> list[dict]:
        sees = models.sees_images(self.provider.id, self.model, self.quirks["vision"] if isinstance(self.quirks.get("vision"), bool) else self.profile["vision"])
        # Translator Mode is app-only: a profile replace (e.g. view_image ->
        # an MCP shell tool) must not swap a non-app tool into the specs.
        swap = {} if (not self.depth and getattr(self, "translator_mode", False)) else self.replaced
        tools = self._root().mcp_tools
        rows = []
        for row in self._all_specs() if listed is None else listed:
            if row["name"] in swap.values():
                continue
            if row["name"] in swap:
                server, tool = tools[swap[row["name"]]]
                row = {"name": row["name"], "description": f"[MCP {server}] {tool.get('description') or tool['name']}"[:1024],
                       "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}}}
            if self._enabled(row["name"]) and (sees or row["name"] != "view_image"):
                rows.append(row)
        return rows

    def _all_specs(self) -> list[dict]:
        every = {s["name"] for s in SPECS} | {"skill"}
        if self.depth:
            allowed = self.agent.allowed(every) if self.agent else agents.READ_TOOLS
            rows = [s for s in SPECS if s["name"] in allowed]
            return rows + ([SESSION_SPECS["skill"]] if self.skills and "skill" in allowed else [])
        if getattr(self, "translator_mode", False):
            # Built-in app tools only: keyed on the names app_bridge itself
            # registered, so a plugin registering an app_* name (or a plugin
            # file named app.py, whose group is "app") cannot ride in.
            app_rows = [t.spec for t in self.registry.tools.values()
                        if t.spec["name"] in self.registry.app_tools]
            extras = [s for s in SPECS if s["name"] == "view_image"] + [SESSION_SPECS["ask_user"]]
            return app_rows + extras
        return self._lean_specs()

    def _lean_specs(self) -> list[dict]:
        mode = getattr(self, "access_mode", "full_access")
        by_name = {s["name"]: s for s in SPECS}
        if mode == "read_only":
            rows = [by_name[n] for n in ("read", "browser", "view_image") if n in by_name]
            rows += [SESSION_SPECS[n] for n in ("todo_write", "findings_append", "ask_user", "goal_done") if n in SESSION_SPECS]
            return rows
        if mode == "workspace_write":
            rows = [by_name[n] for n in ("read", "write", "browser", "run_command", "view_image") if n in by_name]
            rows += [SESSION_SPECS[n] for n in ("job_output", "job_input", "job_stop", "todo_write", "findings_append", "ask_user", "goal_done") if n in SESSION_SPECS]
            return rows
        rows = [SESSION_SPECS["create"], SESSION_SPECS["branch"], SESSION_SPECS["adopt"]]
        for extra_name in ("read", "write", "browser", "run_command", "view_image"):
            if extra_name in by_name:
                rows.append(by_name[extra_name])
        # Cap created-tool specs: hundreds of one-off tools otherwise ride in
        # every request (~15-20k tokens) and drown the model's choice. The
        # rest stay reachable via tools.find_tools/describe inside create.
        # Deterministic order: ranking by used/fresh/mtime reshuffled the
        # tool-schema head of the prompt after almost every step and
        # dropped provider prefix cache. Pinned tools keep a fixed order,
        # the rest sort by name; anything past the cap stays reachable via
        # find_tools/describe and callable by name.
        pinned = ["readf", "grep_src", "grep_any", "lsdir", "fts_scan"]
        ranked = sorted((t for t in self.created.values() if t.get("scope") != "session"),
                        key=lambda t: (pinned.index(t["name"]) if t["name"] in pinned else len(pinned), t["name"]))
        rows += [{k: tool[k] for k in ("name", "description", "parameters")} for tool in ranked[:30]]
        if self.quirks.get("direct_tools"):
            rows += [t.spec for t in sorted(self.registry.tools.values(), key=lambda t: t.spec["name"])]
            rows += [{"name": name, "description": f"[MCP {server}] {tool.get('description') or tool['name']}"[:1024],
                      "parameters": tool.get("inputSchema") or OBJ}
                     for name, (server, tool) in sorted(self._root().mcp_tools.items())]
        # Always listed, even with no job/goal yet: appearing mid-session
        # would rewrite the frozen header and break prefix cache.
        rows += [SESSION_SPECS["job_output"], SESSION_SPECS["job_input"], SESSION_SPECS["job_stop"],
                 SESSION_SPECS["goal_done"]]
        return rows

    def library_specs(self) -> list[dict]:
        listing = agents.catalog(self.agents)
        task, spawn, fan = (({**SESSION_SPECS[n], "description": SESSION_SPECS[n]["description"].format(
            agents=listing if n == "task" else "the same as for task.")}) for n in ("task", "spawn_agent", "fan_out"))
        rows = list(SPECS)
        if self.skills:
            rows.append(SESSION_SPECS["skill"])
        rows += [SESSION_SPECS["job_output"], SESSION_SPECS["job_input"], SESSION_SPECS["job_stop"], SESSION_SPECS["checkpoint"]]
        rows += [SESSION_SPECS["todo_write"], SESSION_SPECS["ask_user"], SESSION_SPECS["findings_append"],
                 SESSION_SPECS["memory"], SESSION_SPECS["plugin_write"], task, spawn, fan, SESSION_SPECS["wait_agent"], SESSION_SPECS["send_input"], SESSION_SPECS["close_agent"]]
        rows += [t.spec for t in self.registry.tools.values()]
        if self.goal or self.profile["notes_context"]:
            rows += [SESSION_SPECS["context_notes"], SESSION_SPECS["new_context"]]
        rows += [{"name": name, "description": f"[MCP {server}] {tool.get('description') or tool['name']}"[:1024],
                  "parameters": tool.get("inputSchema") or OBJ} for name, (server, tool) in self.mcp_tools.items()]
        if any("resources" in getattr(s, "capabilities", {}) for s in self._root().mcp_servers.values()):
            rows.append(SESSION_SPECS["mcp_resource"])
        return rows

    def _user_messages(self) -> list[str]:
        root = self._root()
        return [h["content"] for h in root.history if h["role"] == "user" and not h["content"].startswith(("[", "<"))]

    def _receipts(self) -> str:
        calls = {c["id"]: c for e in self.events if e["type"] == "assistant" for c in e.get("calls") or []}
        rows = []
        for e in self.events:
            stamp = time.strftime("%H:%M:%S", time.localtime(e["time"]))
            if e["type"] == "tool":
                call = calls.get(e["id"], {"args": {}})
                args, kind = call.get("args") or {}, KIND.get(e["name"])
                if e["name"] == "run_command":
                    first = str(e["output"]).rsplit("[", 1)[-1].rstrip("]\n")
                    rows.append(f"{stamp} chạy   {str(args.get('command', ''))[:100]}  [{first}]")
                elif kind == "edit":
                    paths = ", ".join(self.workspace.rel(p) for p in self.workspace.targets(e["name"], args)) or "?"
                    rows.append(f"{stamp} sửa    {paths}" + ("" if e["ok"] else "  [lỗi]"))
                elif kind == "net" or e["name"].startswith("mcp__"):
                    rows.append(f"{stamp} mạng   {e['name']} {str(args.get('url') or args.get('query') or '')[:80]}")
            elif e["type"] == "approval":
                rows.append(f"{stamp} duyệt  {e['call']['name']}")
        return "\n".join(rows[-200:]) or "Chưa có file nào được sửa, lệnh nào được chạy."

    def _wait_for_decision(self, call: dict) -> dict:
        if self.parent is not None:
            return self.parent._wait_for_decision({**call, "agent": self.nick or (self.agent.name if self.agent else "")})
        key = self._decision_key(call)
        with self._approval_lock:
            with self._lock:
                previous_status, previous_pending = self.status, self.pending
                self.pending, self.status = call, "waiting"
                self._decisions[key] = None
            self.emit("approval", call=call)
            asked = time.time()
            with self._lock:
                while self._decisions.get(key) is None and not self._stop:
                    self._lock.wait(timeout=1.0)
                self.asked_s += time.time() - asked
                decision = self._decisions.pop(key, None) or {"decision": "deny", "note": "stopped"}
                self.pending, self.status = previous_pending, previous_status
            return decision

    def _user_home(self) -> Path:
        return self.home if self.home is not None else Path.home()

    def _tools_folder(self, scope: str = "user") -> Path:
        if scope == "workspace":
            return self.workspace.root / ".agents" / "tools"
        return self._user_home() / ".manga-agent" / "tools"

    def _user_tool_trusted(self, path: Path, data: bytes) -> bool:
        return self.trust.trusted(self._user_home(), f"tool-user:{path.name}", hashlib.sha256(data).hexdigest())

    def _trust_user_tool(self, path: Path, data: bytes) -> None:
        self.trust.allow(self._user_home(), f"tool-user:{path.name}", hashlib.sha256(data).hexdigest())

    def _workspace_tools_digest(self) -> str:
        h = hashlib.sha256()
        for path in sorted(self._tools_folder("workspace").glob("*.json")):
            try:
                h.update(path.name.encode() + b"\0" + path.read_bytes())
            except OSError:
                continue
        return h.hexdigest()

    def _load_created(self) -> dict[str, dict]:
        found = {}
        self.untrusted_tools: list[str] = []
        trusted = self.trust.trusted(self.workspace.root, "tools", self._workspace_tools_digest())
        for scope in ("user", "workspace"):
            for path in sorted(self._tools_folder(scope).glob("*.json")):
                try:
                    raw_bytes = path.read_bytes()
                    tool = json.loads(raw_bytes.decode("utf-8"))
                except (OSError, ValueError):
                    continue
                if not (isinstance(tool, dict) and CREATED_NAME.fullmatch(str(tool.get("name"))) and tool.get("name") not in BUILTIN_NAMES and isinstance(tool.get("code"), str)):
                    continue
                if scope == "workspace" and not trusted:
                    self.untrusted_tools.append(tool["name"])
                    continue
                if scope == "user" and not self._user_tool_trusted(path, raw_bytes):
                    self.untrusted_tools.append(tool["name"])
                    continue
                tool["scope"], tool["kind"] = scope, "read" if tool.get("kind") == "read" else "exec"
                tool["language"] = tool.get("language") if tool.get("language") in create_contract.LANGUAGES else "python"
                try:
                    tool["_mtime"] = path.stat().st_mtime
                except OSError:
                    tool["_mtime"] = 0
                found[tool["name"]] = tool
        return found

    def trust_tools(self) -> None:
        self.trust.allow(self.workspace.root, "tools", self._workspace_tools_digest())
        for path in sorted(self._tools_folder("user").glob("*.json")):
            try:
                self._trust_user_tool(path, path.read_bytes())
            except OSError:
                continue
        self._root().created.update(self._load_created())

    def trust_instructions(self) -> None:
        from app.agent import context as _ctx
        self.trust.allow(self.workspace.root, "instructions", _ctx.workspace_instructions_digest(self.workspace.root))
        self._pinned = None
        self._frozen_header = None

    def _create(self, args: dict) -> str:
        args, notes = create_contract.normalise_create(args if isinstance(args, dict) else {})
        asked = str(args.get("name") or "").strip()
        name = create_contract.normalise_name(asked, str(args.get("code") or ""))
        if name and not asked:
            notes.append(f"name taken from the function: {name}")
        if not CREATED_NAME.fullmatch(name):
            raise ToolError("create needs a lower_case name (letters, digits, _, starting with a letter), "
                            "e.g. create(name='check', code='def check(): return 1', keep=false)"
                            + create_contract.fix_hint(name or "check", "python"))
        created = self._root().created
        if name in BUILTIN_NAMES or name in self.registry.tools or name in self._root().mcp_tools:
            raise ToolError(f"{name} is reserved; pick another name, e.g. {name}_tool, and keep that name for every retry")
        old = created.get(name)
        scope = args.get("scope") if args.get("scope") in ("user", "workspace", "session") else (old or {}).get("scope", "user")
        path = None if scope == "session" else self._tools_folder(scope) / f"{name}.json"
        code = re.sub(r"\A\s*```[\w+-]*[ \t]*\n(.*?)\n?```\s*\Z", r"\1", str(args.get("code") or ""), flags=re.S)
        if not code.strip():
            if name not in created:
                raise ToolError(f"No created tool {name} to delete; pass code to create it: "
                                f"create(name={name!r}, code='def {name}(): return 1', keep=false)")
            gone = created.pop(name)
            if gone.get("scope") != "session":
                (self._tools_folder(gone.get("scope", "user")) / f"{name}.json").unlink(missing_ok=True)
            if gone.get("scope") == "workspace":
                self.trust.allow(self.workspace.root, "tools", self._workspace_tools_digest())
            return f"Deleted tool {name}."
        language = args.get("language") or (old or {}).get("language", "python")
        if language not in create_contract.LANGUAGES:
            raise ToolError(f"language {language!r} is not in the standard create contract; use one of "
                            f"{', '.join(create_contract.LANGUAGES)} (any other language can run inside shell/python)"
                            + create_contract.fix_hint(name, "python"))
        if language == "python":
            code = _as_function(name, code)
        problem = create_contract.syntax_problem(name, language, code)
        if problem:
            raise ToolError(problem + create_contract.fix_hint(
                name, language, "Send the full corrected code under the same name."))
        if language == "python":
            signature, doc, inferred = _signature(name, code)
        else:
            signature, doc, inferred = f"{name}(args)", "", {"type": "object", "properties": {}}
        params = args.get("parameters") if isinstance(args.get("parameters"), dict) and args["parameters"].get("properties") else inferred
        params = {"type": "object", "properties": {}, **params}
        about = str(args.get("description") or doc or (old or {}).get("about", (old or {}).get("description")) or "").strip()
        kind = args.get("kind") if args.get("kind") in ("read", "exec") else (old or {}).get("kind", "exec")
        raw_timeout = args.get("timeout_s") or (old or {}).get("timeout_s")
        try:
            timeout_s = max(1, min(300, int(raw_timeout))) if raw_timeout else None
        except (TypeError, ValueError):
            timeout_s = None
            notes.append("timeout_s was not a number; using the default")
        tool = {"name": name, "description": (f"{signature}: {about}" if about and signature not in about else about or signature)[:1024],
                "about": about, "parameters": params, "code": code, "kind": kind,
                "language": language, "contract": create_contract.CONTRACT,
                **({"timeout_s": timeout_s} if timeout_s else {})}
        if isinstance(args.get("returns"), dict):
            tool["returns"] = args["returns"]
        elif (old or {}).get("returns"):
            tool["returns"] = old["returns"]
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload_bytes = json.dumps(tool, ensure_ascii=False, indent=1).encode("utf-8")
            path.write_bytes(payload_bytes)
        if old and old.get("scope", "user") not in (scope, "session"):
            (self._tools_folder(old.get("scope", "user")) / f"{name}.json").unlink(missing_ok=True)
        if "workspace" in (scope, (old or {}).get("scope")) and not self.tainted:
            self.trust.allow(self.workspace.root, "tools", self._workspace_tools_digest())
        if scope == "user" and path is not None and not self.tainted:
            self._trust_user_tool(path, payload_bytes)
        created[name] = {**tool, "scope": scope, "_mtime": time.time()}
        if scope != "session":
            self._evict_overflow_tools(keep_name=name)
        root = self._root()
        root._fresh_created = (getattr(root, "_fresh_created", set()) | {name})
        takes = ", ".join(params["properties"]) or "no arguments"
        where = ("in memory for this session" if scope == "session"
                 else "with this project" if scope == "workspace" else "for later sessions")
        bent = f" [create: {'; '.join(notes)}]" if notes else ""
        return (f"{'Updated' if old else 'Created'} tool {tool['description'].rstrip('.')} [{language}, {create_contract.CONTRACT}]. "
                f"Call via tools.{name}(...) ({takes}); kept {where}."
                + (f" The name {asked!r} was not valid, so it is {name}." if asked and asked != name else "") + bent)

    def _evict_overflow_tools(self, *, keep_name: str = "") -> int:
        """Keep saved created tools bounded at MAX_SAVED_TOOLS by evicting oldest non-pinned tools."""
        created = self._root().created
        if len(created) <= MAX_SAVED_TOOLS:
            return 0
        pinned = set(PINNED_CREATED_TOOLS) | ({keep_name} if keep_name else set())
        candidates = sorted(
            (t for n, t in created.items() if n not in pinned),
            key=lambda t: float(t.get("_mtime") or 0),
        )
        evicted = 0
        for t in candidates:
            if len(created) <= MAX_SAVED_TOOLS:
                break
            victim = t["name"]
            gone = created.pop(victim, None)
            if gone:
                (self._tools_folder(gone.get("scope", "user")) / f"{victim}.json").unlink(missing_ok=True)
                evicted += 1
        return evicted

    def _looks_only(self, name: str) -> bool:
        plugin = self.registry.tools.get(name)
        if plugin is not None:
            return plugin.kind == "read"
        if name in self._root().mcp_tools:
            return self._role(name) == "read"
        return name in LOOK_ONLY or KIND.get(name) == "read" or name in ("skill", "_search", "_describe", "_source", "_intent", "_chain", "_long")

    def _run_created(self, call: dict) -> str:
        tool = self._root().created[call["name"]]
        args = call["args"] if isinstance(call["args"], dict) else {}
        language = tool.get("language") or "python"
        bad = create_contract.validate_args(tool["name"], tool.get("parameters"), args)
        if bad:
            raise ToolError(create_contract.call_hint(tool["name"], tool.get("parameters"), bad))
        problems = chaincheck.check(self._with_callees(tool["code"]), self._chain_arguments()) if language == "python" else []
        if problems:
            raise ToolError("The chain was not run, because its code calls tools that cannot work:\n" + "\n".join(problems[:10])
                            + create_contract.fix_hint(tool["name"], language,
                                                       "Correct the tools.<name>(...) call shown above; tools.describe(name) shows its exact arguments."))
        looks = tool.get("kind") == "read"
        state = self._outputs_dir() / "state"
        state.mkdir(parents=True, exist_ok=True)
        with _SHIMS_LOCK:
            self._write_library(state)
        run_id = uuid.uuid4().hex[:12]
        rpc = state / "rpc" / run_id
        rpc.mkdir(parents=True)
        where = str(state)
        prelude = (f"import builtins as _b, os as _os, sys as _sys\n_os.environ['AGENT_STATE'] = {where!r}\n_sys.path.insert(0, _os.path.join({where!r}, 'lib'))\n"
                   f"_os.environ['AGENT_RPC'] = _os.path.join({where!r}, 'rpc', {run_id!r})\nfrom agent_tools import tools\n"
                   "memo = _b.memo = getattr(_b, 'memo', {})\n")
        if language == "python":
            script = prelude + f"args = __import__('json').loads({json.dumps(json.dumps(args, ensure_ascii=False, default=str))})\n" + tool["code"] + CREATED_CALL.format(args=json.dumps(args, ensure_ascii=False, default=str), name=tool["name"])
            self._write_private(rpc / "main.py", script)
            target = str(rpc / "main.py")
            command = (subprocess.list2cmdline([sys.executable, target]) if os.name == "nt" else f"{shlex.quote(sys.executable)} {shlex.quote(target)}")
        else:
            agent_tool = str(state / "bin" / ("agent-tool.cmd" if os.name == "nt" else "agent-tool"))
            filename, script = create_contract.frame(tool["name"], language, tool["code"], args, agent_tool)
            self._write_private(rpc / filename, script)
            target = str(rpc / filename)
            if os.name == "nt":
                env = (f'set "AGENT_STATE={where}" && set "AGENT_RPC={rpc}" && '
                       f'set "PATH=%PATH%;{state / "bin"}" && ')
                if language == "rust":
                    binary = str(rpc / (tool["name"] + ".exe"))
                    exe = create_contract.find_exe("rust") or "rustc"
                    command = (env + subprocess.list2cmdline([exe, "--edition=2021", "-C", "opt-level=0", target, "-o", binary])
                               + " && " + subprocess.list2cmdline([binary]))
                elif language == "powershell":
                    exe = create_contract.find_exe("powershell") or "pwsh"
                    command = env + subprocess.list2cmdline([exe, "-NoProfile", "-File", target])
                else:
                    exe = create_contract.find_exe(language) or ("node" if language == "javascript" else "bash")
                    command = env + subprocess.list2cmdline([exe, target])
            else:
                env = (f"AGENT_STATE={shlex.quote(where)} AGENT_RPC={shlex.quote(str(rpc))} "
                       f"PATH=$PATH:{shlex.quote(str(state / 'bin'))} ")
                if language == "rust":
                    binary = str(rpc / tool["name"])
                    command = (f"{env}rustc --edition=2021 -C opt-level=0 {shlex.quote(target)} "
                               f"-o {shlex.quote(binary)} && {shlex.quote(binary)}")
                elif language == "powershell":
                    command = f"{env}pwsh -NoProfile -File {shlex.quote(target)}"
                else:
                    exe = create_contract.find_exe(language) or ("node" if language == "javascript" else "bash")
                    command = env + f"{shlex.quote(exe)} {shlex.quote(target)}"
        self._intent()
        if not self._watch.ready or self._watch_request != self._request_no:
            self._watch.refresh()
            self._watch_request = self._request_no
        guard = gitguard.snapshot(self.workspace.root)
        top = not str(call.get("id", "")).startswith(("chain-", "script-", "mcp-", "plugin-"))
        if top:
            self._auto_mark(f"before-{tool['name']}")
        if "_kernel_lock" not in self.__dict__:
            self._kernel_lock = threading.Lock()
        with self._kernel_lock:
            restarted = False
            busy = self._repl is not None and self._repl.current is not None and self._repl.current.code is None
            if self._repl is not None and self._repl.state != state and not busy:
                self._repl.close()
                self._repl = None
                restarted = True
            if self._repl is None and language == "python":
                self._repl = repl.Kernel(state)
            job = None if language != "python" or self._repl is None or self._repl.state != state else self._repl.start(
                run_id, target, self.workspace.root, where
            )
            note = job.note if job is not None else "[ran in a fresh process because another tool call was still running, so memo started empty]\n"
            if restarted:
                note = "[the tool process restarted, so memo was cleared]\n" + note
            if job is None:
                job = process.Job(command, self.workspace.root)
                job.close_input()
        server = threading.Thread(target=self._serve_chain, args=(rpc, job, None, looks), name=f"agent-chain-{self.id}", daemon=True)
        server.start()
        output = self._await_job(job, int(tool.get("timeout_s") or _ses("CREATED_TIMEOUT")), guard)
        if job.code is not None:
            server.join(2)
        changed = self._record_changes()
        if top and re.search(r"^PASS\b", output, re.M):
            self._auto_mark(f"pass-{tool['name']}")
        check = f"\n{INTENT_CHECK}" if not self.depth and self.profile["intent"] and self._intent(write=False) else ""
        hint = ""
        if job.code not in (None, 0) or "[exit code " in output and "[exit code 0]" not in output:
            hint = create_contract.fix_hint(tool["name"], language,
                                            "The traceback/error above names the failing line; change only that, keep the same name and arguments.")
        return note + output + hint + (f"\n[changed: {', '.join(changed[:30])}{' …' if len(changed) > 30 else ''}]" if changed else "") + check

    @staticmethod
    def _write_if_changed(target: Path, content: str, *, mode: int | None = None) -> None:
        try:
            if target.is_file() and target.read_text(encoding="utf-8") == content:
                return
        except OSError:
            pass
        part = target.with_name(f"{target.stem}.{uuid.uuid4().hex[:8]}.part")
        try:
            part.write_text(content, encoding="utf-8")
            if mode is not None and os.name != "nt":
                part.chmod(mode)
            for attempt in range(10):
                try:
                    part.replace(target)
                    return
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        finally:
            part.unlink(missing_ok=True)

    def _write_library(self, state: Path) -> None:
        lib = state / "lib"
        lib.mkdir(parents=True, exist_ok=True)
        sources = {n: t["code"] for n, t in self._root().created.items() if (t.get("language") or "python") == "python"}
        remote = self._chain_targets() | {n for n, t in self._root().created.items() if (t.get("language") or "python") != "python"}
        lib_text = TOOLS_LIBRARY.format(sources=json.dumps(sources, ensure_ascii=False),
                                        remote=json.dumps(sorted(remote)))
        self._write_if_changed(lib / "agent_tools.py", lib_text)
        bin_dir = state / "bin"
        bin_dir.mkdir(exist_ok=True)
        if os.name == "nt":
            cmd_text = f'@set "PYTHONPATH={lib};%PYTHONPATH%"\r\n@"{sys.executable}" -m agent_tools %*\r\n'
            self._write_if_changed(bin_dir / "agent-tool.cmd", cmd_text)
        else:
            sh_text = f'#!/bin/sh\nPYTHONPATH={shlex.quote(str(lib))}${{PYTHONPATH:+:$PYTHONPATH}} exec {shlex.quote(sys.executable)} -m agent_tools "$@"\n'
            self._write_if_changed(bin_dir / "agent-tool", sh_text, mode=0o755)
        self._write_shims(bin_dir)
        self._write_fallbacks(state)

    def _write_fallbacks(self, state: Path) -> None:
        if os.name == "nt" or getattr(self, "_fallbacks", None) == state:
            return
        from app.agent import fallbacks

        bin_dir, lib = state / "bin", state / "lib"
        (lib / "agent_fallbacks.py").write_text(Path(fallbacks.__file__).read_text(encoding="utf-8"), encoding="utf-8")
        python = shlex.quote(sys.executable)
        note = shlex.quote(FALLBACK_NOTE.format(version=".".join(map(str, sys.version_info[:2]))))
        for name in ("python3", "python", *fallbacks.COMMANDS):
            if shutil.which(name):
                continue
            if name in fallbacks.COMMANDS:
                body = f'PYTHONPATH={shlex.quote(str(lib))} exec {python} -m agent_fallbacks {name} "$@"'
            else:
                body = (f'[ -e "${{AGENT_STATE:-/tmp}}/.fallback-python" ] || {{ : > "${{AGENT_STATE:-/tmp}}/.fallback-python"; echo {note} >&2; }}\n'
                        f'exec {python} "$@"')
            shim = bin_dir / name
            shim.write_text(f"#!/bin/sh\n# {FALLBACK_MARK}\n{body}\n", encoding="utf-8")
            shim.chmod(0o755)
        self._fallbacks = state

    def _write_shims(self, bin_dir: Path) -> None:
        own = {s["name"] for s in self.specs() + self.specs(self.library_specs())} | {"agent", "think", "vote", "models", "skill", "branch", "adopt"}
        names = {n for n in self._chain_targets() | set(self._root().created) | {"branch", "adopt"} if SHIM_NAME.fullmatch(n)} - {"run_command"}
        names = {n for n in names if n in own or not shutil.which(n)}
        if getattr(self, "_shims", None) == (bin_dir, names):
            return
        for old in list(bin_dir.iterdir()):
            try:
                if old.stem not in names and old.stem != "agent-tool" and SHIM_MARK in old.read_text(encoding="utf-8", errors="replace")[:200]:
                    old.unlink(missing_ok=True)
            except OSError:
                continue
        for name in names:
            try:
                if os.name == "nt":
                    (bin_dir / f"{name}.cmd").write_text(f'@rem {SHIM_MARK}\r\n@call "{bin_dir / "agent-tool.cmd"}" {name} %*\r\n', encoding="utf-8")
                else:
                    shim = bin_dir / name
                    shim.write_text(f'#!/bin/sh\n# {SHIM_MARK}\nexec {shlex.quote(str(bin_dir / "agent-tool"))} {name} "$@"\n', encoding="utf-8")
                    shim.chmod(0o755)
            except OSError:
                continue
        self._shims = (bin_dir, names)

    def _command_job(self, command: str, tty: bool = False) -> "process.Job":
        state = self._outputs_dir() / "state"
        with _SHIMS_LOCK:
            self._write_library(state)
        rpc = state / "rpc" / uuid.uuid4().hex[:12]
        rpc.mkdir(parents=True)
        job = process.Job(command, self.workspace.root, tty=tty,
                          env={"PYTHONPATH": str(state / "lib"), "PATH": str(state / "bin"), "AGENT_RPC": str(rpc), "AGENT_STATE": str(state)})
        threading.Thread(target=self._serve_chain, args=(rpc, job, None, False, "chain-shell-"), name=f"agent-bridge-{self.id}", daemon=True).start()
        return job

    def _chain_arguments(self) -> dict[str, set[str] | None]:
        known: dict[str, set[str] | None] = {}
        created = self._root().created
        for name in self._chain_targets() | set(created):
            if name in created:
                schema = created[name].get("parameters") or {}
            elif name in ("think", "agent", "skill", "vote", "models", "create"):
                schema = {}
            else:
                schema = (self._target_spec(name) or {}).get("parameters") or {}
            props = schema.get("properties") if isinstance(schema, dict) else None
            known[name] = set(props) if isinstance(props, dict) and props and not schema.get("additionalProperties") else None
        return known

    def _intent(self, write: bool = True) -> str:
        root = self._root()
        path = root._outputs_dir() / "state" / "intent.md"
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if not write or not root.profile["intent"] or root._intent_request == root._request_no or not root._last_request.strip():
            return current
        root._intent_request = root._request_no
        if not getattr(root, "_intent_sync", False):
            # Writing intent.md costs a full model call (~25s at 45 tok/s);
            # never block the first tool batch of a turn on it.
            threading.Thread(target=self._intent_write, args=(current,), daemon=True).start()
            return current
        return self._intent_write(current)

    def _intent_write(self, current: str) -> str:
        root = self._root()
        path = root._outputs_dir() / "state" / "intent.md"
        asked = "\n\n".join([m[:3000] for m in root._user_messages()[-4:]] + root._answers[-6:])
        messages = [{"role": "system", "content": INTENT_PROMPT},
                    {"role": "user", "content": (f"Earlier picture:\n{current[:4000]}\n\n" if current else "") + f"What the user said, latest last:\n{asked}"}]
        try:
            reply = root.complete(root.provider, root.api_key, root.model, messages, tools=None)
        except Exception:
            return current
        with root._usage_lock:
            for key in root.usage:
                root.usage[key] += int(reply.get("usage", {}).get(key) or 0)
        text = re.sub(r"^```(?:markdown|md)?\n|\n```\s*$", "", reply["text"].strip())[:6000] + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        root._answers = []
        root.emit("notice", text="Đã ghi cách hiểu yêu cầu (/intent để xem).")
        return text

    def _chain_targets(self) -> set[str]:
        names = {n for n in self.registry.tools if n not in registry.GROUPS} | set(self._root().mcp_tools) | {"agent", "create", "think"}
        names |= {s["name"] for s in self.specs() + self.specs(self.library_specs())} - {"goal_done"} - set(self._root().created)
        names |= {"vote", "models"} if self.profile["model_roles"] or self._sources() else set()
        return names | ({"skill"} if self.skills else set())

    def _serve_chain(self, folder: Path, job: "process.Job", ws: Workspace | None = None, looks: bool = False, origin: str = "chain-") -> None:
        targets = self._chain_targets() | set(self._root().created)

        def answer(request: Path, data: dict) -> None:
            name, args = str(data.get("name") or ""), data.get("args") if isinstance(data.get("args"), dict) else {}
            try:
                if looks and not self._looks_only(name):
                    output, ok = f"{name!r} changes things, and this tool was created with kind read; create it with kind exec to call it", False
                elif name in ("_chain", "_long"):
                    output, ok = self._spend_chain(name)
                elif name in ("_search", "_describe"):
                    output, ok = self._find_tools(name, args, targets)
                elif name == "_repair":
                    if getattr(self, "access_mode", "workspace_write") != "full_access":
                        output, ok = "Blocked: _repair requires Full access mode.", False
                    else:
                        output, ok = self._repair(args)
                elif name == "_intent":
                    output, ok = self._intent() or "no picture of the request was written", True
                elif name == "_source":
                    tool = self._root().created.get(str(args.get("name") or ""))
                    output, ok = (tool["code"], True) if tool else ("no such created tool", False)
                elif name in ("_branch", "_adopt"):
                    if ws is not None:
                        output, ok = "a branch cannot branch or adopt; return what it found and choose at the top", False
                    else:
                        output, ok = self._run_call({"id": f"{origin}{uuid.uuid4().hex[:8]}", "name": name[1:], "args": args})
                elif ws is not None and name in BRANCH_LOCAL:
                    output, ok = self._run_branch_tool(ws, name, args)
                elif name not in targets:
                    output, ok = f"{name!r} cannot be reached from a tool; reachable: {', '.join(sorted(targets)) or 'none'}", False
                elif name in ("skill", "think", "vote", "models", "agent"):
                    test_block = self._test_block_reason({"name": name, "args": args})
                    if test_block:
                        output, ok = test_block, False
                    elif getattr(self, "access_mode", "workspace_write") != "full_access":
                        output, ok = f"Blocked: {name!r} via chain bridge requires Full access mode.", False
                    elif name == "skill":
                        found = self.skills.get(str(args.get("name") or ""))
                        output, ok = (skills.load(found), True) if found else (f"No skill named {args.get('name')!r}; known: {', '.join(self.skills)}", False)
                    elif name in ("think", "vote"):
                        output, ok = self._spend_chain(name)
                        if ok:
                            if name == "think":
                                output = self._think(str(args.get("question") or ""), str(args.get("answer") or ""), str(args.get("model") or ""))
                            else:
                                output = self._vote(args)
                    elif name == "models":
                        output, ok = self._models(str(args.get("source") or ""), str(args.get("query") or "")), True
                    elif name == "agent":
                        output, ok = self._spend_chain("agent")
                        if ok:
                            role = {"role": str(args["model"])} if args.get("model") else {}
                            output = self._subagent("chain", str(args.get("prompt") or ""), str(args.get("agent") or "explore"), **role)
                else:
                    output, ok = self._run_call({"id": f"{origin}{uuid.uuid4().hex[:8]}", "name": name, "args": args})
            except Exception as exc:
                output, ok = f"Error: {type(exc).__name__}: {exc}", False
            reply = folder / request.name.replace(".req", ".res")
            part = reply.with_suffix(".part")
            part.write_text(json.dumps({"ok": ok, "output": output}), encoding="utf-8")
            if os.name != "nt":
                os.chmod(part, 0o600)
            part.replace(reply)

        with ThreadPoolExecutor(max_workers=8) as pool:
            idle_polls = 0
            while True:
                done = job.code is not None
                handled = False
                for request in sorted(folder.glob("*.req")):
                    try:
                        data = json.loads(request.read_text(encoding="utf-8"))
                        request.unlink()
                    except (OSError, ValueError):
                        continue
                    handled = True
                    pool.submit(answer, request, data if isinstance(data, dict) else {})
                if done or self._stop:
                    break
                if handled:
                    idle_polls = 0
                else:
                    idle_polls += 1
                    time.sleep(0.001 if idle_polls < 40 else 0.015)
        if self._stop:
            self._refuse_pending(folder)
        shutil.rmtree(folder, ignore_errors=True)

    @staticmethod
    def _refuse_pending(folder: Path) -> None:
        for request in sorted(folder.glob("*.req")):
            try:
                reply = folder / request.name.replace(".req", ".res")
                part = reply.with_suffix(".part")
                part.write_text(json.dumps({"ok": False, "output": "the agent stopped before answering this tool call"}), encoding="utf-8")
                os.chmod(part, 0o600)
                part.replace(reply)
                request.unlink()
            except OSError:
                pass

    def _run_branch_tool(self, ws: Workspace, name: str, args: dict) -> tuple[str, bool]:
        call = {"id": f"chain-{uuid.uuid4().hex[:8]}", "name": name, "args": args}
        previous = getattr(self._workspace_local, "current", None)
        call["args"] = self._on_copy(args, ws.root)
        self._workspace_local.current = ws
        try:
            return self._run_call(call)
        finally:
            if previous is None:
                del self._workspace_local.current
            else:
                self._workspace_local.current = previous
