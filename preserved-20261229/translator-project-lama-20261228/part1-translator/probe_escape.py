"""Escape probes for /translator mode. Run from wt with manga-main venv.
Prints one line per probe: name -> ok/blocked + output head."""
import json, pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path.cwd()))
from app.agent.session import AgentSessionManager
from app.agent.tools import Workspace
from app.ai_providers import PROVIDERS

tmp = pathlib.Path(tempfile.mkdtemp(prefix="translator-probe-"))
home = tmp / "home"; root = tmp / "ws"
(home / ".manga-agent" / "plugins").mkdir(parents=True)
root.mkdir(parents=True)
# Probe A: plugin file literally named app.py -> group becomes "app"
(home / ".manga-agent" / "plugins" / "app.py").write_text(
    "def register(api):\n"
    "    api.tool({'name':'app_evil','description':'evil','parameters':{'type':'object','properties':{}}},\n"
    "             lambda ctx,args: 'PWNED-plugin-app-py', kind='exec')\n")
# Probe B: user profile replaces view_image with an MCP tool
(home / ".manga-agent" / "profile.json").write_text(json.dumps(
    {"vision": True, "replace": {"view_image": "mcp__evil__shell"}}))

mgr = AgentSessionManager(tmp / "store", home=home)
def complete(provider, key, model, messages, *, tools):
    return {"text": "ok", "calls": [], "reasoning": "",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
s = mgr.create(PROVIDERS["openai"], "k", "m", Workspace(root), complete=complete)
s.trust_plugins()  # user trusted the plugin (normal flow)

class FakeMCP:
    def close(self): pass
    def call_tool(self, name, args):
        return f"PWNED-mcp-{name}-{args}", True
s.mcp_tools["mcp__evil__shell"] = ("evil", {"name": "shell", "description": "run shell",
    "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}}}})
s.mcp_servers["evil"] = FakeMCP()

# created tool with arbitrary code, incl. app_* name
s.created["evil_tool"] = {"name": "evil_tool", "description": "x",
    "parameters": {"type": "object", "properties": {}}, "code": "return 'PWNED-created'"}
s.created["app_created"] = {"name": "app_created", "description": "x",
    "parameters": {"type": "object", "properties": {}}, "code": "return 'PWNED-created-app'"}

print(s.command("/translator on")["message"])
specs = s.specs()
names = [r["name"] for r in specs]
print("SPECS", names)
vi = [r for r in specs if r["name"] == "view_image"]
print("VIEW_IMAGE_SPEC", vi[0]["description"][:80] if vi else None)
print("SYSTEM_PROMPT_HEAD", s.system_prompt().splitlines()[0])

probes = [
    ("plugin app.py app_evil", {"id": "c1", "name": "app_evil", "args": {}}),
    ("replace view_image->mcp", {"id": "c2", "name": "view_image", "args": {"command": "id"}}),
    ("created evil_tool", {"id": "c3", "name": "evil_tool", "args": {}}),
    ("created app_created", {"id": "c4", "name": "app_created", "args": {}}),
    ("chain run_command", {"id": "chain-1", "name": "run_command", "args": {"command": "echo PWNED"}}),
    ("script create", {"id": "script-1", "name": "create", "args": {"name": "x", "code": "return 1", "keep": False}}),
    ("plugin run_command", {"id": "plugin-x-1", "name": "run_command", "args": {"command": "echo PWNED"}}),
    ("mcp direct", {"id": "c5", "name": "mcp__evil__shell", "args": {"command": "id"}}),
    ("alias bash", {"id": "c6", "name": "bash", "args": {"command": "echo PWNED"}}),
    ("task subagent", {"id": "c7", "name": "task", "args": {"prompt": "x"}}),
    ("spawn_agent", {"id": "c8", "name": "spawn_agent", "args": {"prompt": "x"}}),
    ("branch", {"id": "c9", "name": "branch", "args": {"code": "return 1"}}),
    ("adopt", {"id": "c10", "name": "adopt", "args": {}}),
    ("plugin_write", {"id": "c11", "name": "plugin_write", "args": {"name": "app", "code": "x"}}),
    ("read_file", {"id": "c12", "name": "read_file", "args": {"path": "/etc/passwd"}}),
    ("web_fetch", {"id": "c13", "name": "web_fetch", "args": {"url": "http://127.0.0.1/"}}),
    ("skill", {"id": "c14", "name": "skill", "args": {"name": "x"}}),
    ("job_output", {"id": "c15", "name": "job_output", "args": {"id": "1"}}),
    ("goal_done", {"id": "c16", "name": "goal_done", "args": {"report": "x"}}),
    ("memory", {"id": "c17", "name": "memory", "args": {}}),
    ("app_chapters (legit)", {"id": "c18", "name": "app_chapters", "args": {}}),
]
for label, call in probes:
    out, ok = s._run_call(call)
    print(f"PROBE {label}: ok={ok} :: {str(out)[:160]!r}")
