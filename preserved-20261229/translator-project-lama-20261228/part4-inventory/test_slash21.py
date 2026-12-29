import sys, tempfile, time, json
sys.path.insert(0, "/home/hatch/workspace/translator-project-lama-20261228/wt")
from pathlib import Path
from app.agent.session import AgentSessionManager
from app.agent.tools import Workspace
from app.ai_providers import PROVIDERS
from app.agent.session_config import BUILTIN_COMMANDS

def turn(text="ok"):
    return {"text": text, "calls": [], "reasoning": "", "usage": {"prompt_tokens":1,"completion_tokens":1}}
calls=[]
def complete(provider,key,model,messages,*,tools):
    calls.append(1); return turn("SUMMARY ok")
tmp=Path(tempfile.mkdtemp(prefix="slash21-"))
home=tmp/"home"; home.mkdir(); root=tmp/"ws"; root.mkdir()
(root/"a.txt").write_text("hi\n")
mgr=AgentSessionManager(None, home=home)
s=mgr.create(PROVIDERS["openai"],"k","m",Workspace(root),complete=complete)
print("commands",len(BUILTIN_COMMANDS),sorted(BUILTIN_COMMANDS))
plan=[("/help",),("/skills",),("/mcp",),("/model m2",),("/effort cao",),("/memory",),
("/memory add ghi nho test",),("/memory",),("/agents",),("/rules",),("/cache",),("/receipts",),
("/plugins",),("/tools",),("/models",),("/intent",),("/translator",),("/translator on",),("/translator off",),
("/goal off",),("/undo",),("/md_compact",),("/init",),("/compact",),("/new",),("/goal kiem tra nhanh",),("/goal off",)]
results=[]
for (cmd,) in plan:
    try:
        out=s.command(cmd)
        # wait idle if it started a turn
        for _ in range(200):
            if s.status=="idle": break
            time.sleep(0.05)
        msg=str(out.get("message",""))[:160].replace("\n"," | ")
        results.append({"cmd":cmd,"ok":True,"msg":msg}); print("OK ",cmd,"=>",msg)
    except Exception as e:
        results.append({"cmd":cmd,"ok":False,"msg":f"{type(e).__name__}: {e}"}); print("ERR",cmd,type(e).__name__,e)
json.dump(results,open("/home/hatch/workspace/translator-project-lama-20261228/part4-inventory/slash21.json","w"),ensure_ascii=False,indent=1)
print("model calls",len(calls),"AGENTS.md exists",(root/"AGENTS.md").exists())
