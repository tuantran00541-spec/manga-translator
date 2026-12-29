import json, urllib.request, urllib.error
B="http://127.0.0.1:8798"
def req(method,path,body=None):
    r=urllib.request.Request(B+path,method=method,data=json.dumps(body).encode() if body is not None else None,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(r,timeout=30) as resp:
            data=resp.read(); return resp.status, resp.headers.get_content_type(), data
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get_content_type() if e.headers else "", e.read()
gets=["/health","/","/api/chapters","/api/agent/config","/api/agent/skills","/api/agent/sessions","/api/agent/mcp",
"/api/ai_mode/active","/api/ai_mode/resumable","/api/ai_mode/series","/api/proxy/status","/api/style_presets",
"/api/inpaint/settings","/api/fonts","/api/visual_qc/settings","/api/visual_qc/key-rotation","/api/project_mode/config",
"/api/project_mode/projects","/api/extension","/api/chapter/8c74c0cd","/api/export/8c74c0cd/preflight",
"/api/process/chapter/8c74c0cd","/api/ocr/chapter/active/8c74c0cd","/api/image/8c74c0cd/0/original",
"/api/image/8c74c0cd/0/rendered","/api/download/8c74c0cd/0","/api/export/8c74c0cd.zip","/favicon.ico"]
out={}
for g in gets:
    s,ct,data=req("GET",g)
    note=""
    if ct=="application/json":
        try:
            j=json.loads(data); note=str(j)[:220]
        except Exception: note=data[:120].decode(errors="ignore")
    else: note=f"{len(data)} bytes"
    out[g]=(s,ct,note); print(s,g,ct,note.replace("\n"," ")[:220])
json.dump({k:{"status":v[0],"ct":v[1],"note":v[2]} for k,v in out.items()},open("/home/hatch/workspace/translator-project-lama-20261228/part4-inventory/probe-get.json","w"),ensure_ascii=False,indent=1)
