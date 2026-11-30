"""Paired direct MiniRouter probe, varying only response_format."""
import base64, io, json, math, os, re, time
from pathlib import Path
import requests
from PIL import Image

KEY = os.environ["MINIROUTER_API_KEY"].strip()
assert KEY, "Missing API key"
ROOT = Path("benchmark/data/raw/nano-machine-ch338")
OUT = Path("qwen-json-probe")
OUT.mkdir(exist_ok=True)
SYSTEM = ("Translate comic dialogue into natural Vietnamese. Read all readable text in both images in source reading order. "
          "Return only a JSON object with translations and unboxed arrays. Each object must have slice (1 or 2), source and translation. "
          "Include dialogue, captions, signs and sound effects if readable. Never invent unreadable text or omit readable text.")

def images(page, offset):
    with Image.open(ROOT / page) as raw:
        im = raw.convert("RGB")
        scale = min(1.0, 900/im.width)
        if scale < 1:
            im = im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
        h = min(2048,max(1,im.height//2))
        start = round(max(0,im.height-2*h)*offset)
        result = []
        for i in range(2):
            y = start+i*h
            crop = im.crop((0,y,im.width,min(im.height,y+h)))
            buf = io.BytesIO()
            crop.save(buf,format="JPEG",quality=92)
            result.append({"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")}})
        return result

def number(x):
    try:
        n = float(x)
        return n if math.isfinite(n) and n>=0 else None
    except (ValueError,TypeError):
        return None

def safe_code(x):
    return x if isinstance(x,str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,80}",x) else None

def call(payload, case, arm):
    start = time.monotonic()
    row = {"case":case,"arm":arm,"status":0,"error_code":None,"cost_usd":None,
           "json_object":False,"schema_ok":False}
    try:
        r = requests.post("https://api.minirouter.sh/v1/chat/completions",
                          headers={"Authorization":"Bearer "+KEY,"Content-Type":"application/json"},
                          json=payload,timeout=(15,120),allow_redirects=False)
    except requests.RequestException as exc:
        row.update(error_code=type(exc).__name__,elapsed_ms=round((time.monotonic()-start)*1000))
        return row
    row.update(status=r.status_code,elapsed_ms=round((time.monotonic()-start)*1000))
    try:
        b=r.json()
        if not isinstance(b,dict): b={}
    except ValueError: b={}
    err=b.get("error")
    err=err if isinstance(err,dict) else {}
    u=b.get("usage")
    u=u if isinstance(u,dict) else {}
    d=u.get("completion_tokens_details")
    d=d if isinstance(d,dict) else {}
    cost=number(r.headers.get("x-minirouter-cost-usd"))
    if cost is None: cost=number(u.get("cost"))
    row.update(error_code=safe_code(r.headers.get("x-minirouter-error-code")) or safe_code(err.get("code")),
               cost_usd=cost,retry_after_s=number(r.headers.get("Retry-After")),
               input_tokens=number(u.get("prompt_tokens")),output_tokens=number(u.get("completion_tokens")),
               reasoning_tokens=number(d.get("reasoning_tokens")))
    choices=b.get("choices")
    if isinstance(choices,list) and choices and isinstance(choices[0],dict):
        ch=choices[0]
        row["finish_reason"]=safe_code(ch.get("finish_reason"))
        msg=ch.get("message")
        content=msg.get("content") if isinstance(msg,dict) else None
        if isinstance(content,str):
            row["content_chars"]=len(content)
            try: parsed=json.loads(content)
            except ValueError: parsed=None
            row["json_object"]=isinstance(parsed,dict)
            if isinstance(parsed,dict):
                arrays=[parsed.get(k) for k in ("translations","unboxed")]
                row["schema_ok"]=all(isinstance(a,list) and all(isinstance(x,dict)
                    and x.get("slice") in (1,2) and isinstance(x.get("source"),str)
                    and isinstance(x.get("translation"),str) for x in a) for a in arrays)
                row["translated_items"]=sum(len(a) for a in arrays if isinstance(a,list))
            row["fenced"]=content.lstrip().startswith(chr(96)*3)
    return row

cases=[("001.webp",0.),("005.webp",0.),("010.webp",0.),
       ("001.webp",1.),("005.webp",1.),("010.webp",1.)]
rows=[]
stop=False
for i,(page,offset) in enumerate(cases):
    common={"model":"alibaba/qwen3.7-flash","messages":[{"role":"system","content":SYSTEM},
            {"role":"user","content":[{"type":"text","text":"Translate both slices and return the JSON object."},*images(page,offset)]}],
            "max_tokens":8192,"stream":False}
    for arm in (("json_object","omitted") if i%2==0 else ("omitted","json_object")):
        payload=dict(common)
        if arm=="json_object": payload["response_format"]={"type":"json_object"}
        row=call(payload,i+1,arm)
        rows.append(row)
        print("PROBE_ROW="+json.dumps(row),flush=True)
        (OUT/"results.json").write_text(json.dumps(rows,indent=2))
        wait=row.get("retry_after_s") or 0
        # Limit physical requests and known spend; this is not a hard dollar cap.
        if wait>60 or sum(x["cost_usd"] or 0 for x in rows)>=.05 or row["status"] in (401,402,403):
            stop=True
            break
        time.sleep(max(1,wait))
    if stop: break
for arm in ("json_object","omitted"):
    s=[r for r in rows if r["arm"]==arm]
    ok=[r for r in s if r["status"]==200]
    print("PROBE_SUMMARY="+json.dumps({"arm":arm,"requests":len(s),"http_200":len(ok),
          "valid_json":sum(r["json_object"] for r in ok),"schema_ok":sum(r["schema_ok"] for r in ok),
          "http_errors":[{"status":r["status"],"code":r["error_code"]} for r in s if r["status"]!=200],
          "known_cost_usd":sum(r["cost_usd"] or 0 for r in s),
          "unknown_cost_requests":sum(r["cost_usd"] is None for r in s)}),flush=True)
