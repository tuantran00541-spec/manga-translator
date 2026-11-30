"""Balanced 2x2 direct MiniRouter probe with production parser."""
import base64, io, json, math, os, re, time
from pathlib import Path
import requests
from PIL import Image
from types import SimpleNamespace
from app.translation.vision import VisionPageTranslator, _parse_vision_payload
from app.ai_mode.vision_json import parse_json_object
from app.visual_qc.deepseek_region_client import _extract_output_text

PARSER = SimpleNamespace(provider=SimpleNamespace(label="MiniRouter"), model="alibaba/qwen3.7-flash")
IDS = frozenset({"1","2"})

KEY = os.environ["MINIROUTER_API_KEY"].strip()
assert KEY, "Missing API key"
ROOT = Path("benchmark/data/raw/nano-machine-ch338")
OUT = Path("qwen-translation-quality")
OUT.mkdir(exist_ok=True)
SYSTEM = (
    'Translate all readable comic dialogue, captions, signs and effects into natural Vietnamese in reading order. '
    'The two input images represent two known text groups with IDs "1" and "2" respectively. '
    'Return one entry per ID, preserving line breaks between distinct text blocks in both source and translated_text. '
    'If no text is readable for an ID use empty strings; do not invent text. '
    'Return only this JSON structure: {"translations":[{"id":"1","source":"...","translated_text":"..."},'
    '{"id":"2","source":"...","translated_text":"..."}],"unboxed":[]}.'
)
assert set(_parse_vision_payload('{"translations":[{"id":"1","translated_text":"a"},{"id":"2","translated_text":"b"}],"unboxed":[]}', IDS)[0]) == IDS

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
           "json_object":False,"schema_ok":False,"engine_parse_ok":False,"engine_strict_ok":False,
           "generic_parse_ok":False,"translated_ids":0,"translated_lines":0,"missing_ids":2}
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
        msg=msg if isinstance(msg,dict) else {}
        reasoning=msg.get("reasoning_content") or msg.get("reasoning")
        row["reasoning_content_present"]=bool(reasoning)
        try: content=_extract_output_text(b)
        except (TypeError,KeyError,ValueError): content=None
        if isinstance(content,str):
            row["content_chars"]=len(content)
            row["fenced"]=content.lstrip().startswith(chr(96)*3)
            try: parsed=json.loads(content)
            except ValueError: parsed=None
            row["json_object"]=isinstance(parsed,dict)
            try:
                _parse_vision_payload(content, IDS)
                row["engine_strict_ok"]=True
            except (RuntimeError,ValueError,TypeError): pass
            try:
                generic=parse_json_object(content)
                row["generic_parse_ok"]=isinstance(generic,dict)
            except (RuntimeError,ValueError,TypeError): pass
            try:
                translations,_,data=VisionPageTranslator._parse_with_repair(PARSER,content,IDS)
                row["engine_parse_ok"]=True
                entries=data.get("translations")
                expected=[x for x in entries if isinstance(x,dict) and str(x.get("id")) in IDS] if isinstance(entries,list) else []
                returned=[str(x.get("id")) for x in expected]
                row["missing_ids"]=len(IDS-set(returned))
                row["schema_ok"]=(isinstance(entries,list) and len(entries)==2 and len(expected)==2
                    and set(returned)==IDS and all(isinstance(x.get("source"),str)
                    and isinstance(x.get("translated_text"),str) for x in expected)
                    and isinstance(data.get("unboxed"),list))
                row["samples"]=[{"id":str(x.get("id")), "source":x.get("source"), "translated_text":translations.get(str(x.get("id")), "")} for x in expected if isinstance(x.get("source"),str)]
                row["translated_ids"]=sum(bool(v.strip()) for v in translations.values())
                row["translated_lines"]=sum(len([line for line in v.splitlines() if line.strip()]) for v in translations.values())
                row["source_lines"]=sum(len([line for line in x.get("source","").splitlines() if line.strip()]) for x in expected if isinstance(x.get("source"),str))
            except (RuntimeError,ValueError,TypeError,KeyError): pass
    return row

cases=[("001.webp",0.),("005.webp",0.),("010.webp",0.),
       ("001.webp",1.),("005.webp",1.),("010.webp",1.)]
ARMS=("default_json","none_json")
orders=((0,1),(1,0),(0,1),(1,0),(0,1),(1,0))
rows=[]
stop=False
for i,(page,offset) in enumerate(cases):
    # Preserve exact tested images for visual verification, without logging base64.
    pair=images(page,offset)
    for j,img in enumerate(pair,1):
        (OUT/f"case-{i+1}-slice-{j}.jpg").write_bytes(base64.b64decode(img["image_url"]["url"].split(",",1)[1]))
    common={"model":"alibaba/qwen3.7-flash","messages":[{"role":"system","content":SYSTEM},
            {"role":"user","content":[{"type":"text","text":"Translate both slices and return the JSON object."},*pair]}],
            "max_tokens":8192,"stream":False}
    for arm in (ARMS[k] for k in orders[i]):
        payload=dict(common)
        if arm.endswith("_json"): payload["response_format"]={"type":"json_object"}
        if arm.startswith("none_"): payload["enable_thinking"]=False
        row=call(payload,i+1,arm)
        row["page"]=page
        row["offset"]=offset
        rows.append(row)
        print("PROBE_ROW="+json.dumps({k:v for k,v in row.items() if k!="samples"}),flush=True)
        print("TRANSLATION_SAMPLE="+json.dumps({"case":i+1,"arm":arm,"page":page,"offset":offset,"entries":row.get("samples",[])},ensure_ascii=False),flush=True)
        (OUT/"results.json").write_text(json.dumps(rows,indent=2))
        wait=row.get("retry_after_s") or 0
        # Limit physical requests and known spend; this is not a hard dollar cap.
        if wait>60 or sum(x["cost_usd"] or 0 for x in rows)>=.05 or row["status"] in (401,402,403):
            stop=True
            break
        time.sleep(max(1,wait))
    if stop: break
for arm in ARMS:
    s=[r for r in rows if r["arm"]==arm]
    ok=[r for r in s if r["status"]==200]
    print("PROBE_SUMMARY="+json.dumps({"arm":arm,"requests":len(s),"http_200":len(ok),
          "valid_json":sum(r["json_object"] for r in ok),"schema_ok":sum(r["schema_ok"] for r in ok),
          "engine_parse_ok":sum(r["engine_parse_ok"] for r in ok),"engine_strict_ok":sum(r["engine_strict_ok"] for r in ok),
          "generic_parse_ok":sum(r["generic_parse_ok"] for r in ok),
          "translated_ids":sum(r["translated_ids"] for r in ok),"translated_lines":sum(r["translated_lines"] for r in ok),
          "reasoning_tokens":[r.get("reasoning_tokens") for r in ok],"latency_ms":[r["elapsed_ms"] for r in ok],
          "http_errors":[{"status":r["status"],"code":r["error_code"]} for r in s if r["status"]!=200],
          "known_cost_usd":sum(r["cost_usd"] or 0 for r in s),
          "unknown_cost_requests":sum(r["cost_usd"] is None for r in s)}),flush=True)


