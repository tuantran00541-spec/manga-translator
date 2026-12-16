import sys, json, time, base64, glob, urllib.request, urllib.error
sys.path.insert(0, '/opt/muse/skills/custom-connector-setup/bin')
from dynamic_credentials import add_surrogate_to_request, read_json_response

UA = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'

def decide(model, path, questions):
    with open(path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()
    payload = {"model": model,
               "input": [{"type": "image", "data": b64, "mime_type": "image/png", "resolution": "high"}],
               "questions": questions}
    req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/decisions",
        data=json.dumps(payload).encode(), method='POST')
    req.add_header('Content-Type', 'application/json')
    req.add_header('User-Agent', UA)
    add_surrogate_to_request(req, 'custom.gemini', allowed_hosts=['generativelanguage.googleapis.com'])
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return 200, read_json_response(resp), time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:400], time.time() - t0
    except Exception as e:
        return -1, str(e)[:300], time.time() - t0

QS = {
 "border_broken": {"type": "noul", "instructions": "Does any speech bubble in this image have a broken, partially erased, or completely missing border outline? Text floating without a bubble outline counts as yes."},
 "leftover": {"type": "noul", "instructions": "Does this translated manga page still show leftover original-language (English or Korean) text inside speech bubbles that was not translated or cleaned? Scanlator credits and watermarks outside bubbles do not count."},
 "overset": {"type": "noul", "instructions": "Does any translated text overflow outside its speech bubble or touch/cross the bubble border?"}
}

# ground truth from scans + ADDENDUM (old render): border defect slices
GT_BORDER = {2:1, 49:1, 51:1, 66:1, 67:1, 68:1, 7:0, 9:0, 36:0, 47:0}

rows = []
for path in sorted(glob.glob('crops/star_old_p*.png')):
    p = int(path.split('_p')[1].split('-')[0])
    s, r, dt = decide("gemini-decision-2", path, QS)
    if isinstance(r, dict):
        a = r.get("answers", {})
        row = {"slice": p, "gt_border": GT_BORDER.get(p),
               "border": round(a.get("border_broken", {}).get("noul", -1), 3),
               "leftover": round(a.get("leftover", {}).get("noul", -1), 3),
               "overset": round(a.get("overset", {}).get("noul", -1), 3),
               "ms": round(dt*1000)}
    else:
        row = {"slice": p, "error": str(r)[:150]}
    rows.append(row)
    print(row)

json.dump(rows, open('judge_d2_star.json', 'w'), indent=1)
# precision/recall at 0.5 for border
tp=sum(1 for r in rows if r.get('gt_border')==1 and r.get('border',0)>=0.5)
fn=sum(1 for r in rows if r.get('gt_border')==1 and r.get('border',0)<0.5)
fp=sum(1 for r in rows if r.get('gt_border')==0 and r.get('border',0)>=0.5)
tn=sum(1 for r in rows if r.get('gt_border')==0 and r.get('border',0)<0.5)
print(f"BORDER @0.5: TP={tp} FN={fn} FP={fp} TN={tn}")
