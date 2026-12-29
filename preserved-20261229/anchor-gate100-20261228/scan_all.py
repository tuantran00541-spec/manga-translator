"""Render every slice of Genius ch1-4 + murim ch1-4 with current checkout code.
Usage: python3 scan_all.py <label> [--save-pages]
Run with cwd = repo checkout (new code) or extracted baseline tree.
No translation calls: manifest translations + clean images only.
"""
import json, os, sys, copy, statistics, collections, time
sys.path.insert(0, os.getcwd())
from PIL import Image, ImageDraw
from app.schemas import RenderRequest
import app.render.page_renderer as pr
from app.render.page_renderer import render_text_objects
from app.render.size_bands import chapter_size_bands
from app.render.font_metrics import get_font_path, get_font_object, measure_line_ink

label = sys.argv[1]
save_pages = '--save-pages' in sys.argv
OUT = os.path.expanduser('~/workspace/anchor-gate100-20261228')
CHAPTERS = [
    ('genius1', 'f21d345b', os.path.expanduser('~/workspace/vm-clean-timing-20261221/wt/data/processed/f21d345b')),
    ('genius2', 'ce2e4778', os.path.expanduser('~/workspace/vm-clean-timing-20261221/wt/data/processed/ce2e4778')),
    ('genius3', '7eab24c2', os.path.expanduser('~/workspace/vm-clean-timing-20261221/wt/data/processed/7eab24c2')),
    ('genius4', 'b41a284e', os.path.expanduser('~/workspace/vm-clean-timing-20261221/wt/data/processed/b41a284e')),
    ('murim1', 'dec558e9', os.path.expanduser('~/workspace/chaos-review-wt/data/processed/dec558e9')),
    ('murim2', 'c84a6abe', os.path.expanduser('~/workspace/chaos-review-wt/data/processed/c84a6abe')),
    ('murim3', 'a5dfed09', os.path.expanduser('~/workspace/chaos-review-wt/data/processed/a5dfed09')),
    ('murim4', '2b351178', os.path.expanduser('~/workspace/chaos-review-wt/data/processed/2b351178')),
]

captured = []
real = pr.render_text_in_box
def spy(image, text, box, *a, **k):
    out = real(image, text, box, *a, **k)
    stats = k.get('stats') or {}
    comp = None
    def norm(lines):
        out = []
        for l in lines or []:
            if isinstance(l, (tuple, list)):
                out.append((l[0], l[1], l[2]))
            else:
                out.append((l.x, l.y, l.text))
        return out
    if stats.get('layout_plan') is not None:
        comp = norm(stats['layout_plan'].lines)
    elif stats.get('composition'):
        comp = norm(stats['composition'])
    captured.append({'text': text, 'box': box, 'size': stats.get('size'),
                     'preferred': stats.get('preferred_size'), 'anchor': stats.get('anchor_center'),
                     'frame': stats.get('frame'), 'composition': comp,
                     'letter': k.get('source_letter_box'), 'container': k.get('container')})
    return out
pr.render_text_in_box = spy

font = str(get_font_path('default'))
def ink_bbox(cap, draw):
    if not cap.get('composition') or not cap.get('size'):
        return None
    fo = get_font_object(font, cap['size'])
    boxes = []
    for x, y, line in cap['composition']:
        ink = measure_line_ink(draw, line, fo, stroke_w=0, bold=False)
        boxes.append((x + ink[0], y + ink[1], x + ink[2], y + ink[3]))
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]

def overlap_area(a, b):
    if not a or not b:
        return 0
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))

rows, page_rows, errors = [], [], []
t0 = time.time()
for name, cid, cdir in CHAPTERS:
    m = json.load(open(os.path.join(cdir, 'manifest.json')))
    bands = chapter_size_bands(m['pages'])
    for pi, page in enumerate(m['pages']):
        clean = page.get('clean')
        objs_raw = page.get('text_objects') or []
        translated = [o for o in objs_raw if (o.get('translation') or '').strip()]
        prow = dict(chapter=name, cid=cid, page=pi, objects=len(objs_raw),
                    translated=len(translated), clean_ok=bool(clean and os.path.exists(clean)),
                    rendered=False, error=None)
        if not prow['clean_ok'] or not translated:
            page_rows.append(prow)
            continue
        objs = []
        for o in objs_raw:
            o = copy.deepcopy(o)
            if (o.get('translation') or '').strip():
                o['auto_translation'] = o['translation']
            objs.append(o)
        img = Image.open(clean).convert('RGB')
        req = RenderRequest(chapter_id=cid, page_index=pi, translations={})
        verdicts = []
        core = page.get('stitch_core') or {}
        sy1 = int(core.get('source_y1') or 0)
        cy1 = int(core['core_source_y1']) - sy1 if 'core_source_y1' in core else 0
        cy2 = int(core['core_source_y2']) - sy1 if 'core_source_y2' in core else img.height
        orig = page.get('original')
        loader = None
        if orig and os.path.exists(orig):
            def loader(orig=orig, sz=img.size):
                im = Image.open(orig).convert('RGB')
                return im if im.size == sz else None
        before = len(captured)
        try:
            render_text_objects(img, req, objs, *({} for _ in range(10)),
                                verdicts=verdicts, size_bands=bands,
                                core_y1=cy1, core_y2=cy2, source_image_loader=loader)
        except Exception as e:
            prow['error'] = repr(e)[:200]
            errors.append((name, pi, prow['error']))
            page_rows.append(prow)
            continue
        prow['rendered'] = True
        prow['verdicts'] = len(verdicts)
        page_rows.append(prow)
        if save_pages:
            img.save(os.path.join(OUT, 'rendered', f'{name}-p{pi:03d}.jpg'), quality=88)
        caps = captured[before:]
        byid = {o['id']: o for o in objs}
        draw = ImageDraw.Draw(img)
        # precompute ink bbox per capture
        for cap in caps:
            cap['ink'] = ink_bbox(cap, draw)
        for v in verdicts:
            o = byid.get(v.get('id'), {})
            reg = o.get('region') or {}
            lb = o.get('letter_bounds') or {}
            def wh(d):
                return (d.get('x2', 0) - d.get('x1', 0), d.get('y2', 0) - d.get('y1', 0)) if d else (0, 0)
            rw, rh = wh(reg); lw, lh = wh(lb)
            text = (o.get('translation') or '').strip()
            # best capture: same text, ink overlaps region most, then size match, then center distance
            reg_box = [reg['x1'], reg['y1'], reg['x2'], reg['y2']] if reg else None
            best, best_key = None, None
            for cap in caps:
                if cap['text'].strip() != text or not cap.get('ink'):
                    continue
                ov = overlap_area(cap['ink'], reg_box)
                size_match = 1 if v.get('size') and cap.get('size') == v.get('size') else 0
                ic = [(cap['ink'][0] + cap['ink'][2]) / 2, (cap['ink'][1] + cap['ink'][3]) / 2]
                kc = [(reg['x1'] + reg['x2']) / 2, (reg['y1'] + reg['y2']) / 2] if reg else ic
                dist = abs(ic[0] - kc[0]) + abs(ic[1] - kc[1])
                key = (ov, size_match, -dist)
                if best_key is None or key > best_key:
                    best, best_key = cap, key
            bbox = best['ink'] if best else None
            def center(d):
                return [(d['x1'] + d['x2']) / 2, (d['y1'] + d['y2']) / 2] if d else None
            ic = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2] if bbox else None
            kc, lc = center(reg), center(lb)
            bm = o.get('bubble_mask') or {}
            rows.append(dict(
                chapter=name, cid=cid, page=pi, id=v.get('id'), guard=v.get('guard'),
                review=bool(v.get('review')), size=v.get('size'), preferred=v.get('preferred_size'),
                lines=v.get('lines'), frame=v.get('frame'), frame_source=v.get('frame_source'),
                container=o.get('container'), role=o.get('typography_role'),
                vision_kind=o.get('vision_kind'), source_cap=o.get('source_cap_px'),
                region=reg, letter=lb, region_w=rw, region_h=rh, letter_w=lw, letter_h=lh,
                bubble_bbox=bm.get('bbox'), verified_balloon=bool(o.get('verified_balloon')),
                ink_bbox=bbox, ink_w=bbox[2] - bbox[0] if bbox else None,
                ink_h=bbox[3] - bbox[1] if bbox else None,
                ink_overlap_region=overlap_area(bbox, reg_box) if bbox else None,
                offset_kiuyha=[ic[0] - kc[0], ic[1] - kc[1]] if ic and kc else None,
                offset_letter=[ic[0] - lc[0], ic[1] - lc[1]] if ic and lc else None,
                mask_overflow=bool(v.get('mask_overflow')), spills_letter_box=bool(v.get('spills_letter_box')),
                edge_clearance=v.get('edge_clearance'), lobe=v.get('lobe'),
                words=len(text.split()), text=text[:120]))
    print(name, 'rows', len(rows), 'elapsed', round(time.time() - t0), flush=True)

json.dump(rows, open(os.path.join(OUT, f'scan-{label}.json'), 'w'), ensure_ascii=False, indent=1)
json.dump(page_rows, open(os.path.join(OUT, f'pages-{label}.json'), 'w'), ensure_ascii=False, indent=1)
sized = [r for r in rows if r['size']]
print('label', label, 'verdicts', len(rows), 'sized', len(sized),
      'pages rendered', sum(p['rendered'] for p in page_rows), '/', len(page_rows),
      'errors', len(errors), 'wall', round(time.time() - t0))
print('guards', collections.Counter(r['guard'] for r in rows))
sizes = sorted(r['size'] for r in sized)
if sizes:
    print('size median', statistics.median(sizes), 'p10', sizes[len(sizes)//10],
          'p90', sizes[int(.9*len(sizes))], 'max', sizes[-1], 'min', sizes[0])
for nm, fn in [('size<=38', lambda r: r['size'] <= 38),
               ('cap_ratio<0.75', lambda r: r['source_cap'] and r['source_cap'] >= 30 and .7*r['size']/r['source_cap'] < .75),
               ('ink_w<0.7letter_w', lambda r: r['ink_w'] and r['letter_w'] and r['ink_w'] < .7*r['letter_w']),
               ('ink_h<0.7letter_h', lambda r: r['ink_h'] and r['letter_h'] and r['ink_h'] < .7*r['letter_h']),
               ('ink_w>region_w', lambda r: r['ink_w'] and r['region_w'] and r['ink_w'] > r['region_w']),
               ('ink_h>region_h', lambda r: r['ink_h'] and r['region_h'] and r['ink_h'] > r['region_h']),
               ('abs_off_y_k>50', lambda r: r['offset_kiuyha'] and abs(r['offset_kiuyha'][1]) > 50),
               ('abs_off_y_l>50', lambda r: r['offset_letter'] and abs(r['offset_letter'][1]) > 50),
               ('mask_overflow', lambda r: r['mask_overflow'])]:
    print(nm, sum(bool(fn(r)) for r in sized), '/', len(sized))
offs = [abs(r['offset_kiuyha'][1]) for r in sized if r['offset_kiuyha']]
if offs:
    print('abs offset_y kiuyha median', statistics.median(offs), 'p90', sorted(offs)[int(.9*len(offs))], 'max', max(offs))
