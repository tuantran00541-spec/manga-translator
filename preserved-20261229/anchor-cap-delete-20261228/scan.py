import json,os,sys,copy,statistics,collections
sys.path.insert(0,os.getcwd())
from PIL import Image,ImageDraw
from app.schemas import RenderRequest
import app.render.page_renderer as pr
from app.render.page_renderer import render_text_objects
from app.render.size_bands import chapter_size_bands
from app.render.font_metrics import get_font_path,get_font_object,measure_line_ink
label=sys.argv[1]
CHAPTERS=['f21d345b','ce2e4778','7eab24c2','b41a284e']
captured=[]
real=pr.render_text_in_box
def spy(image,text,box,*a,**k):
    out=real(image,text,box,*a,**k)
    stats=k.get('stats') or {}
    captured.append({'text':text,'box':box,'size':stats.get('size'),'preferred':stats.get('preferred_size'),
      'anchor':stats.get('anchor_center'),'frame':stats.get('frame'),'composition':[(l[0],l[1],l[2]) if isinstance(l,tuple) else (l.x,l.y,l.text) for l in stats['layout_plan'].lines] if stats.get('layout_plan') else stats.get('composition'),
      'letter':k.get('source_letter_box'),'container':k.get('container')})
    return out
pr.render_text_in_box=spy
out=[]
for c in CHAPTERS:
 m=json.load(open(f'data/processed/{c}/manifest.json')); bands=chapter_size_bands(m['pages'])
 for pi,page in enumerate(m['pages']):
  clean=page.get('clean')
  if not clean or not os.path.exists(clean): continue
  objs=[]
  for o in page.get('text_objects') or []:
   o=copy.deepcopy(o)
   if (o.get('translation') or '').strip(): o['auto_translation']=o['translation']
   objs.append(o)
  if not any((o.get('translation') or '').strip() for o in objs): continue
  img=Image.open(clean).convert('RGB'); req=RenderRequest(chapter_id=c,page_index=pi,translations={}); verdicts=[]
  core=page.get('stitch_core') or {}; sy1=int(core.get('source_y1') or 0)
  cy1=int(core['core_source_y1'])-sy1 if 'core_source_y1' in core else 0
  cy2=int(core['core_source_y2'])-sy1 if 'core_source_y2' in core else img.height
  orig=page.get('original'); loader=None
  if orig and os.path.exists(orig):
   def loader(orig=orig,sz=img.size):
    im=Image.open(orig).convert('RGB'); return im if im.size==sz else None
  before=len(captured)
  try: render_text_objects(img,req,objs,*({} for _ in range(10)),verdicts=verdicts,size_bands=bands,core_y1=cy1,core_y2=cy2,source_image_loader=loader)
  except Exception as e: print(c,pi,'ERR',repr(e)[:160],flush=True); continue
  caps=captured[before:]; byid={o['id']:o for o in objs}
  # last capture per translation text
  last={}
  for cap in caps: last[cap['text']]=cap
  draw=ImageDraw.Draw(img); font=str(get_font_path('default'))
  for v in verdicts:
   o=byid.get(v.get('id'),{}); reg=o.get('region') or {}; lb=o.get('letter_bounds') or {}
   def wh(d): return (d.get('x2',0)-d.get('x1',0),d.get('y2',0)-d.get('y1',0)) if d else (0,0)
   rw,rh=wh(reg); lw,lh=wh(lb); cap=last.get((o.get('translation') or '').strip(),{})
   bbox=None
   if cap.get('composition') and cap.get('size'):
    fo=get_font_object(font,cap['size']); boxes=[]
    for x,y,line in cap['composition']:
     ink=measure_line_ink(draw,line,fo,stroke_w=0,bold=False); boxes.append((x+ink[0],y+ink[1],x+ink[2],y+ink[3]))
    if boxes: bbox=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
   def center(d): return [(d['x1']+d['x2'])/2,(d['y1']+d['y2'])/2] if d else None
   ic=[(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2] if bbox else None
   kc=center(reg); lc=center(lb)
   out.append(dict(chapter=c,page=pi,id=v.get('id'),guard=v.get('guard'),review=bool(v.get('review')),size=v.get('size'),
    preferred=v.get('preferred_size'),lines=v.get('lines'),frame=v.get('frame'),container=o.get('container'),role=o.get('typography_role'),
    source_cap=o.get('source_cap_px'),region=reg,letter=lb,region_w=rw,region_h=rh,letter_w=lw,letter_h=lh,
    ink_bbox=bbox,ink_w=bbox[2]-bbox[0] if bbox else None,ink_h=bbox[3]-bbox[1] if bbox else None,
    offset_kiuyha=[ic[0]-kc[0],ic[1]-kc[1]] if ic and kc else None,
    offset_letter=[ic[0]-lc[0],ic[1]-lc[1]] if ic and lc else None,
    text=(o.get('translation') or '')[:90]))
 print(c,'rows',len(out),flush=True)
json.dump(out,open(os.path.expanduser(f'~/workspace/anchor-cap-delete-20261228/scan-{label}.json'),'w'),ensure_ascii=False,indent=1)
rows=[r for r in out if r['size']]
print('total',len(out),'sized',len(rows),'guards',collections.Counter(r['guard'] for r in out))
sizes=sorted(r['size'] for r in rows); print('size median',statistics.median(sizes),'p10',sizes[len(sizes)//10],'p90',sizes[int(.9*len(sizes))],'max',sizes[-1])
for name,fn in [('size<=38',lambda r:r['size']<=38),('cap_ratio<0.75',lambda r:r['source_cap'] and r['source_cap']>=30 and .7*r['size']/r['source_cap']<.75),
('ink_w<0.7letter_w',lambda r:r['ink_w'] and r['letter_w'] and r['ink_w']<.7*r['letter_w']),
('ink_h<0.7letter_h',lambda r:r['ink_h'] and r['letter_h'] and r['ink_h']<.7*r['letter_h']),
('abs_offset_y_kiuyha>50',lambda r:r['offset_kiuyha'] and abs(r['offset_kiuyha'][1])>50),
('abs_offset_y_letter>50',lambda r:r['offset_letter'] and abs(r['offset_letter'][1])>50)]:
 print(name,sum(bool(fn(r)) for r in rows),'/',len(rows))
offs=[abs(r['offset_kiuyha'][1]) for r in rows if r['offset_kiuyha']]
if offs: print('abs offset_y kiuyha median',statistics.median(offs),'p90',sorted(offs)[int(.9*len(offs))],'max',max(offs))
for r in rows:
 if r['chapter']=='ce2e4778' and r['page']==20: print('CH2P20',r)
