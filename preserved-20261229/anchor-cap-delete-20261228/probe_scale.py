import json,os,sys,statistics,collections
sys.path.insert(0,os.getcwd())
from PIL import Image,ImageDraw
from app.render.composition import compose_text
from app.render.font_metrics import get_font_path,get_font_object,measure_line_ink
font=str(get_font_path('default')); img=Image.new('RGB',(1200,3000),'white'); draw=ImageDraw.Draw(img)
rows=json.load(open(os.path.expanduser('~/workspace/ant-text-delete-20261228/measure-after.json')))
out=[]
for r in rows:
 if not(r['size'] and r['preferred'] and r['letter_w'] and r['letter_h'] and r['text']): continue
 # text truncated in measure; skip long truncated
 if len(r['text'])>=90: continue
 frame=(0,0,r['region_w'],r['region_h']); anchor=(r['region_w']/2,r['region_h']/2)
 try:p=compose_text(img,r['text'],frame,font,preferred=r['preferred'],floor=20,stroke=0,bold=False,frame_anchored=True,anchor_center=anchor,wrap_width=r['region_w'])
 except Exception: continue
 if not p:continue
 fo=get_font_object(font,p.size); boxes=[]
 for x,y,line in p.lines:
  m=measure_line_ink(draw,line,fo,stroke_w=0,bold=False); boxes.append((x+m[0],y+m[1],x+m[2],y+m[3]))
 bw=max(b[2] for b in boxes)-min(b[0] for b in boxes); bh=max(b[3] for b in boxes)-min(b[1] for b in boxes)
 scale=min(r['letter_w']/bw,r['letter_h']/bh) if bw and bh else 1
 out.append({**r,'block_w':bw,'block_h':bh,'scale_letter':scale,'scaled_pref':round(p.size*scale)})
print('n',len(out))
for name,fn in [('scale>1.1',lambda r:r['scale_letter']>1.1),('scale>1.25',lambda r:r['scale_letter']>1.25),('scale<0.9',lambda r:r['scale_letter']<0.9),('scale<0.75',lambda r:r['scale_letter']<0.75)]:
 print(name,sum(fn(r) for r in out))
print('scale median',statistics.median([r['scale_letter'] for r in out]))
for r in sorted(out,key=lambda r:r['scale_letter'],reverse=True)[:15]:
 print(r['chapter'],r['page'],'size',r['size'],'block',r['block_w'],r['block_h'],'letter',r['letter_w'],r['letter_h'],'scale',round(r['scale_letter'],2),r['text'][:50])
json.dump(out,open(os.path.expanduser('~/workspace/anchor-cap-delete-20261228/probe-scale.json'),'w'),ensure_ascii=False,indent=1)
