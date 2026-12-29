import json, os, sys, copy
sys.path.insert(0, os.getcwd())
import numpy as np
from PIL import Image
import app.render.page_renderer as pr
from app.schemas import RenderRequest
label=sys.argv[1] if len(sys.argv)>1 else 'before'
m=json.load(open('data/processed/ce2e4778/manifest.json'))
page=m['pages'][20]; obj=copy.deepcopy(page['text_objects'][0]); obj['auto_translation']=obj['translation']
clean=Image.open(page['clean']).convert('RGB'); out=clean.copy(); verdicts=[]
pr.render_text_objects(out,RenderRequest(chapter_id='ce2e4778',page_index=20,translations={}),[obj],*({} for _ in range(10)),verdicts=verdicts)
arr=np.asarray(out).astype(int); base=np.asarray(clean).astype(int)
mask=np.abs(arr-base).max(axis=2)>20
ys,xs=np.nonzero(mask)
bbox=(int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1)
reg=obj['region']; lb=obj['letter_bounds']
def center(d): return ((d['x1']+d['x2'])/2,(d['y1']+d['y2'])/2)
print(json.dumps({'label':label,'verdict':verdicts,'ink_bbox':bbox,'ink_w':bbox[2]-bbox[0],'ink_h':bbox[3]-bbox[1],
'ink_center':((bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2),'kiuyha_center':center(reg),'letter_center':center(lb),
'offset_kiuyha':((bbox[0]+bbox[2])/2-center(reg)[0],(bbox[1]+bbox[3])/2-center(reg)[1]),
'offset_letter':((bbox[0]+bbox[2])/2-center(lb)[0],(bbox[1]+bbox[3])/2-center(lb)[1]),
'region':reg,'letter':lb,'bubble_bbox':obj['bubble_mask']['bbox']},ensure_ascii=False,indent=2))
out.save(os.path.expanduser(f'~/workspace/anchor-cap-delete-20261228/ch2p20-{label}.png'))
