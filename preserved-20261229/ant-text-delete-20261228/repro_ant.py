"""Repro: ch2 p20 object, manifest cap 40, letters_mask cap 18.
Real source slice deleted; synthesize source with cap~40 letters in letter_bounds.
Spy source_cap_px passed into render_text_in_box + verdict size."""
import json, os, sys, copy
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from PIL import Image
import app.render.page_renderer as pr
from app.schemas import RenderRequest

m=json.load(open('data/processed/ce2e4778/manifest.json'))
page=m['pages'][20]; obj=copy.deepcopy(page['text_objects'][0])
obj['auto_translation']=obj['translation']
clean=Image.open(page['clean']).convert('RGB')
# synthesize source: white + black letters cap 40 inside letter_bounds
src=np.full((clean.height,clean.width,3),255,np.uint8)
lb=obj['letter_bounds']
for i,line in enumerate(["I WILL ENTER THE","ACADEMY AND BECOME","A PROFESSOR."]):
    cv2.putText(src,line,(lb['x1']+10,lb['y1']+55+i*55),cv2.FONT_HERSHEY_SIMPLEX,1.55,(0,0,0),4)
src_pil=Image.fromarray(src)
from app.render.source_size import source_cap_px, source_cap_from_mask
from app.mask_store import decode_mask_value
crop=np.asarray(src_pil.crop((lb['x1'],lb['y1'],lb['x2'],lb['y2'])))[:,:,::-1]
print('synthetic raw_cap',source_cap_px(crop,(0,0,crop.shape[1],crop.shape[0]),min_pieces=3))
d=decode_mask_value(obj['letters_mask'])
print('letters_mask cap',source_cap_from_mask(d,min_pieces=3),'manifest cap',obj['source_cap_px'])
captured=[]
real=pr.render_text_in_box
def spy(*a,**k):
    captured.append(k.get('source_cap_px')); return real(*a,**k)
pr.render_text_in_box=spy
verdicts=[]
out=clean.copy()
pr.render_text_objects(out,RenderRequest(chapter_id='ce2e4778',page_index=20,translations={}),
    [obj],*({} for _ in range(10)),verdicts=verdicts,source_image_loader=lambda:src_pil)
print('captured source_cap_px',captured)
print('verdicts',verdicts)
out.save(os.path.expanduser('~/workspace/ant-text-delete-20261228/repro-ch2p20.png'))
