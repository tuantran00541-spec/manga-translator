import json, os, sys, copy, statistics, collections
sys.path.insert(0, os.getcwd())
from PIL import Image
from app.schemas import RenderRequest
from app.render.page_renderer import render_text_objects
from app.render.size_bands import chapter_size_bands

CHAPTERS=['f21d345b','ce2e4778','7eab24c2','b41a284e']
out=[]
for c in CHAPTERS:
    m=json.load(open(f'data/processed/{c}/manifest.json'))
    bands=chapter_size_bands(m['pages'])
    print(c,'bands',bands,flush=True)
    for pi,page in enumerate(m['pages']):
        clean=page.get('clean')
        if not clean or not os.path.exists(clean): continue
        objs=[]
        for o in page.get('text_objects') or []:
            o=copy.deepcopy(o)
            if (o.get('translation') or '').strip():
                o['auto_translation']=o['translation']
            objs.append(o)
        if not any((o.get('translation') or '').strip() for o in objs): continue
        img=Image.open(clean).convert('RGB')
        req=RenderRequest(chapter_id=c,page_index=pi,translations={})
        verdicts=[]
        core=page.get('stitch_core') or {}
        sy1=int(core.get('source_y1') or 0)
        cy1=int(core['core_source_y1'])-sy1 if 'core_source_y1' in core else 0
        cy2=int(core['core_source_y2'])-sy1 if 'core_source_y2' in core else img.height
        orig=page.get('original')
        loader=None
        if orig and os.path.exists(orig):
            def loader(orig=orig,sz=img.size):
                im=Image.open(orig).convert('RGB')
                return im if im.size==sz else None
        try:
            render_text_objects(img,req,objs,{},{},{},{},{},{},{},{},{},{},
                verdicts=verdicts,size_bands=bands,core_y1=cy1,core_y2=cy2,
                source_image_loader=loader)
        except Exception as e:
            print(c,pi,'ERR',repr(e)[:200],flush=True); continue
        byid={o['id']:o for o in objs}
        for v in verdicts:
            o=byid.get(v.get('id'),{})
            reg=o.get('region') or {}; lb=o.get('letter_bounds') or {}
            def wh(d): return (d.get('x2',0)-d.get('x1',0), d.get('y2',0)-d.get('y1',0)) if d else (0,0)
            rw,rh=wh(reg); lw,lh=wh(lb)
            out.append(dict(chapter=c,page=pi,id=v.get('id'),guard=v.get('guard'),review=bool(v.get('review')),
                size=v.get('size'),preferred=v.get('preferred_size'),lines=v.get('lines'),
                frame=v.get('frame'),frame_source=v.get('frame_source'),
                container=o.get('container'),role=o.get('typography_role'),
                source_cap=o.get('source_cap_px'),region_w=rw,region_h=rh,letter_w=lw,letter_h=lh,
                text=(o.get('translation') or '')[:90],page_w=page['width']))
    print(c,'rows so far',len(out),flush=True)

json.dump(out,open(os.path.expanduser('~/workspace/ant-text-delete-20261228/measure-after.json'),'w'),ensure_ascii=False,indent=1)
rows=[r for r in out if r['size']]
print('total verdicts',len(out),'sized',len(rows))
print('guards',collections.Counter(r['guard'] for r in out))
# ant definition candidates
def cap_render(r):
    # approx cap height ~0.7*font size
    return 0.7*r['size'] if r['size'] else None
for name,fn in [
 ('size<=38',lambda r:r['size']<=38),
 ('size<45 & region_h>=300',lambda r:r['size']<45 and r['region_h']>=300),
 ('cap_ratio<0.75 (source_cap>=30)',lambda r:r['source_cap'] and r['source_cap']>=30 and cap_render(r)/r['source_cap']<0.75),
 ('occupancy_h<0.25 lines*size/region_h',lambda r:r['region_h']>=250 and (r['lines'] or 1)*r['size']/r['region_h']<0.25),
]:
    sel=[r for r in rows if fn(r)]
    print(name,len(sel),'/',len(rows), collections.Counter(r['chapter'] for r in sel))
sizes=sorted(r['size'] for r in rows)
print('size median',statistics.median(sizes),'p10',sizes[len(sizes)//10],'min',sizes[0],'max',sizes[-1])
print('preferred==size count',sum(1 for r in rows if r['preferred']==r['size']))
print('preferred dist',collections.Counter(r['preferred'] for r in rows).most_common(15))
for r in rows:
    if r['chapter']=='ce2e4778' and r['page']==20: print('CH2P20',r)
    if r['chapter']=='b41a284e' and r['page']==20: print('CH4P20',r)
