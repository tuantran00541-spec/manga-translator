import os,sys
sys.path.insert(0,os.getcwd())
from app.translation.waterfall_session import dedup_chapter_items, sanitize_l1_item
from app.manifest_utils import page_finish_blockers

# 1 preserve self-lock: object inside preserve region excluded from Pass1 items
page={"original":"x.png","height":1000,"preserve_regions":[{"x1":0,"y1":0,"x2":500,"y2":500}],
 "text_objects":[{"id":"a","region":{"x1":10,"y1":10,"x2":300,"y2":200}},
                 {"id":"b","region":{"x1":10,"y1":600,"x2":300,"y2":800}}]}
items,_,_=dedup_chapter_items([page],[0])
print('dedup items',[i.obj_id for i in items],'(a lost if absent)')
# 2 skip deletes evidence
print('sanitize skip',sanitize_l1_item("HOW DID IT COME TO THIS?","skip",False))
# 3 thought gate invisibility
p2={"text_objects":[{"id":"t1","vision_kind":"thought","container":None,"source_read":"HOW DID IT COME TO THIS?","translation":""}]}
print('thought blockers',page_finish_blockers(p2,0))
p3={"text_objects":[{"id":"s1","vision_kind":"shout","container":None,"source_read":"STOP!","translation":""}]}
print('shout blockers',page_finish_blockers(p3,0))
