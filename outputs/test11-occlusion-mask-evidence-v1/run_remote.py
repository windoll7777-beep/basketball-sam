import argparse, collections, json, math
from pathlib import Path
import cv2, numpy as np, torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

def read_jsonl(p): return [json.loads(x) for x in Path(p).read_text().splitlines()]
def box(r): return np.array([r['x1'],r['y1'],r['x2'],r['y2']],np.float32)
def ioa(a,b):
 x1,y1=np.maximum(a[:2],b[:2]); x2,y2=np.minimum(a[2:],b[2:]); inter=max(0,x2-x1)*max(0,y2-y1)
 aa=max(1,(a[2]-a[0])*(a[3]-a[1])); bb=max(1,(b[2]-b[0])*(b[3]-b[1])); return max(inter/aa,inter/bb)
def hist(im,mask):
 hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); h=cv2.calcHist([hsv],[0,1],mask,[24,24],[0,180,0,256]); return cv2.normalize(h,h).flatten()
def clean_sample(rows, all_frame, side):
 seq=rows[-30:][::-1] if side=='source' else rows[:30]
 for r in seq:
  others=all_frame[(r.get('shot_id',0),r['frame_idx'])]
  if all(o.get('tracklet_id',o['obj_id'])==r.get('tracklet_id',r['obj_id']) or ioa(box(r),box(o))<.15 for o in others if o.get('cls','player')=='player'):
   return r
 return None
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--video'); ap.add_argument('--nodes'); ap.add_argument('--tracklets'); ap.add_argument('--output'); a=ap.parse_args()
 tracks=read_jsonl(a.tracklets); nodes=read_jsonl(a.nodes); by=collections.defaultdict(list); byf=collections.defaultdict(list)
 for r in tracks: by[(r.get('shot_id',0),r.get('tracklet_id',r['obj_id']))].append(r); byf[(r.get('shot_id',0),r['frame_idx'])].append(r)
 for v in by.values(): v.sort(key=lambda r:r['frame_idx'])
 cap=cv2.VideoCapture(a.video); cache={}
 def frame(i):
  if i not in cache: cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,x=cap.read(); assert ok; cache[i]=x
  return cache[i]
 model=build_sam2('configs/sam2/sam2_hiera_b+.yaml','/home/d0ng/sam2/checkpoints/sam2_hiera_base_plus.pt',device='cuda')
 pred=SAM2ImagePredictor(model); feats={}; samples={}
 def feature(r,key):
  if key in feats:return feats[key]
  im=frame(r['frame_idx']); pred.set_image(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)); masks,scores,_=pred.predict(box=box(r),multimask_output=True); m=masks[int(np.argmax(scores))].astype(np.uint8)
  x1,y1,x2,y2=box(r).astype(int); bm=np.zeros(im.shape[:2],np.uint8); bm[max(0,y1):min(im.shape[0],y2),max(0,x1):min(im.shape[1],x2)]=1
  feats[key]=(hist(im,m),hist(im,bm)); samples[key]={'frame_idx':r['frame_idx'],'bbox':box(r).tolist(),'sam_score':float(np.max(scores)),'mask_pixels':int(m.sum()),'bbox_pixels':int(bm.sum()),'mask_bbox_fraction':float(m.sum()/max(1,bm.sum()))}; return feats[key]
 out=[]
 for n in nodes:
  shot=0; srcid=n['source_tracklet_id']; sr=clean_sample(by[(shot,srcid)],byf,'source')
  for letter,c in n['candidate_map'].items():
   trid=c['target_tracklet_id']; tr=clean_sample(by[(shot,trid)],byf,'target')
   row={**c,'question_id':n['question_id'],'event_id':n['event_id'],'choice':letter,'source_tracklet_id':srcid,'target_tracklet_id':tr,'source_clean_available':sr is not None,'target_clean_available':tr is not None}
   if sr is not None and tr is not None:
    sh,sb=feature(sr,f's-{shot}-{srcid}-{sr["frame_idx"]}'); th,tb=feature(tr,f't-{shot}-{trid}-{tr["frame_idx"]}')
    row.update(mask_hist_distance=float(cv2.compareHist(sh,th,cv2.HISTCMP_BHATTACHARYYA)),bbox_hist_distance=float(cv2.compareHist(sb,tb,cv2.HISTCMP_BHATTACHARYYA)),source_sample=samples[f's-{shot}-{srcid}-{sr["frame_idx"]}'],target_sample=samples[f't-{shot}-{trid}-{tr["frame_idx"]}'])
   out.append(row)
 Path(a.output).write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in out))
 print(json.dumps({'edges':len(out),'mask_available':sum('mask_hist_distance' in x for x in out),'unique_samples':len(feats)}))
if __name__=='__main__':main()
