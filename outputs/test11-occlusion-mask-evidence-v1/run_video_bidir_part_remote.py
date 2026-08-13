import argparse, collections, json, shutil, tempfile
from pathlib import Path
import cv2, numpy as np, torch
from sam2.build_sam import build_sam2_video_predictor
from ultralytics import YOLO

def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines()]
def bbox(r): return np.array([r['x1'],r['y1'],r['x2'],r['y2']],np.float32)
def ioa_box(a,b):
 x1,y1=np.maximum(a[:2],b[:2]); x2,y2=np.minimum(a[2:],b[2:]); inter=max(0,x2-x1)*max(0,y2-y1)
 aa=max(1,(a[2]-a[0])*(a[3]-a[1])); bb=max(1,(b[2]-b[0])*(b[3]-b[1])); return max(inter/aa,inter/bb)
def mask_box_ioa(mask,b):
 x1,y1,x2,y2=b.astype(int); bm=np.zeros(mask.shape,np.uint8); bm[max(y1,0):min(y2,mask.shape[0]),max(x1,0):min(x2,mask.shape[1])]=1
 inter=np.logical_and(mask,bm).sum(); return float(max(inter/max(1,mask.sum()),inter/max(1,bm.sum())))

def part_hists(image, mask, box_xyxy):
 hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV); x1,y1,x2,y2=box_xyxy.astype(int); height=max(1,y2-y1); parts=[]
 for low,high in ((0.0,0.25),(0.25,0.62),(0.62,1.0)):
  pm=np.zeros(mask.shape,np.uint8); py1=max(0,int(y1+low*height)); py2=min(mask.shape[0],int(y1+high*height)); pm[py1:py2,max(0,x1):min(mask.shape[1],x2)]=1; pm=np.logical_and(pm,mask).astype(np.uint8)
  if int(pm.sum())<80: parts.append(None); continue
  h=cv2.calcHist([hsv],[0,1],pm,[24,24],[0,180,0,256]); parts.append(cv2.normalize(h,h).flatten())
 return parts

def part_distance(left,right):
 values=[float(cv2.compareHist(a,b,cv2.HISTCMP_BHATTACHARYYA)) for a,b in zip(left,right) if a is not None and b is not None]
 return (float(np.median(values)),len(values)) if values else (None,0)

def clean(seq, byf, side):
 ordered=seq[-30:][::-1] if side=='source' else seq[:30]
 for r in ordered:
  if all(o.get('tracklet_id',o['obj_id'])==r.get('tracklet_id',r['obj_id']) or ioa_box(bbox(r),bbox(o))<.15 for o in byf[(r.get('shot_id',0),r['frame_idx'])] if o.get('cls','player')=='player'): return r
 return None
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--video'); ap.add_argument('--nodes'); ap.add_argument('--tracklets'); ap.add_argument('--output'); a=ap.parse_args()
 tr=rows(a.tracklets); nodes=rows(a.nodes); by=collections.defaultdict(list); byf=collections.defaultdict(list)
 for r in tr: by[(r.get('shot_id',0),r.get('tracklet_id',r['obj_id']))].append(r); byf[(r.get('shot_id',0),r['frame_idx'])].append(r)
 for x in by.values():x.sort(key=lambda r:r['frame_idx'])
 cap=cv2.VideoCapture(a.video); pose_model=YOLO('/home/d0ng/sam2/yolov8m-pose.pt'); pose_cache={}
 def pose_instances(mask, absolute_frame):
  if absolute_frame not in pose_cache:
   cap.set(cv2.CAP_PROP_POS_FRAMES,absolute_frame); ok,im=cap.read(); assert ok
   result=pose_model.predict(im,verbose=False,device=0,conf=.25)[0]
   found=[]
   if result.keypoints is not None:
    xy=result.keypoints.xy.cpu().numpy(); cf=result.keypoints.conf.cpu().numpy()
    for points,confs in zip(xy,cf):
     valid=confs>=.25
     if int(valid.sum())<4: continue
     inside=[]
     for x,y in points[valid]:
      ix,iy=int(round(x)),int(round(y)); inside.append(0<=iy<mask.shape[0] and 0<=ix<mask.shape[1] and bool(mask[iy,ix]))
     found.append(float(sum(inside)/len(inside)))
   pose_cache[absolute_frame]=found
  # Cache stores fractions only for the first mask, so recompute for other masks.
  cap.set(cv2.CAP_PROP_POS_FRAMES,absolute_frame); ok,im=cap.read(); assert ok
  result=pose_model.predict(im,verbose=False,device=0,conf=.25)[0]; count=0
  if result.keypoints is not None:
   xy=result.keypoints.xy.cpu().numpy(); cf=result.keypoints.conf.cpu().numpy()
   for points,confs in zip(xy,cf):
    valid=confs>=.25
    if int(valid.sum())<4: continue
    inside=[]
    for x,y in points[valid]:
     ix,iy=int(round(x)),int(round(y)); inside.append(0<=iy<mask.shape[0] and 0<=ix<mask.shape[1] and bool(mask[iy,ix]))
    if sum(inside)/len(inside)>=.35: count+=1
  return count
 predictor=build_sam2_video_predictor('configs/sam2/sam2_hiera_b+.yaml','/home/d0ng/sam2/checkpoints/sam2_hiera_base_plus.pt',device='cuda')
 output=[]
 with tempfile.TemporaryDirectory(prefix='sam2-bidir-') as td:
  base=Path(td)
  for ni,n in enumerate(nodes):
   src=clean(by[(0,n['source_tracklet_id'])],byf,'source')
   candidates=[]
   for letter,c in n['candidate_map'].items():
    target=clean(by[(0,c['target_tracklet_id'])],byf,'target'); candidates.append((letter,c,target))
   valid=[x for x in candidates if x[2] is not None]
   if src is None or not valid:
    for letter,c,target in candidates: output.append({'question_id':n['question_id'],'event_id':n['event_id'],'choice':letter,'source_clean_available':src is not None,'target_clean_available':target is not None})
    continue
   lo=src['frame_idx']; hi=max(t['frame_idx'] for _,_,t in valid); folder=base/f'{ni:02d}'; folder.mkdir()
   for f in range(lo,hi+1):
    cap.set(cv2.CAP_PROP_POS_FRAMES,f); ok,im=cap.read(); assert ok,(f,a.video); cv2.imwrite(str(folder/f'{f-lo:05d}.jpg'),im,[int(cv2.IMWRITE_JPEG_QUALITY),95])
   # Forward once from clean source.
   state=predictor.init_state(video_path=str(folder),offload_video_to_cpu=True,offload_state_to_cpu=True)
   predictor.add_new_points_or_box(state,frame_idx=0,obj_id=1,box=bbox(src))
   forward={}
   with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
    for fi,ids,logits in predictor.propagate_in_video(state,start_frame_idx=0,max_frame_num_to_track=hi-lo+1):
     forward[fi]=(logits[0]>0).cpu().numpy().squeeze()
   predictor.reset_state(state); del state
   for letter,c,target in candidates:
    row={'question_id':n['question_id'],'event_id':n['event_id'],'choice':letter,'source_tracklet_id':n['source_tracklet_id'],'target_tracklet_id':c['target_tracklet_id'],'source_clean_available':True,'target_clean_available':target is not None,'source_frame':lo}
    if target is None: output.append(row); continue
    ti=target['frame_idx']-lo; fm=forward.get(ti); row['target_frame']=target['frame_idx']; row['forward_available']=fm is not None
    if fm is not None: row['forward_mask_target_ioa']=mask_box_ioa(fm,bbox(target)); row['forward_mask_pixels']=int(fm.sum()); row['forward_pose_instances_per_mask']=pose_instances(fm,target['frame_idx'])
    # Reverse separately from this target clean box.
    state=predictor.init_state(video_path=str(folder),offload_video_to_cpu=True,offload_state_to_cpu=True)
    predictor.add_new_points_or_box(state,frame_idx=ti,obj_id=1,box=bbox(target))
    reverse={}
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
     for fi,ids,logits in predictor.propagate_in_video(state,start_frame_idx=ti,max_frame_num_to_track=ti+1,reverse=True):
      reverse[fi]=(logits[0]>0).cpu().numpy().squeeze()
    predictor.reset_state(state); del state
    rm=reverse.get(0); row['reverse_available']=rm is not None
    if rm is not None: row['reverse_mask_source_ioa']=mask_box_ioa(rm,bbox(src)); row['reverse_mask_pixels']=int(rm.sum()); row['reverse_pose_instances_per_mask']=pose_instances(rm,lo)
    if fm is not None and rm is not None:
     row['bidir_score']=float(np.sqrt(row['forward_mask_target_ioa']*row['reverse_mask_source_ioa'])); row['single_person_pose_gate_passes']=row['forward_pose_instances_per_mask']==1 and row['reverse_pose_instances_per_mask']==1
     cap.set(cv2.CAP_PROP_POS_FRAMES,lo); ok,source_image=cap.read(); assert ok
     cap.set(cv2.CAP_PROP_POS_FRAMES,target['frame_idx']); ok,target_image=cap.read(); assert ok
     distance,available=part_distance(part_hists(source_image,rm,bbox(src)),part_hists(target_image,fm,bbox(target)))
     row['visible_part_hist_distance']=distance; row['visible_part_count']=available
    output.append(row)
   shutil.rmtree(folder)
   print(json.dumps({'node':ni+1,'total':len(nodes),'event':n['event_id']}),flush=True)
 cap.release(); Path(a.output).write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in output)); print(json.dumps({'edges':len(output),'bidir_available':sum('bidir_score'in x for x in output)}))
if __name__=='__main__':main()
