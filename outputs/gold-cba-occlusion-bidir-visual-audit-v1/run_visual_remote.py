import argparse, collections, json, shutil, tempfile
from pathlib import Path
import cv2, numpy as np, torch
from sam2.build_sam import build_sam2_video_predictor

def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines()]
def bbox(r): return np.array([r['x1'],r['y1'],r['x2'],r['y2']],np.float32)
def ioa_box(a,b):
 x1,y1=np.maximum(a[:2],b[:2]); x2,y2=np.minimum(a[2:],b[2:]); inter=max(0,x2-x1)*max(0,y2-y1)
 aa=max(1,(a[2]-a[0])*(a[3]-a[1])); bb=max(1,(b[2]-b[0])*(b[3]-b[1])); return max(inter/aa,inter/bb)
def mask_box_ioa(mask,b):
 x1,y1,x2,y2=b.astype(int); bm=np.zeros(mask.shape,np.uint8); bm[max(y1,0):min(y2,mask.shape[0]),max(x1,0):min(x2,mask.shape[1])]=1
 inter=np.logical_and(mask,bm).sum(); mask_coverage=float(inter/max(1,mask.sum())); box_coverage=float(inter/max(1,bm.sum())); return float(np.sqrt(mask_coverage*box_coverage))
def clean(seq, byf, side):
 ordered=seq[-30:][::-1] if side=='source' else seq[:30]
 for r in ordered:
  if all(o.get('tracklet_id',o['obj_id'])==r.get('tracklet_id',r['obj_id']) or ioa_box(bbox(r),bbox(o))<.15 for o in byf[(r.get('shot_id',0),r['frame_idx'])] if o.get('cls','player')=='player'): return r
 return None
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--video'); ap.add_argument('--nodes'); ap.add_argument('--tracklets'); ap.add_argument('--output'); ap.add_argument('--visual-dir'); a=ap.parse_args(); visual_dir=Path(a.visual_dir); visual_dir.mkdir(parents=True,exist_ok=True)
 tr=rows(a.tracklets); nodes=rows(a.nodes); by=collections.defaultdict(list); byf=collections.defaultdict(list)
 for r in tr: by[(r.get('shot_id',0),r.get('tracklet_id',r['obj_id']))].append(r); byf[(r.get('shot_id',0),r['frame_idx'])].append(r)
 for x in by.values():x.sort(key=lambda r:r['frame_idx'])
 cap=cv2.VideoCapture(a.video); predictor=build_sam2_video_predictor('configs/sam2/sam2_hiera_b+.yaml','/home/d0ng/sam2/checkpoints/sam2_hiera_base_plus.pt',device='cuda')
 output=[]
 with tempfile.TemporaryDirectory(prefix='sam2-bidir-') as td:
  base=Path(td)
  for ni,n in enumerate(nodes):
   shot=int(n.get('shot_id',0)); src=clean(by[(shot,n['source_tracklet_id'])],byf,'source')
   candidates=[]
   for letter,c in n['candidate_map'].items():
    target=clean(by[(shot,c['target_tracklet_id'])],byf,'target'); candidates.append((letter,c,target))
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
    if fm is not None: row['forward_mask_target_ioa']=mask_box_ioa(fm,bbox(target)); row['forward_mask_pixels']=int(fm.sum())
    # Reverse separately from this target clean box.
    state=predictor.init_state(video_path=str(folder),offload_video_to_cpu=True,offload_state_to_cpu=True)
    predictor.add_new_points_or_box(state,frame_idx=ti,obj_id=1,box=bbox(target))
    reverse={}
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
     for fi,ids,logits in predictor.propagate_in_video(state,start_frame_idx=ti,max_frame_num_to_track=ti+1,reverse=True):
      reverse[fi]=(logits[0]>0).cpu().numpy().squeeze()
    predictor.reset_state(state); del state
    rm=reverse.get(0); row['reverse_available']=rm is not None
    if rm is not None: row['reverse_mask_source_ioa']=mask_box_ioa(rm,bbox(src)); row['reverse_mask_pixels']=int(rm.sum())
    if fm is not None and rm is not None:
     row['bidir_score']=float(np.sqrt(row['forward_mask_target_ioa']*row['reverse_mask_source_ioa']))
     if row['bidir_score']>=.95:
      cap.set(cv2.CAP_PROP_POS_FRAMES,lo); ok,source_image=cap.read(); assert ok; cap.set(cv2.CAP_PROP_POS_FRAMES,target['frame_idx']); ok,target_image=cap.read(); assert ok
      def overlay(im,mask,color):
       tint=np.zeros_like(im); tint[:]=color; im[:]=np.where(mask[...,None],(0.55*im+0.45*tint).astype(np.uint8),im); return im
      overlay(source_image,rm,(255,0,255)); overlay(target_image,fm,(0,255,0))
      cv2.rectangle(source_image,tuple(bbox(src)[:2].astype(int)),tuple(bbox(src)[2:].astype(int)),(0,255,255),3)
      cv2.rectangle(target_image,tuple(bbox(target)[:2].astype(int)),tuple(bbox(target)[2:].astype(int)),(0,255,255),3)
      cv2.putText(source_image,'reverse at source',(20,35),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
      cv2.putText(target_image,f'forward at {letter}',(20,35),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
      canvas=cv2.hconcat([source_image,target_image]); name=(n['game']+'_'+n['event_id'].replace(':','-')+'_'+letter+'.jpg')
      cv2.imwrite(str(visual_dir/name),canvas,[int(cv2.IMWRITE_JPEG_QUALITY),92]); row['visual_path']=name
    output.append(row)
   shutil.rmtree(folder)
   print(json.dumps({'node':ni+1,'total':len(nodes),'event':n['event_id']}),flush=True)
 cap.release(); Path(a.output).write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in output)); print(json.dumps({'edges':len(output),'bidir_available':sum('bidir_score'in x for x in output)}))
if __name__=='__main__':main()
