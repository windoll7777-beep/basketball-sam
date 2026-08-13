import json
from pathlib import Path
import pytest
from build_box_inflation_candidates import BoxInflationCandidateError, build

def test_frozen_threshold_and_cluster(tmp_path:Path):
 p=tmp_path/'tracks.jsonl';rows=[]
 for f in range(10):
  w=150 if f in (3,4) else 80;h=180
  rows.append({'shot_id':0,'tracklet_id':1,'frame_idx':f,'cls':'player','x1':0,'y1':0,'x2':w,'y2':h})
 p.write_text(''.join(json.dumps(x)+'\n' for x in rows));events,s=build(p,'test11');assert len(events)==1;assert events[0]['cluster_start']==3 and events[0]['cluster_end']==4;assert s['thresholds']['min_width_ratio']==1.45

def test_short_track_is_rejected(tmp_path:Path):
 p=tmp_path/'tracks.jsonl';p.write_text(''.join(json.dumps({'shot_id':0,'tracklet_id':1,'frame_idx':f,'cls':'player','x1':0,'y1':0,'x2':200 if f==2 else 80,'y2':180})+'\n' for f in range(6)));assert build(p,'test11')[0]==[]

def test_sealed_game_rejected(tmp_path:Path):
 p=tmp_path/'tracks.jsonl';p.write_text('')
 with pytest.raises(BoxInflationCandidateError):build(p,'test10')
