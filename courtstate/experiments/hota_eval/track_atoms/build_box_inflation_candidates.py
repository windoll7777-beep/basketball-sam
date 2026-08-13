"""Mine frozen same-track bbox-inflation events for crowded-instance recovery."""

from __future__ import annotations

import argparse, hashlib, json, statistics, sys
from collections import defaultdict
from pathlib import Path

from audit_automatic_identity_benchmark_readiness import ReadinessError, _read_jsonl, _reject_test10, sha256_file

MIN_TRACK_OBSERVATIONS = 7
MIN_WIDTH_RATIO = 1.45
MIN_AREA_RATIO = 1.55
MIN_ASPECT_RATIO = 0.48
CLUSTER_GAP_FRAMES = 5
MAX_EVENTS_PER_GAME = 5


class BoxInflationCandidateError(ReadinessError): pass


def build(tracklets: Path, game: str) -> tuple[list[dict], dict]:
    _reject_test10(tracklets, "box inflation tracklets")
    if not game or "test10" in game.lower(): raise BoxInflationCandidateError("invalid or sealed game")
    rows = _read_jsonl(tracklets, "box inflation tracklets")
    grouped = defaultdict(list)
    for row in rows:
        if row.get("cls") != "player": continue
        grouped[(int(row.get("shot_id", 0)), int(row["tracklet_id"]))].append(row)
    raw=[]
    for (shot,track), group in sorted(grouped.items()):
        group.sort(key=lambda x:int(x["frame_idx"]))
        if len(group)<MIN_TRACK_OBSERVATIONS: continue
        widths=[float(x["x2"])-float(x["x1"]) for x in group]; areas=[w*(float(x["y2"])-float(x["y1"])) for w,x in zip(widths,group)]
        mw=statistics.median(widths); ma=statistics.median(areas)
        if mw<=0 or ma<=0: continue
        for row,w,a in zip(group,widths,areas):
            h=float(row["y2"])-float(row["y1"]); wr=w/mw; ar=a/ma; aspect=w/h if h>0 else 0
            if wr>=MIN_WIDTH_RATIO and ar>=MIN_AREA_RATIO and aspect>=MIN_ASPECT_RATIO:
                raw.append({"shot_id":shot,"tracklet_id":track,"frame_idx":int(row["frame_idx"]),"production_bbox":[int(row[k]) for k in ("x1","y1","x2","y2")],"width_ratio":round(wr,4),"area_ratio":round(ar,4),"aspect_ratio":round(aspect,4)})
    clusters=[]
    by_track=defaultdict(list)
    for row in raw: by_track[(row["shot_id"],row["tracklet_id"])].append(row)
    for key, group in sorted(by_track.items()):
        group.sort(key=lambda x:x["frame_idx"]); current=[]
        for row in group:
            if current and row["frame_idx"]-current[-1]["frame_idx"]>CLUSTER_GAP_FRAMES:
                clusters.append(current);current=[]
            current.append(row)
        if current:clusters.append(current)
    events=[]
    for cluster in clusters:
        chosen=max(cluster,key=lambda x:(x["area_ratio"],x["width_ratio"],-x["frame_idx"])); cid=f"{game}-s{chosen['shot_id']}-t{chosen['tracklet_id']}-f{chosen['frame_idx']:06d}";events.append({**chosen,"candidate_id":cid,"cluster_start":cluster[0]["frame_idx"],"cluster_end":cluster[-1]["frame_idx"],"game":game,"automatic_split_allowed":False})
    events=sorted(events,key=lambda x:(-x["area_ratio"],-x["width_ratio"],x["frame_idx"],x["tracklet_id"]))[:MAX_EVENTS_PER_GAME]
    summary={"game":game,"raw_trigger_frames":len(raw),"temporal_clusters":len(clusters),"selected_events":len(events),"thresholds":{"min_track_observations":MIN_TRACK_OBSERVATIONS,"min_width_ratio":MIN_WIDTH_RATIO,"min_area_ratio":MIN_AREA_RATIO,"min_aspect_ratio":MIN_ASPECT_RATIO,"cluster_gap_frames":CLUSTER_GAP_FRAMES,"max_events_per_game":MAX_EVENTS_PER_GAME}}
    return events,summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--tracklets",type=Path,required=True);p.add_argument("--game",required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args(argv)
    try:
        if a.output.exists():raise BoxInflationCandidateError(f"output already exists: {a.output}")
        events,summary=build(a.tracklets.resolve(),a.game);a.output.mkdir(parents=True);ep=a.output/"candidates.jsonl";rp=a.output/"report.json";ep.write_text("".join(json.dumps(x,sort_keys=True)+"\n" for x in events));rp.write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n");(a.output/"manifest.json").write_text(json.dumps({"advisory_only":True,"automatic_split_allowed":False,"inputs":{"tracklets":{"path":str(a.tracklets.resolve()),"sha256":sha256_file(a.tracklets.resolve())}},"outputs":{"candidates.jsonl":sha256_file(ep),"report.json":sha256_file(rp)},"production_change_allowed":False,"schema_version":1,"test10_opened":False,"training_allowed":False},indent=2,sort_keys=True)+"\n");print(json.dumps(summary,sort_keys=True));return 0
    except (BoxInflationCandidateError,ReadinessError,OSError,ValueError,TypeError,KeyError) as e:print(f"box inflation candidate build failed closed: {e}",file=sys.stderr);return 2
if __name__=="__main__":sys.exit(main())
