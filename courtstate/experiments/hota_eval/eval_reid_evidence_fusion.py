"""Evaluate conservative KPR and basketball-attribute evidence fusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_basketball_attributes import similarity as attribute_similarity
from eval_tracklet_prototypes import best_metrics, fixed_metrics, similarity as kpr_similarity


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kpr", required=True, type=Path)
    parser.add_argument("--attributes", required=True, type=Path)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--evidence-output", required=True, type=Path)
    args = parser.parse_args()
    kpr = {row["tracklet_key"]: row for row in read_jsonl(args.kpr)}
    attributes = {row["tracklet_key"]: row for row in read_jsonl(args.attributes)}
    pairs = [row for row in read_jsonl(args.pairs) if row.get("validity") == "player_pair" and row.get("label") in {"same", "different"}]
    evidence = []
    for pair in pairs:
        keys = pair["left_tracklet_key"], pair["right_tracklet_key"]
        if any(key not in kpr or key not in attributes for key in keys):
            continue
        kpr_score = kpr_similarity(kpr[keys[0]], kpr[keys[1]], "medoid")
        attribute_score = attribute_similarity(attributes[keys[0]], attributes[keys[1]])
        if kpr_score is None or attribute_score is None:
            continue
        evidence.append({
            "pair_id": pair["pair_id"],
            "split": pair["split"],
            "label": pair["label"],
            "same_team": pair.get("same_team"),
            "kpr_score": kpr_score,
            "attribute_score": attribute_score,
        })
    train = [row for row in evidence if row["split"] == "train"]
    kpr_train = best_metrics([(row["kpr_score"], int(row["label"] == "same")) for row in train])
    max_false_positive = kpr_train["false_positive"]
    best = None
    for kpr_weight in (0.0, 0.25, 0.5, 0.75, 1.0):
        scored = []
        for row in train:
            score = 0.0 if row["same_team"] is False else kpr_weight * row["kpr_score"] + (1.0 - kpr_weight) * row["attribute_score"]
            scored.append((score, int(row["label"] == "same")))
        metrics = best_metrics(scored)
        candidate = (metrics["false_positive"] <= max_false_positive, metrics["f1"], -metrics["false_positive"], kpr_weight, metrics)
        if best is None or candidate[:4] > best[:4]:
            best = candidate
    _, _, _, kpr_weight, train_metrics = best
    threshold = train_metrics["threshold"]
    args.evidence_output.parent.mkdir(parents=True, exist_ok=True)
    with args.evidence_output.open("w") as target:
        for row in evidence:
            row["fused_score"] = 0.0 if row["same_team"] is False else kpr_weight * row["kpr_score"] + (1.0 - kpr_weight) * row["attribute_score"]
            row["predicted"] = "same" if row["fused_score"] >= threshold else "different"
            target.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    result = {"covered_pairs": len(evidence), "kpr_weight": kpr_weight, "attribute_weight": 1.0 - kpr_weight}
    for split in ("train", "validation", "test"):
        scored = [(row["fused_score"], int(row["label"] == "same")) for row in evidence if row["split"] == split]
        result[split] = fixed_metrics(scored, threshold)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
