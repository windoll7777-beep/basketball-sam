"""Read jersey numbers from per-tracklet crops with a VLM (Gemini via local proxy).

Each crop is asked independently (strict number-or--1 contract); per-tracklet
assignment is a majority vote across its crops so single-frame misreads lose.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google.generativeai as genai

PROMPT = (
    "这是一张CBA篮球运动员的球衣局部截图（已放大）。"
    "请只回答球衣上的号码：一个0到99的整数。"
    "如果看不清或不确定，只回答-1。"
    "不要输出任何其他文字、标点或解释。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="gemini-3-flash")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8045")
    parser.add_argument("--workers", type=int, default=3)
    return parser.parse_args()


def parse_number(text: str) -> int:
    digits = "".join(ch for ch in text if ch.isdigit() or ch == "-").strip()
    try:
        value = int(digits)
    except ValueError:
        return -1
    return value if 0 <= value <= 99 else -1


def main() -> int:
    args = parse_args()
    genai.configure(transport="rest", client_options={"api_endpoint": args.endpoint})
    model = genai.GenerativeModel(args.model)
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    root = args.manifest.parent

    def ask(row: dict) -> dict:
        image_path = root / row["crop"]
        image_bytes = image_path.read_bytes()
        for attempt in (1, 2):
            try:
                response = model.generate_content(
                    [PROMPT, {"mime_type": "image/jpeg", "data": image_bytes}],
                    generation_config={"temperature": 0, "max_output_tokens": 8},
                )
                number = parse_number(response.text or "")
                return {**row, "number": number, "raw": (response.text or "").strip()[:20]}
            except Exception as exc:  # noqa: BLE001 - record and retry once
                error = str(exc)[:120]
                time.sleep(2 * attempt)
        return {**row, "number": -1, "raw": f"error: {error}"}

    votes = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(ask, rows), 1):
            votes.append(result)
            if index % 20 == 0:
                print(f"{index}/{len(rows)}", flush=True)

    by_track: dict[str, list[int]] = {}
    for vote in votes:
        by_track.setdefault(vote["tracklet_key"], []).append(vote["number"])
    assignments = {}
    for key, numbers in by_track.items():
        valid = [n for n in numbers if n >= 0]
        confident = None
        if valid:
            top = max(set(valid), key=valid.count)
            if valid.count(top) >= 2 or len(valid) == 1:
                confident = top
        assignments[key] = {"number": confident, "votes": numbers}
    covered = sum(1 for a in assignments.values() if a["number"] is not None)

    with args.output.open("w") as handle:
        for vote in votes:
            handle.write(json.dumps(vote, ensure_ascii=False) + "\n")
    (args.output.parent / "tracklet-number-assignments.json").write_text(json.dumps(assignments, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"crops": len(votes), "tracklets": len(assignments), "covered": covered}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
