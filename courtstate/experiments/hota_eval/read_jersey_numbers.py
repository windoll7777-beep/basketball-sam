"""Read jersey numbers from per-tracklet crops with a VLM (Gemini via local proxy).

Each crop is asked independently (strict number-or--1 contract); per-tracklet
assignment is a majority vote across its crops so single-frame misreads lose.

Channel note: the Antigravity proxy's native /v1beta generateContent route is
broken (upstream 400 even for text-only), so this calls its OpenAI-compatible
/v1/chat/completions endpoint instead.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPT = (
    "这是一张CBA篮球运动员的球衣局部截图（已放大）。"
    "请找出球衣上印的号码：一个0到99的整数。"
    "只有当号码在画面中清晰可见时才回答该数字；"
    "如果号码被遮挡、不在画面中、只能看到正面而号码在背面、"
    "画面里有多个人或你有任何不确定，必须只回答-1，严禁猜测。"
    "不要输出任何其他文字、标点或解释。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="gemini-3-flash")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8045")
    parser.add_argument("--api-key-env", default=None,
                        help="name of env var holding a Bearer key for the endpoint "
                             "(e.g. GLM_API_KEY for open.bigmodel.cn); omitted if unset")
    parser.add_argument("--workers", type=int, default=3)
    return parser.parse_args()


def parse_number(text: str) -> int:
    token = text.strip()
    if not re.fullmatch(r"-1|\d{1,2}", token):
        return -1
    value = int(token)
    return value if 0 <= value <= 99 else -1


def main() -> int:
    args = parse_args()
    base = args.endpoint.rstrip("/")
    url = f"{base}/chat/completions" if re.search(r"/v\d+$", base) else f"{base}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"env var {args.api_key_env} is not set")
        headers["Authorization"] = f"Bearer {api_key}"
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    root = args.manifest.parent

    def ask(row: dict) -> dict:
        image_path = root / row["crop"]
        image_b64 = base64.b64encode(image_path.read_bytes()).decode()
        payload = {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 8,
        }
        for attempt in (1, 2):
            try:
                request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
                with urllib.request.urlopen(request, timeout=90) as resp:
                    body = json.loads(resp.read())
                text = body["choices"][0]["message"].get("content") or ""
                number = parse_number(text)
                return {**row, "number": number, "raw": text.strip()[:20]}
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
            if valid.count(top) >= 2:
                confident = top
        assignments[key] = {"number": confident, "votes": numbers}
    covered = sum(1 for a in assignments.values() if a["number"] is not None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for vote in votes:
            handle.write(json.dumps(vote, ensure_ascii=False) + "\n")
    (args.output.parent / "tracklet-number-assignments.json").write_text(json.dumps(assignments, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"crops": len(votes), "tracklets": len(assignments), "covered": covered}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
