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

ROSTER_PROMPT = (
    "这是一张CBA篮球运动员的球衣局部截图（已放大）。"
    "该球员所属两队的号码名单是：{roster}。"
    "只要画面中能看到号码的任何一部分（哪怕只有一位数字、一部分笔画），"
    "就从名单中选出最可能的一个号码，只回答该数字；"
    "只有完全看不到号码的任何痕迹时才回答-1。"
    "不要输出任何其他文字、标点或解释。"
)


def build_prompt(roster: list[int] | None = None) -> str:
    if not roster:
        return PROMPT
    return ROSTER_PROMPT.format(roster="、".join(str(n) for n in sorted(roster)))


DIGITS_PROMPT = (
    "这是一张CBA篮球运动员的球衣局部截图（已放大）。"
    "球衣号码最多两位数字。请只回答两个字符：第一个字符是十位数字，"
    "第二个字符是个位数字；某位看不清或不存在就用-代替。"
    "例如：清楚看到25号回答25；只看到个位5回答-5；单位数5号也回答-5；"
    "完全看不清回答--。只输出这两个字符，不要任何其他内容。"
)

DIGITS_ROSTER_PROMPT = (
    "这是一张CBA篮球运动员的球衣局部截图（已放大）。"
    "该球员所属两队的候选号码是：{roster}。"
    "球衣号码最多两位。候选名单只能用于排除不可能号码，严禁用名单补猜看不清的数字。"
    "请只回答两个字符：第一个字符是十位，第二个字符是个位；"
    "某位看不清或单位数不存在就用-。例如清楚看到25回答25；"
    "只看到个位5或单位数5回答-5；完全看不清、画面里有多个人、"
    "或可见数字与名单矛盾都回答--。只输出两个字符。"
)


def build_digits_prompt(roster: list[int] | None = None) -> str:
    """Build digit-position prompt while retaining roster constraints."""
    if not roster:
        return DIGITS_PROMPT
    return DIGITS_ROSTER_PROMPT.format(
        roster="、".join(str(number) for number in sorted(set(roster)))
    )


def parse_digits(text: str) -> tuple[int | None, int | None] | None:
    """Parse the 2-char digit-position answer into (tens, ones).

    Returns None when unparseable (caller treats as no-vote).  "--" maps to
    (None, None) = explicitly unreadable.  "-1" is the model's legacy
    open-set abstain habit, NOT a ones=1 vote — also (None, None).
    """
    token = text.strip().splitlines()[0].strip() if text.strip() else ""
    token = token.replace("－", "-").replace("—", "-").replace(" ", "")
    if token in ("--", "-1"):
        return (None, None)
    m = re.fullmatch(r"([0-9-])([0-9-])", token)
    if m:
        tens = int(m.group(1)) if m.group(1) != "-" else None
        ones = int(m.group(2)) if m.group(2) != "-" else None
        return (tens, ones)
    if re.fullmatch(r"\d{1,2}", token):  # model fell back to a plain number
        value = int(token)
        if value < 10:
            return (None, value)
        return (value // 10, value % 10)
    return None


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
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--roster", default=None,
                        help="comma-separated candidate numbers for closed-set reading "
                             "(e.g. '1,5,7,20,25'); prompt asks for the most likely "
                             "roster number instead of open-set reading")
    parser.add_argument("--digits", action="store_true",
                        help="digit-position mode: answer two chars (tens, ones, '-' for "
                             "unreadable/absent); votes carry tens/ones fields for "
                             "digit-level aggregation")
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
    roster = None
    if args.roster:
        roster = [int(token) for token in args.roster.split(",") if token.strip()]
        if not roster:
            raise RuntimeError("--roster given but no valid numbers parsed")
    prompt = build_digits_prompt(roster) if args.digits else build_prompt(roster)

    def ask(row: dict) -> dict:
        image_path = root / row["crop"]
        image_b64 = base64.b64encode(image_path.read_bytes()).decode()
        payload = {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": args.max_tokens,
        }
        for attempt in (1, 2, 3, 4):
            try:
                request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
                with urllib.request.urlopen(request, timeout=90) as resp:
                    body = json.loads(resp.read())
                text = body["choices"][0]["message"].get("content") or ""
                if args.digits:
                    parsed = parse_digits(text)
                    tens, ones = parsed if parsed else (None, None)
                    number = 10 * tens + ones if tens is not None and ones is not None else (
                        ones if tens is None and ones is not None else -1)
                    return {**row, "number": number, "tens": tens, "ones": ones,
                            "raw": text.strip()[:20]}
                number = parse_number(text)
                return {**row, "number": number, "raw": text.strip()[:20]}
            except Exception as exc:  # noqa: BLE001 - record and retry once
                error = str(exc)[:120]
                time.sleep(5 * attempt)
        return {**row, "number": -1, "raw": f"error: {error}"}

    done_keys = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_keys.add(json.loads(line)["crop"])
    pending = [row for row in rows if row["crop"] not in done_keys]
    print(f"resume: {len(done_keys)} done, {len(pending)} pending", flush=True)

    votes = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        args.output.open("a", encoding="utf-8") as handle,
    ):
        for index, result in enumerate(pool.map(ask, pending), 1):
            votes.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            if index % 20 == 0:
                print(f"{index}/{len(pending)}", flush=True)

    all_votes = []
    for line in args.output.read_text(encoding="utf-8").splitlines():
        if line.strip():
            all_votes.append(json.loads(line))
    by_track: dict[str, list[int]] = {}
    for vote in all_votes:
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

    (args.output.parent / "tracklet-number-assignments.json").write_text(json.dumps(assignments, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"crops": len(all_votes), "tracklets": len(assignments), "covered": covered}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
