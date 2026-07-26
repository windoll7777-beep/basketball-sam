"""Build the box-level GT correction package (single self-contained index.html + hardlinked frames).

用途：把密窗帧图、生产追踪预填框、身份表打成一个 file:// 直接可用的人工修正包；
index.html 内嵌 prefill + identities + 帧列表 + 窗口表（模板为同目录 ui_template.html），
帧图硬链接进 <out>/frames/。输出供审核员修正后导出 corrections.jsonl。

Env: Python 3.9+ 标准库；本机 macOS（bb3），无网络/无服务依赖。
Usage:
    python3 build_box_gt_package.py \
        --frames-dir /tmp/box-gt-cba-test1/box-gt-frames \
        --prefill /tmp/box-gt-cba-test1/prefill.json \
        --identities /tmp/box-gt-cba-test1/identities.json \
        --det-candidates /tmp/box-gt-cba-test1/det_candidates.json \
        --out /tmp/box-gt-cba-test1/package

--det-candidates 可省略：默认尝试 /tmp/box-gt-cba-test1/det_candidates.json，
存在则嵌入（手机加框吸附用），不存在则嵌空表并告警；显式传入但文件缺失时报错。
--gid-thumbs / --thumbs-dir / --gid-tags 同理：缺省尝试 /tmp/box-gt-cba-test1/ 下
同名文件，存在则嵌入/硬链接（可视化身份列表用），不存在则嵌空表并告警。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

TEMPLATE_PATH = Path(__file__).with_name("ui_template.html")
FRAME_RE = re.compile(r"^f0*(\d+)\.jpe?g$", re.IGNORECASE)
DEFAULT_DET_CANDIDATES = Path("/tmp/box-gt-cba-test1/det_candidates.json")
DEFAULT_GID_THUMBS = Path("/tmp/box-gt-cba-test1/gid_thumbs.json")
DEFAULT_THUMBS_DIR = Path("/tmp/box-gt-cba-test1/thumbs")
DEFAULT_GID_TAGS = Path("/tmp/box-gt-cba-test1/gid_tags.json")


def package_frame_name(frame_idx: int) -> str:
    if frame_idx < 0:
        raise ValueError("frame index must be non-negative")
    return f"f{frame_idx:04d}.jpg"


def dataset_id(prefill_path: Path, identities_path: Path) -> str:
    """Return a stable cache namespace for the exact review dataset."""
    digest = hashlib.sha256()
    for path in (prefill_path, identities_path):
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def contiguous_windows(frame_indices: list[int]) -> list[dict]:
    """Derive w1..wN windows from contiguous runs of sorted frame indices."""
    windows = []
    runs: list[list[int]] = []
    for f in sorted(frame_indices):
        if runs and f == runs[-1][-1] + 1:
            runs[-1].append(f)
        else:
            runs.append([f])
    for i, run in enumerate(runs, 1):
        windows.append({"name": f"w{i}", "start": run[0], "end": run[-1]})
    return windows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--prefill", required=True, type=Path)
    parser.add_argument("--identities", required=True, type=Path)
    parser.add_argument("--det-candidates", type=Path, default=None,
                        help=f"检测候选框 json（手机加框吸附用）；缺省尝试 {DEFAULT_DET_CANDIDATES}")
    parser.add_argument("--gid-thumbs", type=Path, default=None,
                        help=f"身份缩略图元数据 json（可视化身份列表）；缺省尝试 {DEFAULT_GID_THUMBS}")
    parser.add_argument("--thumbs-dir", type=Path, default=None,
                        help=f"身份缩略图目录（硬链接进包 thumbs/）；缺省尝试 {DEFAULT_THUMBS_DIR}")
    parser.add_argument("--gid-tags", type=Path, default=None,
                        help=f"身份标签 json（referee/staff/ad 徽章）；缺省尝试 {DEFAULT_GID_TAGS}")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    frames: dict[int, Path] = {}
    for p in sorted(args.frames_dir.iterdir()):
        m = FRAME_RE.match(p.name)
        if m:
            frames[int(m.group(1))] = p
    if not frames:
        raise RuntimeError(f"no frame images matching {FRAME_RE.pattern} in {args.frames_dir}")

    prefill = json.loads(args.prefill.read_text())
    identities = json.loads(args.identities.read_text())
    review_dataset_id = dataset_id(args.prefill, args.identities)
    frame_indices = sorted(frames)
    windows = contiguous_windows(frame_indices)

    det_path = args.det_candidates or DEFAULT_DET_CANDIDATES
    if det_path.exists():
        det_candidates = json.loads(det_path.read_text())
    elif args.det_candidates:
        raise RuntimeError(f"--det-candidates file not found: {det_path}")
    else:
        det_candidates = []
        print(f"warn: no det candidates at {det_path}; embedding empty list (snap-to-det disabled)")

    def opt_json(arg_path: Path | None, default_path: Path, what: str, empty):
        p = arg_path or default_path
        if p.exists():
            return json.loads(p.read_text())
        if arg_path:
            raise RuntimeError(f"--{what} file not found: {p}")
        print(f"warn: no {what} at {p}; embedding empty")
        return empty

    gid_thumbs = opt_json(args.gid_thumbs, DEFAULT_GID_THUMBS, "gid-thumbs", [])
    gid_tags = opt_json(args.gid_tags, DEFAULT_GID_TAGS, "gid-tags", {})

    prefill_frames = {r["frame_idx"] for r in prefill}
    missing = prefill_frames - set(frame_indices)
    if missing:
        raise RuntimeError(f"prefill references frames without images: {sorted(missing)[:5]}...")
    empty = [f for f in frame_indices if f not in prefill_frames]
    if empty:
        print(f"warn: {len(empty)} frames have no prefill boxes (e.g. {empty[:5]})")

    out_frames = args.out / "frames"
    out_frames.mkdir(parents=True, exist_ok=True)
    linked = copied = 0
    for f, src in frames.items():
        # ui_template.html resolves frame N as frames/fNNNN.jpg.  Normalize
        # source names such as f000150.jpg instead of preserving their padding.
        dst = out_frames / package_frame_name(f)
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
            linked += 1
        except OSError:
            shutil.copy2(src, dst)
            copied += 1

    thumbs_src = args.thumbs_dir or DEFAULT_THUMBS_DIR
    thumb_count = 0
    if thumbs_src.exists():
        out_thumbs = args.out / "thumbs"
        out_thumbs.mkdir(parents=True, exist_ok=True)
        for src in sorted(thumbs_src.iterdir()):
            if not src.is_file():
                continue
            dst = out_thumbs / src.name
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            thumb_count += 1
    elif args.thumbs_dir:
        raise RuntimeError(f"--thumbs-dir not found: {thumbs_src}")
    else:
        print(f"warn: no thumbs dir at {thumbs_src}; identity picker falls back to color blocks")

    def payload(obj) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    html = TEMPLATE_PATH.read_text(encoding="utf-8")
    for marker, obj in (
        ("__PREFILL_JSON__", prefill),
        ("__IDENTITIES_JSON__", identities),
        ("__FRAMES_JSON__", frame_indices),
        ("__WINDOWS_JSON__", windows),
        ("__DET_CANDIDATES_JSON__", det_candidates),
        ("__GID_THUMBS_JSON__", gid_thumbs),
        ("__GID_TAGS_JSON__", gid_tags),
        ("__DATASET_ID_JSON__", review_dataset_id),
    ):
        if marker not in html:
            raise RuntimeError(f"template missing placeholder {marker}")
        html = html.replace(marker, payload(obj))

    index_path = args.out / "index.html"
    index_path.write_text(html, encoding="utf-8")

    print(f"frames: {len(frames)} (hardlinked {linked}, copied {copied})")
    print(f"prefill rows: {len(prefill)}; identities: {len(identities)}; det candidates: {len(det_candidates)}")
    print(f"thumbs: {thumb_count} linked; gid_thumbs rows: {len(gid_thumbs)}; gid_tags groups: {len(gid_tags)}")
    print(f"dataset id: {review_dataset_id}")
    print("windows: " + ", ".join(f"{w['name']}=f{w['start']}-{w['end']}" for w in windows))
    print(f"package: {args.out} (open {index_path} in a browser)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
