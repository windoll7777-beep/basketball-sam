"""Tracklets → 场上坐标时序的端到端编排器(motion-only,fail-closed)。

把现有手工 env+/tmp 衔接的环节串成一条带合同的命令:

  detect_shots(可选,未提供 --shots 时)→ court_project_tracklets(可选 CP_H_SMOOTH)
  → tracklet_summary → associate_global_motion → 汇总 player_court_tracks.jsonl

纪律:生产默认永远 motion-only——编排器不向任何 stage 注入 appearance/ReID 类
开关(FORBIDDEN_ENV_TOKENS 硬守卫);远端 GPU 检测跟踪(rfdetr_botsort_run)是
前置输入,本编排器只校验 tracklets 合同,不碰该段。每个 stage 写入独立子目录,
下一阶段开始前校验上一阶段输出存在且 schema 符合预期;run_manifest.json 记录
每 stage 输入/输出 sha256 与 env 快照。输出根目录已存在拒绝覆盖;相同输入
双跑逐字节一致。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
TRACKLET_REQUIRED_FIELDS = (
    "shot_id",
    "tracklet_id",
    "frame_idx",
    "x1",
    "y1",
    "x2",
    "y2",
    "cls",
)
SHOT_REQUIRED_FIELDS = ("shot_id", "start_frame", "end_frame", "kind")
SHOT_KINDS = {"live", "nonlive", "unknown"}
FORBIDDEN_ENV_TOKENS = ("APPEARANCE", "REID", "_APP")
STAGE_DIRS = {
    "shots": "01-shots",
    "court_project": "02-court-project",
    "tracklet_summary": "03-tracklet-summary",
    "associate": "04-associate",
    "aggregate": "05-aggregate",
}


class PipelineError(Exception):
    """合同违规或环境问题,fail-closed(exit 2)。"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def load_jsonl(path: Path, description: str) -> list[dict]:
    if not path.is_file():
        raise PipelineError(f"{description} is missing: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise PipelineError(f"{description} rows must be JSON objects")
        rows.append(row)
    return rows


def validate_tracklets(rows: list[dict]) -> dict:
    """tracklets 输入合同:必需字段、整数键、(shot,tracklet,frame) 唯一。"""

    if not rows:
        raise PipelineError("tracklets is empty")
    seen: set[tuple[int, int, int]] = set()
    shots: set[int] = set()
    for index, row in enumerate(rows):
        missing = [field for field in TRACKLET_REQUIRED_FIELDS if field not in row]
        if missing:
            raise PipelineError(
                f"tracklets row {index} misses required fields: {missing}"
            )
        key_fields = (row["shot_id"], row["tracklet_id"], row["frame_idx"])
        if not all(isinstance(value, int) for value in key_fields):
            raise PipelineError(
                f"tracklets row {index} has non-integer shot/tracklet/frame key"
            )
        if key_fields in seen:
            raise PipelineError(
                f"duplicate (shot_id, tracklet_id, frame_idx): {key_fields}"
            )
        seen.add(key_fields)
        shots.add(row["shot_id"])
    return {"rows": len(rows), "shots": len(shots), "tracklets": len({(r["shot_id"], r["tracklet_id"]) for r in rows})}


def validate_shots(rows: list[dict]) -> dict:
    if not rows:
        raise PipelineError("shots is empty")
    shot_ids = set()
    for index, row in enumerate(rows):
        missing = [field for field in SHOT_REQUIRED_FIELDS if field not in row]
        if missing:
            raise PipelineError(f"shots row {index} misses required fields: {missing}")
        if row["kind"] not in SHOT_KINDS:
            raise PipelineError(f"shots row {index} has unknown kind: {row['kind']}")
        shot_ids.add(row["shot_id"])
    return {"rows": len(rows), "shot_ids": shot_ids}


def _assert_motion_only(env: dict[str, str], stage: str) -> None:
    """生产默认永远 motion-only:禁止向 stage 注入 appearance/ReID 开关。"""

    for key in env:
        upper = key.upper()
        if any(token in upper for token in FORBIDDEN_ENV_TOKENS):
            raise PipelineError(
                f"motion-only violation: {stage} env contains {key}"
            )


def _subprocess_runner(script: str):
    def run(env: dict[str, str]) -> None:
        _assert_motion_only(env, script)
        completed = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / script)],
            env={**os.environ, **env},
            check=False,
        )
        if completed.returncode != 0:
            raise PipelineError(
                f"stage script {script} failed with exit {completed.returncode}"
            )

    return run


DEFAULT_RUNNERS = {
    "shots": _subprocess_runner("detect_shots.py"),
    "court_project": _subprocess_runner("court_project_tracklets.py"),
    "tracklet_summary": _subprocess_runner("tracklet_summary.py"),
    "associate": _subprocess_runner("associate_global_motion.py"),
}


def _binding(path: Path, base: Path | None = None) -> dict:
    """内部文件相对 output_dir 记录(保证双跑逐字节一致),外部输入记绝对路径。"""
    shown = Path(os.path.relpath(path, base)) if base is not None else path
    return {"path": str(shown), "sha256": sha256_file(path)}


def _validate_stage_output(
    stage: str, path: Path, *, min_rows: int = 1, required_fields: tuple[str, ...] = ()
) -> list[dict]:
    rows = load_jsonl(path, f"{stage} output")
    if len(rows) < min_rows:
        raise PipelineError(
            f"{stage} output has {len(rows)} rows, expected at least {min_rows}"
        )
    for index, row in enumerate(rows):
        missing = [field for field in required_fields if field not in row]
        if missing:
            raise PipelineError(
                f"{stage} output row {index} misses fields: {missing}"
            )
    return rows


def aggregate_player_court_tracks(rows: list[dict]) -> tuple[list[dict], dict]:
    """tracks_associated → 每个 global identity 的逐帧 court 时序。"""

    assigned = [row for row in rows if row.get("global_id") is not None]
    out = []
    for row in sorted(
        assigned,
        key=lambda r: (r["global_id"], r["shot_id"], r["frame_idx"]),
    ):
        record = {
            "court_region": row.get("court_region", "unknown"),
            "court_x": row.get("court_x"),
            "court_y": row.get("court_y"),
            "frame_idx": row["frame_idx"],
            "global_id": row["global_id"],
            "shot_id": row["shot_id"],
            "tracklet_id": row["tracklet_id"],
        }
        if "h_source" in row:
            record["h_source"] = row["h_source"]
        out.append(record)
    stats = {
        "identities": len({row["global_id"] for row in out}),
        "rows": len(out),
        "unassigned_rows": len(rows) - len(assigned),
    }
    return out, stats


def run_pipeline(
    *,
    video: Path,
    tracklets: Path,
    output_dir: Path,
    shots: Path | None = None,
    h_smooth: bool = False,
    model: Path | None = None,
    kali_root: Path | None = None,
    device: str = "cuda",
    runners: dict | None = None,
) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"output already exists: {output_dir}")
    if not video.is_file():
        raise PipelineError(f"video is missing: {video}")
    runners = DEFAULT_RUNNERS if runners is None else runners

    tracklet_rows = load_jsonl(tracklets, "tracklets")
    tracklet_stats = validate_tracklets(tracklet_rows)

    # Kali 资产缺失/模型加载失败属于环境问题:fail-closed,不得静默全 null。
    if model is None or not Path(model).is_file():
        raise PipelineError(f"Kali model asset is missing: {model}")
    if kali_root is None or not Path(kali_root).is_dir():
        raise PipelineError(f"KaliCalib root is missing: {kali_root}")

    output_dir.mkdir(parents=True)

    def internal(path: Path) -> dict:
        return _binding(path, output_dir)

    def env_snapshot(env: dict[str, str]) -> dict[str, str]:
        # env 快照中位于 output_dir 内的路径相对化,保证双跑逐字节一致。
        return dict(
            sorted(
                (
                    key,
                    os.path.relpath(value, output_dir)
                    if value.startswith(str(output_dir) + os.sep)
                    else value,
                )
                for key, value in env.items()
            )
        )

    stages = []

    # ---- stage 1: shots(提供则绑定,否则 detect_shots)----
    shots_dir = output_dir / STAGE_DIRS["shots"]
    shots_dir.mkdir()
    if shots is not None:
        shot_rows = _validate_stage_output(
            "shots", shots, required_fields=SHOT_REQUIRED_FIELDS
        )
        validate_shots(shot_rows)
        shots_path = Path(shots)
        stages.append(
            {
                "env": {},
                "inputs": {"shots": _binding(shots_path)},
                "name": "shots",
                "outputs": {"shots": _binding(Path(shots))},
                "status": "provided",
            }
        )
    else:
        detections_path = shots_dir / "detections.jsonl"
        write_jsonl(detections_path, tracklet_rows)
        shots_path = shots_dir / "shots.jsonl"
        env = {
            "SHOT_VIDEO": str(video),
            "SHOT_DETECTIONS": str(detections_path),
            "SHOT_OUT": str(shots_path),
        }
        runners["shots"](env)
        shot_rows = _validate_stage_output(
            "shots", shots_path, required_fields=SHOT_REQUIRED_FIELDS
        )
        validate_shots(shot_rows)
        stages.append(
            {
                "env": env_snapshot(env),
                "inputs": {
                    "detections": internal(detections_path),
                    "video": _binding(Path(video)),
                },
                "name": "shots",
                "outputs": {"shots": internal(shots_path)},
                "status": "completed",
            }
        )
    shot_ids = {row["shot_id"] for row in shot_rows}
    unknown_shots = sorted({row["shot_id"] for row in tracklet_rows} - shot_ids)
    if unknown_shots:
        raise PipelineError(
            f"tracklets reference shot_ids absent from shots: {unknown_shots}"
        )

    # ---- stage 2: court_project_tracklets ----
    court_dir = output_dir / STAGE_DIRS["court_project"]
    court_dir.mkdir()
    court_tracklets = court_dir / "tracklets_court.jsonl"
    court_h = court_dir / "court_H.jsonl"
    env = {
        "CP_VIDEO": str(video),
        "CP_TRACKLETS": str(tracklets),
        "CP_OUT": str(court_tracklets),
        "CP_H_OUT": str(court_h),
        "CP_MODEL": str(model),
        "CP_KALI_ROOT": str(kali_root),
        "CP_DEVICE": device,
    }
    if h_smooth:
        env["CP_H_SMOOTH"] = "1"
    runners["court_project"](env)
    court_rows = _validate_stage_output(
        "court_project",
        court_tracklets,
        min_rows=len(tracklet_rows),
        required_fields=("court_x", "court_y", "court_region"),
    )
    if len(court_rows) != len(tracklet_rows):
        raise PipelineError(
            f"court_project output row count {len(court_rows)} != "
            f"tracklets {len(tracklet_rows)}"
        )
    # 全部 unknown 意味着 H 整体失效(环境问题),不得静默全 null。
    if all(row.get("court_region") == "unknown" for row in court_rows):
        raise PipelineError(
            "court_project produced no usable homography for any shot; "
            "check Kali assets instead of silently emitting all-null coordinates"
        )
    _validate_stage_output("court_project", court_h, required_fields=("shot_id", "H"))
    stages.append(
        {
            "env": env_snapshot(env),
            "inputs": {
                "tracklets": _binding(Path(tracklets)),
                "video": _binding(Path(video)),
            },
            "name": "court_project",
            "outputs": {
                "court_H": internal(court_h),
                "tracklets_court": internal(court_tracklets),
            },
            "status": "completed",
        }
    )

    # ---- stage 3: tracklet_summary(court_kalman 既有衔接:summary 内嵌)----
    summary_dir = output_dir / STAGE_DIRS["tracklet_summary"]
    summary_dir.mkdir()
    summary_path = summary_dir / "tracklet_summary.jsonl"
    env = {"TS_IN": str(court_tracklets), "TS_OUT": str(summary_path)}
    runners["tracklet_summary"](env)
    _validate_stage_output(
        "tracklet_summary", summary_path, required_fields=("tracklet_key",)
    )
    stages.append(
        {
            "env": env_snapshot(env),
            "inputs": {"tracklets_court": internal(court_tracklets)},
            "name": "tracklet_summary",
            "outputs": {"tracklet_summary": internal(summary_path)},
            "status": "completed",
        }
    )

    # ---- stage 4: associate_global_motion(motion-only 默认参数)----
    assoc_dir = output_dir / STAGE_DIRS["associate"]
    assoc_dir.mkdir()
    env = {
        "ASSOC_IN": str(summary_path),
        "ASSOC_TRACKLETS": str(court_tracklets),
        "ASSOC_OUT_DIR": str(assoc_dir),
    }
    runners["associate"](env)
    _validate_stage_output(
        "associate",
        assoc_dir / "tracks_global.jsonl",
        required_fields=("tracklet_key", "global_id"),
    )
    associated_rows = _validate_stage_output(
        "associate",
        assoc_dir / "tracks_associated.jsonl",
        min_rows=len(court_rows),
    )
    if len(associated_rows) != len(court_rows):
        raise PipelineError(
            f"associate output row count {len(associated_rows)} != "
            f"court_project {len(court_rows)}"
        )
    stages.append(
        {
            "env": env_snapshot(env),
            "inputs": {
                "tracklet_summary": internal(summary_path),
                "tracklets_court": internal(court_tracklets),
            },
            "name": "associate",
            "outputs": {
                "tracks_associated": internal(assoc_dir / "tracks_associated.jsonl"),
                "tracks_global": internal(assoc_dir / "tracks_global.jsonl"),
            },
            "status": "completed",
        }
    )

    # ---- stage 5: 汇总 player_court_tracks.jsonl(进程内,确定性)----
    aggregate_dir = output_dir / STAGE_DIRS["aggregate"]
    aggregate_dir.mkdir()
    player_tracks_path = aggregate_dir / "player_court_tracks.jsonl"
    player_rows, aggregate_stats = aggregate_player_court_tracks(associated_rows)
    write_jsonl(player_tracks_path, player_rows)
    stages.append(
        {
            "env": {},
            "inputs": {"tracks_associated": internal(assoc_dir / "tracks_associated.jsonl")},
            "name": "aggregate",
            "outputs": {"player_court_tracks": internal(player_tracks_path)},
            "status": "completed",
        }
    )

    manifest = {
        "h_smoothing": h_smooth,
        "inputs": {
            "shots": _binding(Path(shots)) if shots is not None else None,
            "tracklets": _binding(Path(tracklets)),
            "video": _binding(Path(video)),
        },
        "motion_only": True,
        "pipeline": "court_space_pipeline",
        "schema_version": 1,
        "stages": stages,
        "summary": {
            **aggregate_stats,
            "tracklet_rows": tracklet_stats["rows"],
            "tracklets": tracklet_stats["tracklets"],
        },
    }
    write_json(output_dir / "run_manifest.json", manifest)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--tracklets", required=True, type=Path)
    parser.add_argument("--shots", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--h-smooth", action="store_true")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--kali-root", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest = run_pipeline(
            video=args.video,
            tracklets=args.tracklets,
            output_dir=args.output_dir,
            shots=args.shots,
            h_smooth=args.h_smooth,
            model=args.model,
            kali_root=args.kali_root,
            device=args.device,
        )
    except (
        PipelineError,
        FileExistsError,
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(manifest["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
