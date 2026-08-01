from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from run_court_space_pipeline import (
    DEFAULT_RUNNERS,
    PipelineError,
    _assert_motion_only,
    aggregate_player_court_tracks,
    main,
    run_pipeline,
    sha256_file,
    validate_tracklets,
    write_jsonl,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def make_tracklets(root: Path, rows: list[dict] | None = None) -> Path:
    if rows is None:
        rows = [
            {
                "shot_id": 0,
                "tracklet_id": 1,
                "frame_idx": frame,
                "obj_id": 1,
                "cls": "player",
                "x1": 10,
                "y1": 20,
                "x2": 60,
                "y2": 120,
                "score": 0.9,
            }
            for frame in (100, 101, 102)
        ] + [
            {
                "shot_id": 1,
                "tracklet_id": 1,
                "frame_idx": frame,
                "obj_id": 1,
                "cls": "player",
                "x1": 12,
                "y1": 22,
                "x2": 62,
                "y2": 122,
                "score": 0.9,
            }
            for frame in (200, 201)
        ]
    path = root / "tracklets.jsonl"
    write_jsonl(path, rows)
    return path


def make_assets(root: Path) -> tuple[Path, Path, Path]:
    video = root / "video.mp4"
    video.write_bytes(b"fake-video")
    model = root / "model.pth"
    model.write_bytes(b"fake-kali-weights")
    kali_root = root / "kali"
    kali_root.mkdir(exist_ok=True)
    return video, model, kali_root


def stub_runners(tracklet_rows: list[dict]) -> dict:
    """写入合同合法输出的微型 stage stub;不碰 cv2/kali/视频。"""

    def shots(env: dict[str, str]) -> None:
        rows = [
            {"shot_id": sid, "start_frame": 0, "end_frame": 999, "kind": "live"}
            for sid in sorted({row["shot_id"] for row in tracklet_rows})
        ]
        write_jsonl(Path(env["SHOT_OUT"]), rows)

    def court_project(env: dict[str, str]) -> None:
        h_smooth = env.get("CP_H_SMOOTH") == "1"
        out = []
        for row in tracklet_rows:
            record = {
                **row,
                "court_x": 100.0 + row["frame_idx"],
                "court_y": 200.0,
                "court_region": "inside",
            }
            if h_smooth:
                record["h_source"] = "sampled"
            out.append(record)
        write_jsonl(Path(env["CP_OUT"]), out)
        write_jsonl(
            Path(env["CP_H_OUT"]),
            [
                {"shot_id": sid, "H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
                for sid in sorted({row["shot_id"] for row in tracklet_rows})
            ],
        )

    def summary(env: dict[str, str]) -> None:
        keys = sorted({(row["shot_id"], row["tracklet_id"]) for row in tracklet_rows})
        write_jsonl(
            Path(env["TS_OUT"]),
            [
                {
                    "tracklet_key": f"{sid}:{tid}",
                    "shot_id": sid,
                    "tracklet_id": tid,
                    "start_frame": 0,
                    "end_frame": 1,
                }
                for sid, tid in keys
            ],
        )

    def associate(env: dict[str, str]) -> None:
        out_dir = Path(env["ASSOC_OUT_DIR"])
        keys = sorted({(row["shot_id"], row["tracklet_id"]) for row in tracklet_rows})
        gid = {key: index + 1 for index, key in enumerate(keys)}
        write_jsonl(
            out_dir / "tracks_global.jsonl",
            [
                {"tracklet_key": f"{sid}:{tid}", "global_id": gid[(sid, tid)]}
                for sid, tid in keys
            ],
        )
        # 与真实 associate 一致:逐行透传 ASSOC_TRACKLETS(court 输出),补 global_id
        court_rows = read_jsonl(Path(env["ASSOC_TRACKLETS"]))
        write_jsonl(
            out_dir / "tracks_associated.jsonl",
            [
                {**row, "global_id": gid[(row["shot_id"], row["tracklet_id"])]}
                for row in court_rows
            ],
        )

    return {
        "shots": shots,
        "court_project": court_project,
        "tracklet_summary": summary,
        "associate": associate,
    }


def run(root: Path, output: Path, runners: dict, **overrides) -> dict:
    video, model, kali_root = make_assets(root)
    tracklets = overrides.pop("tracklets", None) or make_tracklets(root)
    return run_pipeline(
        video=video,
        tracklets=tracklets,
        output_dir=output,
        model=model,
        kali_root=kali_root,
        runners=runners,
        **overrides,
    )


def test_full_stub_chain_and_checksum_chain(tmp_path: Path) -> None:
    tracklets = make_tracklets(tmp_path)
    runners = stub_runners(read_jsonl(tracklets))
    output = tmp_path / "out"
    manifest = run(tmp_path, output, runners, tracklets=tracklets)
    assert [stage["name"] for stage in manifest["stages"]] == [
        "shots",
        "court_project",
        "tracklet_summary",
        "associate",
        "aggregate",
    ]
    assert manifest["motion_only"] is True
    assert manifest["summary"]["identities"] == 2
    assert manifest["summary"]["rows"] == 5
    # checksum 链:每个 stage 的输入/输出 sha 必须等于实际文件内容
    for stage in manifest["stages"]:
        for binding in list(stage["inputs"].values()) + list(stage["outputs"].values()):
            path = Path(binding["path"])
            if not path.is_absolute():
                path = output / path
            assert binding["sha256"] == sha256_file(path), stage["name"]
    # court_project 的输入必须绑定原始 tracklets
    project = manifest["stages"][1]
    assert project["inputs"]["tracklets"]["sha256"] == sha256_file(tracklets)
    tracks = read_jsonl(output / "05-aggregate" / "player_court_tracks.jsonl")
    assert [(r["global_id"], r["shot_id"], r["frame_idx"]) for r in tracks] == [
        (1, 0, 100),
        (1, 0, 101),
        (1, 0, 102),
        (2, 1, 200),
        (2, 1, 201),
    ]
    assert all("h_source" not in row for row in tracks)  # 未开平滑无 provenance


def test_h_smooth_passthrough_provenance(tmp_path: Path) -> None:
    tracklets = make_tracklets(tmp_path)
    runners = stub_runners(read_jsonl(tracklets))
    output = tmp_path / "out"
    manifest = run(tmp_path, output, runners, tracklets=tracklets, h_smooth=True)
    assert manifest["h_smoothing"] is True
    project = manifest["stages"][1]
    assert project["env"].get("CP_H_SMOOTH") == "1"
    tracks = read_jsonl(output / "05-aggregate" / "player_court_tracks.jsonl")
    assert {row["h_source"] for row in tracks} == {"sampled"}


def test_tracklets_contract_violation_stops_before_stages(tmp_path: Path) -> None:
    video, model, kali_root = make_assets(tmp_path)
    bad_rows = [
        {"shot_id": 0, "tracklet_id": 1, "frame_idx": 1, "cls": "player"},  # 缺 bbox
    ]
    tracklets = make_tracklets(tmp_path, bad_rows)
    output = tmp_path / "out"
    with pytest.raises(PipelineError, match="misses required fields"):
        run(tmp_path, output, stub_runners(bad_rows), tracklets=tracklets)
    assert not output.exists()  # 不进 stage 1
    dup_rows = [
        {
            "shot_id": 0,
            "tracklet_id": 1,
            "frame_idx": 1,
            "obj_id": 1,
            "cls": "player",
            "x1": 0,
            "y1": 0,
            "x2": 1,
            "y2": 2,
            "score": 0.5,
        }
    ] * 2
    with pytest.raises(PipelineError, match="duplicate"):
        validate_tracklets(dup_rows)


def test_stage_output_schema_violation_stops_pipeline(tmp_path: Path) -> None:
    tracklets = make_tracklets(tmp_path)
    rows = read_jsonl(tracklets)
    runners = stub_runners(rows)

    def bad_court_project(env: dict[str, str]) -> None:
        # 缺 court_x/court_y/court_region 字段
        write_jsonl(Path(env["CP_OUT"]), [dict(row) for row in rows])
        write_jsonl(
            Path(env["CP_H_OUT"]), [{"shot_id": 0, "H": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}]
        )

    runners["court_project"] = bad_court_project
    output = tmp_path / "out"
    with pytest.raises(PipelineError, match="court_project output row 0 misses"):
        run(tmp_path, output, runners, tracklets=tracklets)
    # 停在 court_project:后续 stage 目录不得产生
    assert not (output / "03-tracklet-summary").exists()
    assert not (output / "run_manifest.json").exists()


def test_all_null_homography_fails_closed(tmp_path: Path) -> None:
    tracklets = make_tracklets(tmp_path)
    rows = read_jsonl(tracklets)
    runners = stub_runners(rows)

    def null_court_project(env: dict[str, str]) -> None:
        write_jsonl(
            Path(env["CP_OUT"]),
            [
                {**row, "court_x": None, "court_y": None, "court_region": "unknown"}
                for row in rows
            ],
        )
        write_jsonl(
            Path(env["CP_H_OUT"]),
            [{"shot_id": 0, "H": None}, {"shot_id": 1, "H": None}],
        )

    runners["court_project"] = null_court_project
    with pytest.raises(PipelineError, match="no usable homography"):
        run(tmp_path, tmp_path / "out", runners, tracklets=tracklets)


def test_missing_kali_assets_fail_closed(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"fake")
    tracklets = make_tracklets(tmp_path)
    runners = stub_runners(read_jsonl(tracklets))
    with pytest.raises(PipelineError, match="Kali model asset is missing"):
        run_pipeline(
            video=video,
            tracklets=tracklets,
            output_dir=tmp_path / "out",
            model=tmp_path / "no-model.pth",
            kali_root=tmp_path / "kali",
            runners=runners,
        )


def test_output_dir_exists_refused(tmp_path: Path) -> None:
    tracklets = make_tracklets(tmp_path)
    runners = stub_runners(read_jsonl(tracklets))
    output = tmp_path / "out"
    run(tmp_path, output, runners, tracklets=tracklets)
    with pytest.raises(FileExistsError):
        run(tmp_path, output, runners, tracklets=tracklets)
    assert main(
        [
            "--video",
            str(tmp_path / "video.mp4"),
            "--tracklets",
            str(tracklets),
            "--output-dir",
            str(output),
        ]
    ) == 2


def test_double_run_byte_identical(tmp_path: Path) -> None:
    tracklets = make_tracklets(tmp_path)
    runners = stub_runners(read_jsonl(tracklets))
    first = tmp_path / "out-v1"
    second = tmp_path / "out-v2"
    run(tmp_path, first, runners, tracklets=tracklets)
    run(tmp_path, second, runners, tracklets=tracklets)
    assert (first / "run_manifest.json").read_bytes() == (
        second / "run_manifest.json"
    ).read_bytes()
    assert (first / "05-aggregate" / "player_court_tracks.jsonl").read_bytes() == (
        second / "05-aggregate" / "player_court_tracks.jsonl"
    ).read_bytes()


def test_motion_only_guard(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="motion-only"):
        _assert_motion_only({"ASSOC_USE_APP": "1"}, "associate")
    with pytest.raises(PipelineError, match="motion-only"):
        _assert_motion_only({"CP_REID_MODEL": "x"}, "court_project")
    # 正常 stage env 不得含 appearance/ReID 类开关
    tracklets = make_tracklets(tmp_path)
    runners = stub_runners(read_jsonl(tracklets))
    manifest = run(tmp_path, tmp_path / "out", runners, tracklets=tracklets)
    for stage in manifest["stages"]:
        for key in stage["env"]:
            upper = key.upper()
            assert "APPEARANCE" not in upper
            assert "REID" not in upper
            assert "_APP" not in upper
    # 默认 runners 走同一守卫
    assert set(DEFAULT_RUNNERS) == {
        "shots",
        "court_project",
        "tracklet_summary",
        "associate",
    }


def test_shots_provided_binding_and_unknown_shot(tmp_path: Path) -> None:
    tracklets = make_tracklets(tmp_path)
    shots = tmp_path / "shots.jsonl"
    write_jsonl(
        shots,
        [
            {"shot_id": 0, "start_frame": 0, "end_frame": 150, "kind": "live"},
            {"shot_id": 1, "start_frame": 151, "end_frame": 300, "kind": "live"},
        ],
    )
    runners = stub_runners(read_jsonl(tracklets))
    manifest = run(tmp_path, tmp_path / "out", runners, tracklets=tracklets, shots=shots)
    stage = manifest["stages"][0]
    assert stage["status"] == "provided"
    assert stage["inputs"]["shots"]["sha256"] == sha256_file(shots)
    # tracklets 引用 shots 之外的 shot_id -> fail-closed
    bad_shots = tmp_path / "bad-shots.jsonl"
    write_jsonl(
        bad_shots, [{"shot_id": 0, "start_frame": 0, "end_frame": 150, "kind": "live"}]
    )
    with pytest.raises(PipelineError, match="absent from shots"):
        run(
            tmp_path,
            tmp_path / "out-2",
            runners,
            tracklets=tracklets,
            shots=bad_shots,
        )


def test_aggregate_unassigned_rows_counted() -> None:
    rows = [
        {"global_id": 2, "shot_id": 1, "tracklet_id": 1, "frame_idx": 5, "court_x": 1.0, "court_y": 2.0, "court_region": "inside"},
        {"global_id": 1, "shot_id": 0, "tracklet_id": 1, "frame_idx": 3, "court_x": None, "court_y": None, "court_region": "unknown"},
        {"shot_id": 0, "tracklet_id": 9, "frame_idx": 4, "court_x": None, "court_y": None, "court_region": "unknown"},
    ]
    out, stats = aggregate_player_court_tracks(rows)
    assert [row["global_id"] for row in out] == [1, 2]
    assert stats == {"identities": 2, "rows": 2, "unassigned_rows": 1}


def test_cli_exit_codes(tmp_path: Path) -> None:
    assert main(["--video", str(tmp_path / "missing.mp4"), "--tracklets", str(tmp_path / "t.jsonl"), "--output-dir", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
