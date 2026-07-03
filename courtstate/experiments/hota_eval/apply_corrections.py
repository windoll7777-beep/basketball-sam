"""Phase 2 — 把 corrections.csv 应用到 gt_draft.txt,产出 gt_corrected.txt。

CSV header:
    action,frame,id,start_frame,end_frame,from_id,to_id

Rows:
    swap_range,,,start_frame,end_frame,from_id,to_id
    drop_frame,frame,id,,,,

Env:
    CORR_IN    input gt_draft.txt
    CORR_CSV   corrections.csv
    CORR_OUT   output gt_corrected.txt
    CORR_SELFTEST=1  run built-in assert self-check
"""
from __future__ import annotations

import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path

IN = Path(os.environ.get("CORR_IN", "/tmp/hota_annot/gt_draft.txt"))
CSV_PATH = Path(os.environ.get("CORR_CSV", "/tmp/hota_annot/corrections.csv"))
OUT = Path(os.environ.get("CORR_OUT", "/tmp/hota_annot/gt_corrected.txt"))
SELFTEST = os.environ.get("CORR_SELFTEST", "0") in {"1", "true", "True"}


@dataclass(frozen=True)
class MotRow:
    frame: int
    obj_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float
    cls: int
    vis: float

    @classmethod
    def from_line(cls, line: str) -> "MotRow":
        parts = line.strip().split(",")
        if len(parts) != 9:
            raise ValueError(f"bad MOT row: {line.rstrip()}")
        return cls(
            frame=int(parts[0]),
            obj_id=int(parts[1]),
            x=float(parts[2]),
            y=float(parts[3]),
            w=float(parts[4]),
            h=float(parts[5]),
            conf=float(parts[6]),
            cls=int(float(parts[7])),
            vis=float(parts[8]),
        )

    def to_line(self) -> str:
        return (
            f"{self.frame},{self.obj_id},{self.x:.2f},{self.y:.2f},{self.w:.2f},"
            f"{self.h:.2f},{self.conf:.4f},{self.cls},{self.vis:g}\n"
        )


@dataclass(frozen=True)
class Correction:
    action: str
    frame: str
    obj_id: str
    start_frame: str
    end_frame: str
    from_id: str
    to_id: str


def load_rows(path: Path) -> list[MotRow]:
    rows: list[MotRow] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(MotRow.from_line(line))
    return rows


def load_corrections(path: Path) -> list[Correction]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows: list[Correction] = []
        for row in reader:
            action = (row.get("action") or "").strip()
            if not action:
                continue
            rows.append(
                Correction(
                    action=action,
                    frame=(row.get("frame") or row.get("arg1") or "").strip(),
                    obj_id=(row.get("id") or row.get("arg2") or "").strip(),
                    start_frame=(row.get("start_frame") or row.get("arg1") or "").strip(),
                    end_frame=(row.get("end_frame") or row.get("arg2") or "").strip(),
                    from_id=(row.get("from_id") or row.get("arg3") or "").strip(),
                    to_id=(row.get("to_id") or row.get("arg4") or "").strip(),
                )
            )
    return rows


def apply_one(rows: list[MotRow], correction: Correction) -> list[MotRow]:
    if correction.action == "swap_range":
        start_frame = int(correction.start_frame)
        end_frame = int(correction.end_frame)
        from_id = int(correction.from_id)
        to_id = int(correction.to_id)
        return [
            row
            if not (start_frame <= row.frame <= end_frame and row.obj_id == from_id)
            else MotRow(
                frame=row.frame,
                obj_id=to_id,
                x=row.x,
                y=row.y,
                w=row.w,
                h=row.h,
                conf=row.conf,
                cls=row.cls,
                vis=row.vis,
            )
            for row in rows
        ]
    if correction.action == "drop_frame":
        frame = int(correction.frame)
        obj_id = int(correction.obj_id)
        return [row for row in rows if not (row.frame == frame and row.obj_id == obj_id)]
    raise ValueError(f"unsupported action: {correction.action}")


def apply_all(rows: list[MotRow], corrections: list[Correction]) -> list[MotRow]:
    out = rows
    for correction in corrections:
        out = apply_one(out, correction)
    return out


def write_rows(path: Path, rows: list[MotRow]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(row.to_line())


def _self_check() -> None:
    rows = [
        MotRow(1, 10, 0.0, 0.0, 1.0, 1.0, -1.0, 1, 1.0),
        MotRow(2, 10, 0.0, 0.0, 1.0, 1.0, -1.0, 1, 1.0),
        MotRow(2, 20, 1.0, 1.0, 2.0, 2.0, -1.0, 1, 1.0),
        MotRow(3, 10, 0.0, 0.0, 1.0, 1.0, -1.0, 1, 1.0),
    ]
    out = apply_all(
        rows,
        [
            Correction("swap_range", "", "", "2", "3", "10", "99"),
            Correction("drop_frame", "2", "20", "", "", "", ""),
        ],
    )
    assert [row.obj_id for row in out] == [10, 99, 99]
    assert [row.frame for row in out] == [1, 2, 3]


def main() -> int:
    if SELFTEST:
        _self_check()
        print("self-check passed", flush=True)
        return 0
    if not IN.exists():
        print(f"gt_draft not found: {IN}", file=sys.stderr, flush=True)
        return 1

    rows = load_rows(IN)
    corrections = load_corrections(CSV_PATH)
    out_rows = apply_all(rows, corrections)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_rows(OUT, out_rows)
    print(
        f"applied corrections={len(corrections)} rows_in={len(rows)} rows_out={len(out_rows)} -> {OUT}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
