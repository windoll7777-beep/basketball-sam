from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TextIO


@dataclass(frozen=True)
class TrackRecord:
    frame_idx: int
    obj_id: int
    cls: str
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def to_json(self) -> dict:
        return {
            "frame_idx": int(self.frame_idx),
            "obj_id": int(self.obj_id),
            "cls": self.cls,
            "cx": float(self.cx),
            "cy": float(self.cy),
            "x1": int(self.x1),
            "y1": int(self.y1),
            "x2": int(self.x2),
            "y2": int(self.y2),
            "area": int(self.area),
            "score": float(self.score),
        }


def write_track_record(f: TextIO, rec: TrackRecord) -> None:
    f.write(json.dumps(rec.to_json(), ensure_ascii=False) + "\n")
