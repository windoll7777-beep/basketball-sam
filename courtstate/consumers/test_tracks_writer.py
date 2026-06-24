from pathlib import Path
from tempfile import TemporaryDirectory

from tracks_writer import TrackRecord, write_track_record
from sam3_tracker import load_tracks


def test_write_track_record_is_sam3_compatible() -> None:
    with TemporaryDirectory() as td:
        path = Path(td) / "tracks.jsonl"
        with path.open("w") as f:
            write_track_record(
                f,
                TrackRecord(
                    frame_idx=3,
                    obj_id=7,
                    cls="player",
                    x1=10,
                    y1=20,
                    x2=30,
                    y2=60,
                    score=0.9,
                ),
            )

        dets = load_tracks(path)
        assert len(dets) == 1
        assert dets[0].frame_idx == 3
        assert dets[0].obj_id == 7
        assert dets[0].cls == "player"
        assert dets[0].cx == 20.0
        assert dets[0].cy == 40.0
        assert dets[0].area == 800
        assert dets[0].score == 0.9


if __name__ == "__main__":
    test_write_track_record_is_sam3_compatible()
    print("OK")
