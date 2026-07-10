"""Phase D.2 — 关联 synthetic tests（prd acceptance）。

覆盖：同 shot 互斥、时间顺序、速度越界、遮挡恢复、ambiguous。
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from associate_global_motion import edge_cost


def t_same_shot_no_edge() -> None:
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 100, "cy_last": 100, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 1, "start_frame": 101, "cx_first": 105, "cy_first": 100}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "same_shot" in reasons, f"same_shot not rejected: {cost} {reasons}"


def t_time_order() -> None:
    a = {"shot_id": 1, "end_frame": 200, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 150, "cx_first": 0, "cy_first": 0}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "time_order" in reasons, f"time_order not rejected: {cost} {reasons}"


def t_velocity_exceed() -> None:
    # gap=4 帧（0.16s），位移 1000px → 6250 px/s，超 VEL_MAX
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 104, "cx_first": 1000, "cy_first": 0}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "velocity_exceed" in reasons, f"velocity not rejected: {cost} {reasons}"


def t_gap_too_large() -> None:
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 1000, "cx_first": 0, "cy_first": 0}
    cost, reasons = edge_cost(a, b)
    assert cost is None and "gap_too_large" in reasons, f"gap not rejected: {cost} {reasons}"


def t_occlusion_recovery_ok() -> None:
    # 遮挡恢复：gap=10 帧，小位移，速度正常 → 应连
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 100, "cy_last": 100, "vx_px": 5, "vy_px": 0}
    b = {"shot_id": 1 + 1, "start_frame": 110, "cx_first": 102, "cy_first": 100}
    cost, reasons = edge_cost(a, b)
    assert cost is not None, f"valid edge rejected: {reasons}"
    assert cost < 0.5, f"cost too high for valid edge: {cost}"


def t_ambiguous_high_cost() -> None:
    # 高 cost 但不违反 hard constraint（大外推误差）→ 连但 cost 高
    a = {"shot_id": 1, "end_frame": 100, "cx_last": 0, "cy_last": 0, "vx_px": 0, "vy_px": 0}
    b = {"shot_id": 2, "start_frame": 110, "cx_first": 150, "cy_first": 150}
    cost, reasons = edge_cost(a, b)
    assert cost is not None and cost > 0.5, f"expected high cost: {cost}"


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("t_") and callable(v)]
    for t in tests:
        try:
            t()
            print(f"[OK] {t.__name__}", flush=True)
        except AssertionError as e:
            print(f"[FAIL] {t.__name__}: {e}", flush=True)
            return 1
    print("all passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
