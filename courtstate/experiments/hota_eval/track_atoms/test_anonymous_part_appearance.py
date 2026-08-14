import numpy as np

from anonymous_part_appearance import AnonymousPartAppearance, two_track_assignment_margin, visible_part_descriptors


def test_mask_excludes_neighbor_pixels_from_parts() -> None:
    image = np.zeros((100, 40, 3), dtype=np.uint8); image[:, :20] = (0, 0, 255); image[:, 20:] = (255, 0, 0)
    mask = np.zeros((100, 40), dtype=bool); mask[:, :20] = True
    descriptors = visible_part_descriptors(image, (0, 0, 40, 100), mask, minimum_pixels=20)
    assert all(descriptors[part] is not None for part in descriptors)


def test_two_parts_for_three_frames_are_required() -> None:
    model = AnonymousPartAppearance(consecutive_conflicts=3)
    base = {p: np.eye(1, 96, 0, dtype=np.float32).reshape(-1) for p in ("head", "torso", "lower")}
    changed = {p: np.eye(1, 96, 1 if p != "lower" else 0, dtype=np.float32).reshape(-1) for p in base}
    for _ in range(5): model.assess(base, clean=True)
    assert model.assess(changed, clean=True).status == "conflict_warming"
    assert model.assess(changed, clean=True).status == "conflict_warming"
    assert model.assess(changed, clean=True).status == "appearance_conflict"


def test_contaminated_parts_freeze_without_conflict_promotion() -> None:
    model = AnonymousPartAppearance(consecutive_conflicts=1)
    base = {p: np.eye(1, 96, 0, dtype=np.float32).reshape(-1) for p in ("head", "torso", "lower")}
    for _ in range(5): model.assess(base, clean=True)
    changed = {p: np.eye(1, 96, 1, dtype=np.float32).reshape(-1) for p in base}
    result = model.assess(changed, clean=False)
    assert result.status == "frozen_contaminated" and result.memory_updated is False


def test_two_track_assignment_detects_swap_with_margin() -> None:
    def parts(index: int) -> dict[str, np.ndarray]:
        value = np.eye(1, 96, index, dtype=np.float32).reshape(-1)
        return {part: value for part in ("head", "torso", "lower")}
    result = two_track_assignment_margin(parts(0), parts(1), parts(1), parts(0))
    assert result == ("swap", 2.0)
