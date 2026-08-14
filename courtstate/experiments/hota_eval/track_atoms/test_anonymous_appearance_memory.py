import numpy as np

from anonymous_appearance_memory import AnonymousAppearanceMemory


def _descriptor(index: int) -> np.ndarray:
    value = np.zeros(8, dtype=np.float32); value[index] = 1.0; return value


def test_clean_multiframe_samples_build_reference() -> None:
    memory = AnonymousAppearanceMemory(minimum_reference_samples=3)
    assert memory.assess(_descriptor(0), clean=True).status == "warming"
    assert memory.assess(_descriptor(0), clean=True).status == "warming"
    assert memory.assess(_descriptor(0), clean=True).status == "stable"
    assert memory.reference() is not None


def test_contaminated_frame_never_updates_memory() -> None:
    memory = AnonymousAppearanceMemory(minimum_reference_samples=2)
    memory.assess(_descriptor(0), clean=True); memory.assess(_descriptor(0), clean=True)
    result = memory.assess(_descriptor(1), clean=False)
    assert result.status == "frozen_contaminated" and result.memory_updated is False
    assert memory.reference()[0] == 1.0


def test_large_clean_change_is_conflict_not_new_memory() -> None:
    memory = AnonymousAppearanceMemory(minimum_reference_samples=2, change_threshold=.4)
    memory.assess(_descriptor(0), clean=True); memory.assess(_descriptor(0), clean=True)
    result = memory.assess(_descriptor(1), clean=True)
    assert result.status == "appearance_conflict"
    assert result.memory_updated is False and result.distance == 1.0


def test_missing_descriptor_remains_unavailable() -> None:
    result = AnonymousAppearanceMemory().assess(None, clean=True)
    assert result.status == "unavailable" and result.distance is None

