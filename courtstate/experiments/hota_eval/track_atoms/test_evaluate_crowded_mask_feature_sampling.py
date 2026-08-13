import numpy as np

from evaluate_crowded_mask_feature_sampling import distance, hsv_histogram


def test_mask_excludes_neighbor_colour() -> None:
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    frame[:, :10] = (0, 0, 255); frame[:, 10:] = (255, 0, 0)
    red = np.zeros((20, 20), dtype=bool); red[:, :10] = True
    blue = np.zeros((20, 20), dtype=bool); blue[:, 10:] = True
    bbox = [0, 0, 20, 20]
    assert distance(hsv_histogram(frame, bbox, red), hsv_histogram(frame, bbox, blue)) > 0.9
    assert distance(hsv_histogram(frame, bbox, None), hsv_histogram(frame, bbox, None)) == 0.0
