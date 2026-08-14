from detect_sam_fast_tracklet_switches import FastTrackletMatch, detect_fast_tracklet_switches


def rows(values):
    return [FastTrackletMatch(frame, owner, iou) for frame, owner, iou in values]


def test_persistent_new_tracklet_cuts_at_first_supported_frame() -> None:
    matches = rows(
        [(frame, 4, .8) for frame in range(1, 8)]
        + [(8, None, 0)]
        + [(frame, 20, .7) for frame in range(9, 15)]
    )
    result = detect_fast_tracklet_switches(matches, lookahead_frames=8)
    assert [(row.frame_idx, row.previous_tracklet_id, row.new_tracklet_id) for row in result] == [(9, 4, 20)]


def test_single_frame_wrong_owner_does_not_cut() -> None:
    matches = rows([(frame, 4, .8) for frame in range(1, 8)] + [(8, 20, .7)] + [(frame, 4, .8) for frame in range(9, 15)])
    assert detect_fast_tracklet_switches(matches) == []


def test_low_iou_and_missing_frames_are_not_new_owners() -> None:
    matches = rows([(frame, 4, .8) for frame in range(1, 7)] + [(7, 20, .2), (8, None, 0), (9, 20, .3)])
    assert detect_fast_tracklet_switches(matches) == []


def test_unstable_prefix_cannot_establish_an_owner() -> None:
    matches = rows([(1, 4, .8), (2, 20, .8), (3, 4, .8), (4, 20, .8), (5, 4, .8)])
    assert detect_fast_tracklet_switches(matches) == []
