from __future__ import annotations


def smooth_single_frame_owner_gaps(owner_ids: list[int | None], *, max_gap_frames: int) -> list[int | None]:
    if max_gap_frames < 1:
        return owner_ids

    smoothed = list(owner_ids)
    for idx in range(1, len(owner_ids) - 1):
        if owner_ids[idx] is not None:
            continue
        left_owner = owner_ids[idx - 1]
        right_owner = owner_ids[idx + 1]
        if left_owner is not None and left_owner == right_owner:
            smoothed[idx] = left_owner
    return smoothed
