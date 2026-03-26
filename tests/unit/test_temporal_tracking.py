from src.detectors.temporal import build_ball_track, stabilize_hoop_track
from src.detectors.types import ProposalBox


def test_stabilize_hoop_track_keeps_dominant_cluster():
    proposals = [
        ProposalBox(frame_idx=1, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=2, bbox_xyxy=(50.5, 100.0, 70.5, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=2, bbox_xyxy=(400.0, 400.0, 420.0, 420.0), conf=0.95, label="hoop", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=3, bbox_xyxy=(51.0, 100.0, 71.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
    ]

    hoops = stabilize_hoop_track("demo", proposals, {"sample_stride": 1, "min_conf": 0.35})

    assert [item.frame_idx for item in hoops] == [1, 2, 3]
    assert hoops[1].bbox_xyxy[0] < 100.0


def test_stabilize_hoop_track_emits_dense_per_frame_rows():
    proposals = [
        ProposalBox(frame_idx=1, bbox_xyxy=(50.0, 100.0, 70.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=3, bbox_xyxy=(52.0, 100.0, 72.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
    ]

    hoops = stabilize_hoop_track("demo", proposals, {"sample_stride": 2, "min_conf": 0.35}, total_frames=5)

    assert [item.frame_idx for item in hoops] == [1, 2, 3, 4, 5]
    assert hoops[1].source == "stabilized"
    assert hoops[1].bbox_xyxy[0] == 51.0
    assert hoops[-1].bbox_xyxy == hoops[2].bbox_xyxy


def test_stabilize_hoop_track_respects_explicit_frame_indices():
    proposals = [
        ProposalBox(frame_idx=3, bbox_xyxy=(52.0, 100.0, 72.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
    ]

    hoops = stabilize_hoop_track("demo", proposals, {"sample_stride": 5, "min_conf": 0.35}, frame_indices=[3])

    assert [item.frame_idx for item in hoops] == [3]
    assert hoops[0].bbox_xyxy[0] == 52.0


def test_stabilize_hoop_track_backfills_from_frame_one_for_dense_mode():
    proposals = [
        ProposalBox(frame_idx=6, bbox_xyxy=(54.0, 100.0, 74.0, 110.0), conf=0.9, label="hoop", backend_name="mock", source="mock"),
    ]

    hoops = stabilize_hoop_track("demo", proposals, {"sample_stride": 5, "min_conf": 0.35}, total_frames=10)

    assert [item.frame_idx for item in hoops] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert all(item.bbox_xyxy == hoops[0].bbox_xyxy for item in hoops)


def test_build_ball_track_links_short_gap_and_emits_missing_when_needed():
    proposals = [
        ProposalBox(frame_idx=1, bbox_xyxy=(10.0, 10.0, 14.0, 14.0), conf=0.95, label="sports ball", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=2, bbox_xyxy=(16.0, 12.0, 20.0, 16.0), conf=0.92, label="sports ball", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=4, bbox_xyxy=(28.0, 16.0, 32.0, 20.0), conf=0.90, label="sports ball", backend_name="mock", source="mock"),
    ]

    balls = build_ball_track(
        "demo",
        proposals,
        {
            "top_k": 8,
            "min_conf": 0.10,
            "max_speed_px": 20.0,
            "max_accel_px": 20.0,
            "max_gap_frames": 1,
            "radius_px_range": [1.0, 8.0],
        },
    )

    assert [item.frame_idx for item in balls] == [1, 2, 3, 4]
    assert balls[2].source == "interpolated"
    assert balls[3].source in {"linked", "detected"}


def test_build_ball_track_interpolates_across_multi_frame_gap_within_limit():
    proposals = [
        ProposalBox(frame_idx=1, bbox_xyxy=(0.0, 0.0, 4.0, 4.0), conf=0.95, label="sports ball", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=4, bbox_xyxy=(6.0, 6.0, 10.0, 10.0), conf=0.90, label="sports ball", backend_name="mock", source="mock"),
    ]

    balls = build_ball_track(
        "demo",
        proposals,
        {
            "top_k": 8,
            "min_conf": 0.10,
            "max_speed_px": 20.0,
            "max_accel_px": 20.0,
            "max_gap_frames": 2,
            "radius_px_range": [1.0, 8.0],
        },
    )

    assert [item.frame_idx for item in balls] == [1, 2, 3, 4]
    assert [item.source for item in balls] == ["detected", "interpolated", "interpolated", "linked"]
    assert (balls[1].x, balls[1].y) == (4.0, 4.0)
    assert (balls[2].x, balls[2].y) == (6.0, 6.0)


def test_build_ball_track_keeps_longer_gaps_missing():
    proposals = [
        ProposalBox(frame_idx=1, bbox_xyxy=(0.0, 0.0, 4.0, 4.0), conf=0.95, label="sports ball", backend_name="mock", source="mock"),
        ProposalBox(frame_idx=5, bbox_xyxy=(8.0, 8.0, 12.0, 12.0), conf=0.90, label="sports ball", backend_name="mock", source="mock"),
    ]

    balls = build_ball_track(
        "demo",
        proposals,
        {
            "top_k": 8,
            "min_conf": 0.10,
            "max_speed_px": 20.0,
            "max_accel_px": 20.0,
            "max_gap_frames": 2,
            "radius_px_range": [1.0, 8.0],
        },
    )

    assert [item.frame_idx for item in balls] == [1, 2, 3, 4, 5]
    assert [item.source for item in balls] == ["detected", "missing", "missing", "missing", "detected"]
