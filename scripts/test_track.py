
from datetime import datetime, timedelta

from src.common import BoundingBox, Detection
from src.common.track import Track, TrackStatus


def main():

    print("\n===== TRACK MODEL TEST =====")

    timestamp = datetime(2026, 12, 18, 8, 0, 0)

    # 1. Create initial detection
    detection = Detection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bbox=BoundingBox(100, 150, 300, 500),
    )

    # 2. Create a track
    track = Track(
        track_id=1,
        camera_id=0,
        bbox=detection.bbox,
        confidence=detection.confidence,
        class_id=detection.class_id,
        class_name=detection.class_name,
        frame_id=1,
        first_seen=timestamp,
        last_seen=timestamp,
    )

    assert track.track_id == 1
    assert track.status == TrackStatus.TRACKED
    assert track.is_active

    print("1. Track creation: PASSED")

    # 3. Update using a new detection
    new_detection = Detection(
        class_id=0,
        class_name="person",
        confidence=0.97,
        bbox=BoundingBox(120, 160, 320, 510),
    )

    next_timestamp = timestamp + timedelta(seconds=1)

    track.update_from_detection(
        new_detection,
        frame_id=2,
        timestamp=next_timestamp,
    )

    assert track.frame_id == 2
    assert track.hits == 2
    assert track.confidence == 0.97
    assert track.status == TrackStatus.TRACKED

    print("2. Track update: PASSED")

    # 4. Mark track as lost
    track.mark_missed()

    assert track.status == TrackStatus.LOST
    assert track.missed_frames == 1
    assert not track.is_active

    print("3. Lost track handling: PASSED")

    # 5. Recover the lost track
    track.update_from_detection(
        new_detection,
        frame_id=4,
        timestamp=timestamp + timedelta(seconds=3),
    )

    assert track.status == TrackStatus.TRACKED
    assert track.missed_frames == 0
    assert track.hits == 3

    print("4. Track recovery: PASSED")

    # 6. Remove track
    track.mark_removed()

    assert track.status == TrackStatus.REMOVED
    assert not track.is_active

    print("5. Track removal: PASSED")

    # 7. Check duration
    assert track.duration_seconds == 3.0

    print("6. Track duration: PASSED")

    print("\nAll Track model tests passed!")


if __name__ == "__main__":
    main()
