
import numpy as np

from src.common import (
    BoundingBox,
    Detection,
    Frame,
    TrackStatus,
)
from src.tracking_engine.bytetrack_adapter import ByteTrackAdapter
from src.tracking_engine.track_manager import TrackManager


def create_frame(frame_id: int) -> Frame:
    return Frame(
        frame_id=frame_id,
        camera_id=0,
        image=np.zeros((640, 640, 3), dtype=np.uint8),
    )


def create_detection(x: float = 100) -> Detection:
    return Detection(
        class_id=0,
        class_name="person",
        confidence=0.90,
        bbox=BoundingBox(
            x1=x,
            y1=100,
            x2=x + 100,
            y2=300,
        ),
    )


def main():

    print("\nTesting TrackManager...")

    adapter = ByteTrackAdapter(camera_id=0)
    manager = TrackManager(adapter)

    # Test 1: Create a new track.
    active = manager.update(
        create_frame(1),
        [create_detection()],
    )

    assert len(active) == 1

    track_id = active[0].track_id

    assert active[0].hits == 1
    assert active[0].status == TrackStatus.TRACKED

    print("Test 1: New track creation passed")

    # Test 2: Update the same track.
    active = manager.update(
        create_frame(2),
        [create_detection(x=105)],
    )

    assert len(active) == 1
    assert active[0].track_id == track_id
    assert active[0].hits == 2

    print("Test 2: Existing track update passed")

    # Test 3: Person temporarily disappears.
    active = manager.update(
        create_frame(3),
        [],
    )

    assert len(active) == 0

    lost = manager.get_lost_tracks()

    assert len(lost) == 1
    assert lost[0].track_id == track_id
    assert lost[0].missed_frames == 1

    print("Test 3: Lost track management passed")

    # Test 4: Person returns.
    active = manager.update(
        create_frame(4),
        [create_detection(x=110)],
    )

    assert len(active) == 1
    assert active[0].track_id == track_id
    assert active[0].status == TrackStatus.TRACKED
    assert active[0].hits == 3
    assert active[0].missed_frames == 0

    print("Test 4: Lost track reactivation passed")

    # Test 5: Wait until ByteTrack removes the lost track.
    for frame_id in range(5, 38):
        manager.update(
            create_frame(frame_id),
            [],
        )

    removed = manager.get_removed_tracks()

    assert len(removed) == 1
    assert removed[0].track_id == track_id
    assert removed[0].status == TrackStatus.REMOVED

    print("Test 5: Track removal passed")

    # Test 6: Reset manager.
    manager.reset()

    assert len(manager.get_all_tracks()) == 0

    print("Test 6: Track manager reset passed")

    print("\nAll TrackManager tests passed!")


if __name__ == "__main__":
    main()
