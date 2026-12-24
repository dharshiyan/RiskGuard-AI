
import numpy as np

from src.common import BoundingBox, Detection, Frame, TrackStatus
from src.tracking_engine import TrackingEngine


def create_frame(frame_id: int, camera_id: int) -> Frame:
    return Frame(
        frame_id=frame_id,
        camera_id=camera_id,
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
    print("\nTesting TrackingEngine...")

    engine = TrackingEngine()

    # Test 1: Register two cameras.
    engine.register_camera(camera_id=0)
    engine.register_camera(camera_id=1)

    assert engine.get_registered_cameras() == [0, 1]

    print("Test 1: Camera registration passed")

    # Test 2: Process Camera 0.
    camera0_tracks = engine.update(
        frame=create_frame(1, 0),
        detections=[create_detection()],
    )

    assert len(camera0_tracks) == 1

    camera0_track_id = camera0_tracks[0].track_id

    print("Test 2: Camera 0 tracking passed")

    # Test 3: Process Camera 1 independently.
    camera1_tracks = engine.update(
        frame=create_frame(1, 1),
        detections=[create_detection()],
    )

    assert len(camera1_tracks) == 1

    camera1_track_id = camera1_tracks[0].track_id

    assert camera1_tracks[0].camera_id == 1
    assert camera0_tracks[0].camera_id == 0

    # Both independent trackers should begin their own ID sequence.
    assert camera0_track_id == camera1_track_id

    print("Test 3: Independent camera tracking passed")

    # Test 4: Update Camera 0 without affecting Camera 1.
    camera0_tracks = engine.update(
        frame=create_frame(2, 0),
        detections=[create_detection(x=105)],
    )

    assert camera0_tracks[0].track_id == camera0_track_id
    assert camera0_tracks[0].hits == 2

    camera1_tracks = engine.get_active_tracks(camera_id=1)

    assert len(camera1_tracks) == 1
    assert camera1_tracks[0].hits == 1

    print("Test 4: Camera state isolation passed")

    # Test 5: Aggregate tracks from all cameras.
    all_tracks = engine.get_all_tracks()

    assert len(all_tracks) == 2

    assert {track.camera_id for track in all_tracks} == {0, 1}

    print("Test 5: Multi-camera track aggregation passed")

    # Test 6: Reset only Camera 0.
    engine.reset_camera(camera_id=0)

    assert len(engine.get_all_tracks(camera_id=0)) == 0
    assert len(engine.get_all_tracks(camera_id=1)) == 1

    print("Test 6: Individual camera reset passed")

    # Test 7: Reject an unregistered camera.
    try:
        engine.update(
            frame=create_frame(1, 2),
            detections=[create_detection()],
        )
        raise AssertionError("Unregistered camera was accepted")

    except ValueError:
        print("Test 7: Unregistered camera validation passed")

    # Test 8: Remove a registered camera.
    engine.unregister_camera(camera_id=0)

    assert engine.get_registered_cameras() == [1]

    print("Test 8: Camera unregistration passed")

    # Test 9: Reset all cameras.
    engine.reset()

    assert len(engine.get_all_tracks()) == 0

    print("Test 9: Global reset passed")

    print("\nAll TrackingEngine tests passed!")


if __name__ == "__main__":
    main()
