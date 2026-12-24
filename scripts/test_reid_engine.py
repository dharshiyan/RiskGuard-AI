
from datetime import datetime

import numpy as np

from src.common import BoundingBox, Frame, Track, TrackStatus
from src.reid_engine.reid_engine import ReIDEngine
from src.reid_engine.identity_gallery import IdentityGallery


class MockFeatureExtractor:
    """Return predefined appearance features for integration testing."""

    def __init__(self):
        self.features = []

    def extract(self, crops):
        assert len(crops) == len(self.features)
        return np.asarray(self.features, dtype=np.float32)


def create_track(camera_id, track_id, frame_id, timestamp, class_name="person"):
    return Track(
        track_id=track_id,
        camera_id=camera_id,
        bbox=BoundingBox(10, 10, 100, 200),
        confidence=0.95,
        class_id=0 if class_name == "person" else 2,
        class_name=class_name,
        frame_id=frame_id,
        first_seen=timestamp,
        last_seen=timestamp,
        hits=1,
        missed_frames=0,
        status=TrackStatus.TRACKED,
    )


def run_tests():
    print("Testing ReIDEngine...")

    feature_extractor = MockFeatureExtractor()
    gallery = IdentityGallery()

    engine = ReIDEngine(
        feature_extractor=feature_extractor,
        gallery=gallery,
    )

    timestamp = datetime(2026, 12, 22, 10, 0, 0)
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    # Test 1: Process one person and create an identity.
    frame = Frame(1, 0, image, timestamp)
    track = create_track(0, 1, 1, timestamp)

    feature_extractor.features = [[1.0, 0.0, 0.0]]

    assignments = engine.process(frame, [track])

    assert (0, 1) in assignments
    assert assignments[(0, 1)]["identity_id"] == 1
    assert assignments[(0, 1)]["is_new"] is True

    print("Test 1: Initial identity processing passed")

    # Test 2: Match the same person from another camera.
    timestamp_2 = datetime(2026, 12, 22, 10, 0, 5)
    frame_2 = Frame(1, 1, image, timestamp_2)
    track_2 = create_track(1, 1, 1, timestamp_2)

    feature_extractor.features = [[1.0, 0.0, 0.0]]

    assignments_2 = engine.process(frame_2, [track_2])

    assert assignments_2[(1, 1)]["identity_id"] == 1
    assert assignments_2[(1, 1)]["is_new"] is False

    print("Test 2: Cross-camera identity integration passed")

    # Test 3: Process a frame without active tracks.
    empty_frame = Frame(2, 0, image, timestamp_2)

    assert engine.process(empty_frame, []) == {}

    print("Test 3: Empty track handling passed")

    # Test 4: Ignore non-person tracks.
    car_track = create_track(
        0, 2, 3, timestamp_2, class_name="car"
    )

    empty_result = engine.process(
        Frame(3, 0, image, timestamp_2),
        [car_track],
    )

    assert empty_result == {}

    print("Test 4: Non-person filtering passed")

    # Test 5: Reject camera mismatch.
    wrong_camera_track = create_track(1, 2, 4, timestamp_2)

    try:
        engine.process(
            Frame(4, 0, image, timestamp_2),
            [wrong_camera_track],
        )
        raise AssertionError("Expected camera mismatch error.")
    except ValueError:
        pass

    print("Test 5: Camera validation passed")

    # Test 6: Reject frame mismatch.
    wrong_frame_track = create_track(0, 3, 99, timestamp_2)

    try:
        engine.process(
            Frame(5, 0, image, timestamp_2),
            [wrong_frame_track],
        )
        raise AssertionError("Expected frame mismatch error.")
    except ValueError:
        pass

    print("Test 6: Frame validation passed")

    # Test 7: Retrieve global identity.
    identity = engine.get_identity(1)

    assert identity is not None
    assert identity.identity_id == 1
    assert engine.get_track_identity(0, 1) == 1

    print("Test 7: Identity retrieval passed")

    # Test 8: Reset the Re-ID engine.
    engine.reset()

    assert engine.get_all_identities() == {}
    assert engine.get_track_identity(0, 1) is None

    print("Test 8: Reset passed")

    print("\nAll ReIDEngine tests passed!")


if __name__ == "__main__":
    run_tests()
