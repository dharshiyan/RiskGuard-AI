
from datetime import datetime, timedelta

import numpy as np

from src.common import BoundingBox, Detection, Frame
from src.reid_engine.reid_engine import ReIDEngine
from src.reid_engine.identity_gallery import IdentityGallery
from src.tracking_engine.tracking_engine import TrackingEngine
from src.tracking_reid_pipeline import TrackingReIDPipeline


class MockFeatureExtractor:
    """Supply deterministic features without loading OSNet."""

    def __init__(self):
        self.features = []

    def extract(self, crops):
        if len(crops) != len(self.features):
            raise AssertionError(
                "Number of configured features does not match person crops."
            )

        return np.asarray(self.features, dtype=np.float32)


def create_frame(camera_id, frame_id, timestamp):
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    return Frame(
        frame_id=frame_id,
        camera_id=camera_id,
        image=image,
        timestamp=timestamp,
    )


def create_person_detection():
    return Detection(
        class_id=0,
        class_name="person",
        confidence=0.95,
        bbox=BoundingBox(50, 50, 150, 250),
    )


def run_tests():
    print("Testing TrackingReIDPipeline...")

    tracking_engine = TrackingEngine()

    feature_extractor = MockFeatureExtractor()
    gallery = IdentityGallery()

    reid_engine = ReIDEngine(
        feature_extractor=feature_extractor,
        gallery=gallery,
    )

    pipeline = TrackingReIDPipeline(
        tracking_engine=tracking_engine,
        reid_engine=reid_engine,
    )

    pipeline.register_camera(0)
    pipeline.register_camera(1)

    base_time = datetime(2026, 12, 22, 10, 0, 0)

    # Test 1: Process a person through tracking and Re-ID.
    frame_1 = create_frame(0, 1, base_time)

    feature_extractor.features = [[1.0, 0.0, 0.0]]

    result_1 = pipeline.process(
        frame_1,
        [create_person_detection()],
    )

    assert result_1["camera_id"] == 0
    assert result_1["frame_id"] == 1
    assert len(result_1["tracks"]) == 1

    track_1 = result_1["tracks"][0]
    key_1 = (track_1.camera_id, track_1.track_id)

    assert result_1["identity_assignments"][key_1]["identity_id"] == 1
    assert result_1["identity_assignments"][key_1]["is_new"] is True

    print("Test 1: Tracking and initial identity integration passed")

    # Test 2: Match the same person from another camera.
    frame_2 = create_frame(
        1,
        1,
        base_time + timedelta(seconds=5),
    )

    feature_extractor.features = [[1.0, 0.0, 0.0]]

    result_2 = pipeline.process(
        frame_2,
        [create_person_detection()],
    )

    assert len(result_2["tracks"]) == 1

    track_2 = result_2["tracks"][0]
    key_2 = (track_2.camera_id, track_2.track_id)

    assert result_2["identity_assignments"][key_2]["identity_id"] == 1
    assert result_2["identity_assignments"][key_2]["is_new"] is False

    print("Test 2: Cross-camera tracking and Re-ID integration passed")

    # Test 3: Process an empty detection list.
    frame_3 = create_frame(
        0,
        2,
        base_time + timedelta(seconds=6),
    )

    feature_extractor.features = []

    result_3 = pipeline.process(frame_3, [])

    assert result_3["identity_assignments"] == {}

    print("Test 3: Empty detection handling passed")

    # Test 4: Process a non-person detection.
    car_detection = Detection(
        class_id=2,
        class_name="car",
        confidence=0.95,
        bbox=BoundingBox(200, 100, 350, 250),
    )

    frame_4 = create_frame(
        0,
        3,
        base_time + timedelta(seconds=7),
    )

    feature_extractor.features = []

    result_4 = pipeline.process(frame_4, [car_detection])

    assert result_4["identity_assignments"] == {}

    print("Test 4: Non-person tracking without Re-ID passed")

    # Test 5: Verify camera registration.
    registered = tracking_engine.get_registered_cameras()

    assert 0 in registered
    assert 1 in registered

    print("Test 5: Camera registration passed")

    # Test 6: Verify global identity retrieval.
    identities = reid_engine.get_all_identities()

    assert len(identities) == 1
    assert reid_engine.get_track_identity(
        track_1.camera_id,
        track_1.track_id,
    ) == 1

    print("Test 6: Global identity preservation passed")

    # Test 7: Reset the pipeline.
    pipeline.reset()

    assert reid_engine.get_all_identities() == {}
    # assert tracking_engine.get_all_tracks() == {}
    assert len(tracking_engine.get_all_tracks()) == 0

    print("Test 7: Pipeline reset passed")

    print("\nAll TrackingReIDPipeline tests passed!")


if __name__ == "__main__":
    run_tests()
