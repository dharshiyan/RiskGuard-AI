
from datetime import datetime, timedelta

import numpy as np

from src.common import BoundingBox, Track, TrackStatus
from src.reid_engine.cross_camera_associator import CrossCameraAssociator
from src.reid_engine.identity_gallery import IdentityGallery


def create_track(
    camera_id: int,
    track_id: int,
    timestamp: datetime,
) -> Track:
    return Track(
        track_id=track_id,
        camera_id=camera_id,
        bbox=BoundingBox(10, 10, 100, 200),
        confidence=0.95,
        class_id=0,
        class_name="person",
        frame_id=1,
        first_seen=timestamp,
        last_seen=timestamp,
        hits=1,
        missed_frames=0,
        status=TrackStatus.TRACKED,
    )


def run_tests():
    print("Testing CrossCameraAssociator...")

    base_time = datetime(2026, 12, 22, 10, 0, 0)
    feature_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    feature_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # Test 1: Create the first global identity.
    gallery = IdentityGallery()
    associator = CrossCameraAssociator(gallery)

    track_a = create_track(0, 1, base_time)
    identity_a, score, is_new = associator.associate(
        track_a, feature_a, base_time
    )

    assert identity_a == 1
    assert is_new is True
    assert score == 1.0
    print("Test 1: Initial identity creation passed")

    # Test 2: Match the same person from another camera.
    track_b = create_track(1, 1, base_time + timedelta(seconds=5))
    identity_b, score, is_new = associator.associate(
        track_b,
        feature_a.copy(),
        base_time + timedelta(seconds=5),
    )

    assert identity_b == identity_a
    assert score >= 0.70
    assert is_new is False
    print("Test 2: Cross-camera matching passed")

    # Test 3: Do not merge a different track in the same camera.
    track_c = create_track(0, 2, base_time + timedelta(seconds=6))
    identity_c, score, is_new = associator.associate(
        track_c,
        feature_a.copy(),
        base_time + timedelta(seconds=6),
    )

    assert identity_c is None
    assert is_new is False
    assert associator.get_identity(0, 2) is None
    print("Test 3: Same-camera duplicate protection passed")

    # Test 4: A dissimilar person gets a new identity.
    track_d = create_track(2, 1, base_time + timedelta(seconds=7))
    identity_d, score, is_new = associator.associate(
        track_d,
        feature_b,
        base_time + timedelta(seconds=7),
    )

    assert identity_d is not None
    assert identity_d != identity_a
    assert is_new is True
    print("Test 4: Different identity creation passed")

    # Test 5: Existing camera-track mapping remains stable.
    identity_again, _, is_new = associator.associate(
        track_b,
        feature_a,
        base_time + timedelta(seconds=8),
    )

    assert identity_again == identity_a
    assert is_new is False
    print("Test 5: Existing track association passed")

    # Test 6: Reject an observation older than identity history.
    track_e = create_track(3, 1, base_time + timedelta(seconds=2))
    identity_e, score, is_new = associator.associate(
        track_e,
        feature_a,
        base_time + timedelta(seconds=2),
    )

    assert identity_e is None
    assert is_new is False
    assert associator.get_identity(3, 1) is None
    print("Test 6: Temporal consistency protection passed")

    # Test 7: Low similarity should create a new identity.
    track_f = create_track(4, 1, base_time + timedelta(seconds=9))
    low_similarity_feature = np.array(
        [-1.0, 0.0, 0.0],
        dtype=np.float32,
    )

    identity_f, score, is_new = associator.associate(
        track_f,
        low_similarity_feature,
        base_time + timedelta(seconds=9),
    )

    assert identity_f is not None
    assert identity_f not in (identity_a, identity_d)
    assert is_new is True
    print("Test 7: Low-similarity identity creation passed")

    # Test 8: Reject non-person tracks.
    non_person = create_track(5, 1, base_time + timedelta(seconds=10))
    non_person.class_name = "car"

    try:
        associator.associate(non_person, feature_a)
        raise AssertionError("Expected ValueError for non-person track.")
    except ValueError:
        pass

    print("Test 8: Non-person validation passed")

    # Test 9: Reject inactive tracks.
    inactive_track = create_track(5, 2, base_time + timedelta(seconds=10))
    inactive_track.status = TrackStatus.LOST

    try:
        associator.associate(inactive_track, feature_a)
        raise AssertionError("Expected ValueError for inactive track.")
    except ValueError:
        pass

    print("Test 9: Inactive track validation passed")

    # Test 10: Reset all associations.
    associator.reset()

    assert associator.gallery.get_all_identities() == {}
    assert associator.gallery.get_gallery_features() == {}
    assert associator.get_identity(0, 1) is None

    print("Test 10: Reset passed")

    print("\nAll CrossCameraAssociator tests passed!")


if __name__ == "__main__":
    run_tests()
