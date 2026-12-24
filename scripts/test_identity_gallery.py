
from datetime import datetime, timedelta

import numpy as np

from src.reid_engine.identity_gallery import IdentityGallery


def main():
    print("Testing IdentityGallery...")

    gallery = IdentityGallery()

    # Test 1: Create a new identity.
    feature_a = np.array([1, 0, 0], dtype=np.float32)

    identity_id, score, is_new = gallery.observe(
        camera_id=1,
        track_id=1,
        feature=feature_a,
    )

    assert identity_id == 1
    assert is_new is True
    assert gallery.get_identity(identity_id) is not None

    print("Test 1: New identity creation passed")

    # Test 2: Existing camera-track association.
    identity_id_2, _, is_new = gallery.observe(
        camera_id=1,
        track_id=1,
        feature=feature_a,
    )

    assert identity_id_2 == identity_id
    assert is_new is False

    print("Test 2: Existing track association passed")

    # Test 3: Same person from another camera.
    identity_id_3, similarity, is_new = gallery.observe(
        camera_id=2,
        track_id=1,
        feature=feature_a,
    )

    assert identity_id_3 == identity_id
    assert is_new is False

    print("Test 3: Cross-camera identity matching passed")

    # Test 4: Different person creates new identity.
    feature_b = np.array([0, 1, 0], dtype=np.float32)

    identity_id_4, _, is_new = gallery.observe(
        camera_id=3,
        track_id=1,
        feature=feature_b,
    )

    assert identity_id_4 != identity_id
    assert is_new is True

    print("Test 4: Different identity creation passed")

    # Test 5: Camera-track pair isolation.
    assert gallery.get_track_identity(1, 1) == identity_id
    assert gallery.get_track_identity(3, 1) == identity_id_4

    print("Test 5: Camera-track mapping passed")

    # Test 6: Observation count.
    identity = gallery.get_identity(identity_id)

    assert identity.total_observations == 3
    assert identity.camera_count == 2

    print("Test 6: Identity observation history passed")

    # Test 7: Feature history limit.
    for _ in range(15):
        gallery.observe(
            camera_id=1,
            track_id=1,
            feature=feature_a,
        )

    assert len(gallery.feature_history[identity_id]) <= gallery.max_features

    print("Test 7: Feature history limit passed")

    # Test 8: Gallery feature retrieval.
    features = gallery.get_gallery_features()

    assert len(features) == 2
    assert features[identity_id].shape == (3,)

    print("Test 8: Gallery feature retrieval passed")

    # Test 9: Invalid feature.
    try:
        gallery.observe(
            camera_id=4,
            track_id=1,
            feature=np.array([0, 0, 0], dtype=np.float32),
        )
        raise AssertionError("Zero feature validation failed")
    except ValueError:
        print("Test 9: Invalid feature validation passed")

    # Test 10: Reset.
    gallery.reset()

    assert len(gallery.identities) == 0
    assert len(gallery.prototypes) == 0
    assert len(gallery.track_identity_map) == 0

    print("Test 10: Gallery reset passed")

    print("\nAll IdentityGallery tests passed!")


if __name__ == "__main__":
    main()
