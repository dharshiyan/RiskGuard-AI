
import numpy as np

from src.reid_engine.feature_matcher import FeatureMatcher


def main():
    print("Testing FeatureMatcher...")

    matcher = FeatureMatcher()

    # Test 1: Identical features
    feature_a = np.array([1, 0, 0], dtype=np.float32)
    feature_b = np.array([1, 0, 0], dtype=np.float32)

    score = matcher.similarity(feature_a, feature_b)

    assert np.isclose(score, 1.0)
    print("Test 1: Identical feature matching passed")

    # Test 2: Orthogonal features
    feature_c = np.array([0, 1, 0], dtype=np.float32)

    score = matcher.similarity(feature_a, feature_c)

    assert np.isclose(score, 0.0)
    print("Test 2: Orthogonal feature comparison passed")

    # Test 3: Opposite features
    feature_d = np.array([-1, 0, 0], dtype=np.float32)

    score = matcher.similarity(feature_a, feature_d)

    assert np.isclose(score, -1.0)
    print("Test 3: Opposite feature comparison passed")

    # Test 4: Threshold matching
    assert matcher.is_match(feature_a, feature_b)
    print("Test 4: Similarity threshold passed")

    # Test 5: Best gallery match
    gallery = {
        101: np.array([0, 1, 0], dtype=np.float32),
        102: np.array([1, 0, 0], dtype=np.float32),
        103: np.array([0, 0, 1], dtype=np.float32),
    }

    identity_id, similarity = matcher.find_best_match(
        feature_a, gallery
    )

    assert identity_id == 102
    assert np.isclose(similarity, 1.0)

    print("Test 5: Best identity matching passed")

    # Test 6: Empty gallery
    identity_id, similarity = matcher.find_best_match(
        feature_a, {}
    )

    assert identity_id is None
    assert similarity == 0.0

    print("Test 6: Empty gallery handling passed")

    # Test 7: Dimension mismatch
    try:
        matcher.similarity(
            np.array([1, 0]),
            np.array([1, 0, 0])
        )
        raise AssertionError("Dimension validation failed")
    except ValueError:
        print("Test 7: Dimension validation passed")

    # Test 8: Zero vector
    try:
        matcher.similarity(
            np.array([0, 0, 0]),
            feature_a
        )
        raise AssertionError("Zero-vector validation failed")
    except ValueError:
        print("Test 8: Zero-vector validation passed")

    # Test 9: Invalid feature values
    try:
        matcher.similarity(
            np.array([np.nan, 0, 0]),
            feature_a
        )
        raise AssertionError("NaN validation failed")
    except ValueError:
        print("Test 9: Invalid feature validation passed")

    print("\nAll FeatureMatcher tests passed!")


if __name__ == "__main__":
    main()
