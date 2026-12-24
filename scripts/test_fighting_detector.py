from datetime import datetime, timedelta

from src.behavior_engine.fighting_detector import FightingDetector


def create_interaction(distances, interval=0.1):
    start = datetime(2026, 1, 1, 10, 0, 0)

    history = [
        (start + timedelta(seconds=index * interval), distance)
        for index, distance in enumerate(distances)
    ]

    return {
        "camera_id": 0,
        "track_ids": (1, 2),
        "normalized_distance": distances[-1],
        "consecutive_observations": len(distances),
        "history": history,
    }


def run_tests():
    detector = FightingDetector()

    print("Testing FightingDetector...")

    # Test 1: Insufficient history.
    interaction = create_interaction([0.3, 0.4, 0.3, 0.4])

    assert detector.process([interaction]) == []
    print("Test 1: Insufficient history filtering passed")

    # Test 2: Stable proximity should not produce a fighting candidate.
    interaction = create_interaction([0.3] * 10)

    result = detector.process([interaction])[0]

    assert result["candidate"] is False
    assert result["fighting_likelihood"] < detector.candidate_threshold
    print("Test 2: Stable interaction filtering passed")

    # Test 3: Rapid repeated distance changes.
    interaction = create_interaction([
        0.3, 0.5, 0.3, 0.5, 0.3,
        0.5, 0.3, 0.5, 0.3, 0.5,
    ])

    result = detector.process([interaction])[0]

    assert result["motion_score"] > 0
    assert result["reversal_count"] > 0
    assert result["candidate"] is True
    print("Test 3: Rapid relative-motion candidate detection passed")

    # Test 4: Distant people with no movement.
    interaction = create_interaction([2.0] * 10)

    result = detector.process([interaction])[0]

    assert result["proximity_score"] == 0
    assert result["candidate"] is False
    print("Test 4: Distant interaction filtering passed")

    # Test 5: Camera-specific results.
    interaction_a = create_interaction([0.3, 0.5, 0.3, 0.5, 0.3])
    interaction_b = create_interaction([0.3] * 5)

    interaction_b["camera_id"] = 1

    results = detector.process([interaction_a, interaction_b])

    assert len(results) == 2
    assert {item["camera_id"] for item in results} == {0, 1}
    print("Test 5: Camera-specific analysis passed")

    # Test 6: Evidence is included in the result.
    interaction = create_interaction([
        0.3, 0.5, 0.3, 0.5, 0.3,
        0.5, 0.3, 0.5, 0.3, 0.5,
    ])

    result = detector.process([interaction])[0]

    assert isinstance(result["evidence"], list)
    assert "relative_distance_motion" in result["evidence"]
    print("Test 6: Evidence generation passed")

    # Test 7: Invalid interaction input.
    try:
        detector.process([{"camera_id": 0}])
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid interaction was accepted.")

    print("Test 7: Invalid interaction validation passed")

    # Test 8: Duplicate pair rejection.
    interaction = create_interaction([0.3] * 5)

    try:
        detector.process([interaction, interaction])
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate pair was accepted.")

    print("Test 8: Duplicate pair validation passed")

    print("\nAll FightingDetector tests passed!")


if __name__ == "__main__":
    run_tests()