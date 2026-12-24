from datetime import datetime, timedelta
from unittest.mock import patch

from src.common import BoundingBox, BehaviorType, Track
from src.behavior_engine.behavior_engine import BehaviorEngine


def create_tracks():
    timestamp = datetime(2026, 1, 1, 10, 0, 0)

    track_a = Track(
        track_id=1,
        camera_id=0,
        bbox=BoundingBox(100, 100, 160, 250),
        confidence=0.95,
        class_id=0,
        class_name="person",
        frame_id=10,
        first_seen=timestamp,
        last_seen=timestamp,
    )

    track_b = Track(
        track_id=2,
        camera_id=0,
        bbox=BoundingBox(170, 100, 230, 250),
        confidence=0.93,
        class_id=0,
        class_name="person",
        frame_id=10,
        first_seen=timestamp,
        last_seen=timestamp,
    )

    return [track_a, track_b]


def create_interaction(distances):
    start = datetime(2026, 1, 1, 10, 0, 0)

    history = [
        (
            start + timedelta(seconds=index * 0.1),
            distance,
        )
        for index, distance in enumerate(distances)
    ]

    return {
        "camera_id": 0,
        "track_ids": (1, 2),
        "normalized_distance": distances[-1],
        "consecutive_observations": len(distances),
        "first_seen": history[0][0],
        "last_seen": history[-1][0],
        "confirmed": True,
        "history": history,
    }


def run_tests():
    print("Testing BehaviorEngine and FightingDetector integration...")

    engine = BehaviorEngine()
    tracks = create_tracks()

    # Test 1: Fighting candidate updates both participants.
    interaction = create_interaction([
        0.3, 0.5, 0.3, 0.5, 0.3,
        0.5, 0.3, 0.5, 0.3, 0.5,
    ])

    with patch.object(
        engine.interaction_analyzer,
        "process",
        return_value=[interaction],
    ):
        results = engine.process(tracks)

    assert (0, 1) in results
    assert (0, 2) in results


    assert results[(0, 1)].behavior_type == BehaviorType.FIGHTING
    assert results[(0, 2)].behavior_type == BehaviorType.FIGHTING

    assert len(engine.fighting_candidates) == 1
    assert engine.fighting_candidates[0]["candidate"] is True

    print("Test 1: Both participants classified as fighting passed")

    # Test 2: Stable proximity must not produce fighting behavior.
    engine.reset()
    tracks = create_tracks()

    interaction = create_interaction([0.3] * 10)

    with patch.object(
        engine.interaction_analyzer,
        "process",
        return_value=[interaction],
    ):
        results = engine.process(tracks)

    assert all(
        behavior.behavior_type != BehaviorType.FIGHTING
        for behavior in results.values()
    )

    assert engine.fighting_candidates[0]["candidate"] is False

    print("Test 2: Stable interaction does not trigger fighting passed")

    # Test 3: Candidate evidence is preserved.
    engine.reset()
    tracks = create_tracks()

    interaction = create_interaction([
        0.3, 0.5, 0.3, 0.5, 0.3,
        0.5, 0.3, 0.5, 0.3, 0.5,
    ])

    with patch.object(
        engine.interaction_analyzer,
        "process",
        return_value=[interaction],
    ):
        engine.process(tracks)

    candidate = engine.fighting_candidates[0]

    assert candidate["fighting_likelihood"] > 0
    assert isinstance(candidate["evidence"], list)
    assert "relative_distance_motion" in candidate["evidence"]

    print("Test 3: Fighting evidence preservation passed")

    # Test 4: Camera-specific track keys are preserved.
    assert all(
        key[0] == 0
        for key in engine.active_behaviors
    )

    print("Test 4: Camera-specific behavior keys passed")

    # Test 5: Reset clears fighting candidates and interaction history.
    engine.reset()

    assert engine.fighting_candidates == []
    assert engine.interaction_analyzer.process([]) == []

    print("Test 5: Fighting integration reset passed")

    print("\nAll behavior-fighting integration tests passed!")


if __name__ == "__main__":
    run_tests()