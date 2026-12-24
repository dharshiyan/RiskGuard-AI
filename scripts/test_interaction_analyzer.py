from datetime import datetime, timedelta

from src.common import BoundingBox, Track, TrackStatus
from src.behavior_engine.interaction_analyzer import InteractionAnalyzer


def create_track(
    track_id: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    timestamp: datetime,
    camera_id: int = 0,
    class_name: str = "person",
) -> Track:
    return Track(
        track_id=track_id,
        camera_id=camera_id,
        bbox=BoundingBox(x1, y1, x2, y2),
        confidence=0.95,
        class_id=0 if class_name == "person" else 2,
        class_name=class_name,
        frame_id=1,
        first_seen=timestamp,
        last_seen=timestamp,
        hits=1,
        missed_frames=0,
        status=TrackStatus.TRACKED,
    )


def run_tests():
    analyzer = InteractionAnalyzer()
    start = datetime.now()

    print("Testing InteractionAnalyzer...")

    # Test 1: Detect two nearby people.
    people = [
        create_track(1, 100, 100, 200, 400, start),
        create_track(2, 220, 100, 320, 400, start),
    ]

    results = analyzer.process(people)

    assert len(results) == 1
    assert results[0]["track_ids"] == (1, 2)
    print("Test 1: Nearby person-pair detection passed")

    # Test 2: Confirm after three consecutive observations.
    analyzer.reset()

    for frame in range(3):
        timestamp = start + timedelta(seconds=frame / 30)

        people = [
            create_track(1, 100, 100, 200, 400, timestamp),
            create_track(2, 220, 100, 320, 400, timestamp),
        ]

        results = analyzer.process(people)

    assert results[0]["confirmed"] is True
    assert results[0]["consecutive_observations"] == 3
    print("Test 2: Consecutive interaction confirmation passed")

    # Test 3: Distant people should not be considered interacting.
    analyzer.reset()

    people = [
        create_track(1, 100, 100, 200, 400, start),
        create_track(2, 700, 100, 800, 400, start),
    ]

    assert analyzer.process(people) == []
    print("Test 3: Distant person filtering passed")

    # Test 4: Different cameras must remain isolated.
    analyzer.reset()

    people = [
        create_track(1, 100, 100, 200, 400, start, camera_id=0),
        create_track(2, 220, 100, 320, 400, start, camera_id=0),
        create_track(1, 100, 100, 200, 400, start, camera_id=1),
        create_track(2, 220, 100, 320, 400, start, camera_id=1),
    ]

    results = analyzer.process(people)

    assert len(results) == 2
    assert {result["camera_id"] for result in results} == {0, 1}
    print("Test 4: Camera-specific interaction isolation passed")

    # Test 5: Non-person tracks should be ignored.
    analyzer.reset()

    people = [
        create_track(1, 100, 100, 200, 400, start),
        create_track(
            2, 220, 100, 320, 400, start, class_name="car"
        ),
    ]

    assert analyzer.process(people) == []
    print("Test 5: Non-person filtering passed")

    # Test 6: A long observation gap should restart confirmation.
    analyzer.reset()

    people = [
        create_track(1, 100, 100, 200, 400, start),
        create_track(2, 220, 100, 320, 400, start),
    ]

    analyzer.process(people)

    later = start + timedelta(seconds=2)

    people = [
        create_track(1, 100, 100, 200, 400, later),
        create_track(2, 220, 100, 320, 400, later),
    ]

    results = analyzer.process(people)

    assert results[0]["consecutive_observations"] == 1
    assert results[0]["confirmed"] is False
    print("Test 6: Observation-gap handling passed")

    # Test 7: Reset functionality.
    analyzer.reset()

    assert len(analyzer.interactions) == 0
    print("Test 7: Global reset passed")

    # Test 8: Camera-specific reset.
    analyzer.process([
        create_track(1, 100, 100, 200, 400, start, camera_id=0),
        create_track(2, 220, 100, 320, 400, start, camera_id=0),
        create_track(1, 100, 100, 200, 400, start, camera_id=1),
        create_track(2, 220, 100, 320, 400, start, camera_id=1),
    ])

    analyzer.reset_camera(0)

    assert all(
        pair[0] != 0 for pair in analyzer.interactions
    )
    print("Test 8: Camera-specific reset passed")

    print("\nAll InteractionAnalyzer tests passed!")


if __name__ == "__main__":
    run_tests()