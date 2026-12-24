from datetime import datetime, timedelta

from src.common import BoundingBox, Track, TrackStatus
from src.behavior_engine import BehaviorEngine


def create_track(track_id, x1, timestamp):
    return Track(
        track_id=track_id,
        camera_id=0,
        bbox=BoundingBox(x1, 100, x1 + 100, 400),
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


def run_test():
    engine = BehaviorEngine()
    start = datetime.now()

    print("Testing BehaviorEngine + InteractionAnalyzer integration...")

    for frame in range(3):
        timestamp = start + timedelta(seconds=frame / 30)

        tracks = [
            create_track(1, 100, timestamp),
            create_track(2, 220, timestamp),
        ]

        interactions = engine.process_interactions(tracks)

        assert len(interactions) == 1

        print(
            f"Frame {frame + 1}: "
            f"Pair {interactions[0]['track_ids']}, "
            f"confirmed={interactions[0]['confirmed']}"
        )

    assert interactions[0]["confirmed"] is True

    print("Interaction confirmation passed!")

    # Existing behavior processing must remain operational.
    behaviors = engine.process(tracks)

    assert isinstance(behaviors, dict)

    print("Existing BehaviorEngine processing passed!")

    engine.reset_interactions()

    assert engine.interaction_analyzer.interactions == {}

    print("Interaction reset passed!")
    print("\nAll integration tests passed!")


if __name__ == "__main__":
    run_test()