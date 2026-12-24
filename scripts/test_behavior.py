from datetime import datetime, timedelta

from src.common.behavior import Behavior, BehaviorType


def main():

    print("\n===== BEHAVIOR MODEL TEST =====")

    timestamp = datetime(2026, 12, 18, 8, 0, 0)

    # 1. Create behavior
    behavior = Behavior(
        track_id=1,
        behavior_type=BehaviorType.WALKING,
        confidence=0.95,
        start_time=timestamp,
    )

    assert behavior.track_id == 1
    assert behavior.behavior_type == BehaviorType.WALKING
    assert behavior.is_active

    print("1. Behavior creation: PASSED")

    # 2. Check confidence
    assert 0.0 <= behavior.confidence <= 1.0

    print("2. Confidence validation: PASSED")

    # 3. Check active duration
    assert behavior.duration_seconds >= 0

    print("3. Active duration: PASSED")

    # 4. Finish behavior
    end_time = timestamp + timedelta(seconds=10)

    behavior.finish(end_time)

    assert not behavior.is_active
    assert behavior.end_time == end_time

    print("4. Behavior completion: PASSED")

    # 5. Check completed duration
    assert behavior.duration_seconds == 10.0

    print("5. Completed duration: PASSED")

    # 6. Check repeated finish
    behavior.finish(end_time + timedelta(seconds=5))

    assert behavior.end_time == end_time

    print("6. Repeated completion protection: PASSED")

    print("\nAll Behavior model tests passed!")


if __name__ == "__main__":
    main()