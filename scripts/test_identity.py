from datetime import datetime, timedelta

from src.common.identity import Identity


def main():

    print("\n===== IDENTITY MODEL TEST =====")

    timestamp = datetime(2026, 12, 18, 8, 0, 0)

    # 1. Create identity
    identity = Identity(
        identity_id=100,
        first_seen=timestamp,
        last_seen=timestamp,
    )

    assert identity.identity_id == 100
    assert identity.camera_count == 0

    print("1. Identity creation: PASSED")

    # 2. Add first camera observation
    identity.add_observation(
        camera_id=0,
        track_id=1,
        timestamp=timestamp,
    )

    assert identity.camera_count == 1
    assert identity.total_observations == 1

    print("2. First camera observation: PASSED")

    # 3. Add observation from another camera
    identity.add_observation(
        camera_id=1,
        track_id=4,
        timestamp=timestamp + timedelta(seconds=5),
    )

    assert identity.camera_count == 2
    assert len(identity.track_ids) == 2

    print("3. Cross-camera association: PASSED")

    # 4. Add another observation
    identity.add_observation(
        camera_id=0,
        track_id=2,
        timestamp=timestamp + timedelta(seconds=10),
    )

    assert identity.total_observations == 3
    assert identity.camera_count == 2

    print("4. Multiple observations: PASSED")

    # 5. Check duration
    assert identity.duration_seconds == 10.0

    print("5. Identity duration: PASSED")

    print("\nAll Identity model tests passed!")


if __name__ == "__main__":
    main()