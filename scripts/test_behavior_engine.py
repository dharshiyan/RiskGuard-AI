
from datetime import datetime, timedelta

from src.behavior_engine import BehaviorEngine
from src.common import (
    BehaviorType,
    BoundingBox,
    Track,
    TrackStatus,
)


class TestBehaviorEngine:

    def __init__(self):
        self.engine = BehaviorEngine()
        self.base_time = datetime(2026, 1, 1, 10, 0, 0)

    def make_track(
        self,
        track_id=1,
        camera_id=0,
        frame_id=1,
        x=100,
        y=100,
        timestamp=None,
        class_name="person",
        status=TrackStatus.TRACKED,
    ):
        timestamp = timestamp or (
            self.base_time + timedelta(seconds=frame_id - 1)
        )

        return Track(
            track_id=track_id,
            camera_id=camera_id,
            bbox=BoundingBox(x, y, x + 50, y + 100),
            confidence=0.95,
            class_id=0 if class_name == "person" else 2,
            class_name=class_name,
            frame_id=frame_id,
            first_seen=self.base_time,
            last_seen=timestamp,
            status=status,
        )

    def add_observations(
        self,
        engine,
        movement_per_frame=0,
        camera_id=0,
        track_id=1,
        count=5,
    ):
        result = None

        for frame_id in range(1, count + 1):
            track = self.make_track(
                track_id=track_id,
                camera_id=camera_id,
                frame_id=frame_id,
                x=100 + movement_per_frame * (frame_id - 1),
            )
            result = engine.process([track])

        return result

    def test_initial_unknown(self):
        self.engine.reset()

        result = self.add_observations(
            self.engine,
            movement_per_frame=0,
            count=1,
        )

        behavior = result[(0, 1)]

        assert behavior.behavior_type == BehaviorType.UNKNOWN
        assert behavior.confidence == 0.0
        print("Test 1: Initial UNKNOWN behavior passed")

    def test_standing_classification(self):
        self.engine.reset()

        result = self.add_observations(
            self.engine,
            movement_per_frame=0,
        )

        assert result[(0, 1)].behavior_type == BehaviorType.STANDING
        print("Test 2: Standing classification passed")

    def test_walking_classification(self):
        self.engine.reset()

        result = self.add_observations(
            self.engine,
            movement_per_frame=40,
        )

        assert result[(0, 1)].behavior_type == BehaviorType.WALKING
        print("Test 3: Walking classification passed")

    def test_running_classification(self):
        self.engine.reset()

        result = self.add_observations(
            self.engine,
            movement_per_frame=150,
        )

        assert result[(0, 1)].behavior_type == BehaviorType.RUNNING
        print("Test 4: Running classification passed")

    def test_loitering_detection(self):
        self.engine.reset()

        self.add_observations(
            self.engine,
            movement_per_frame=0,
        )

        track = self.make_track(
            frame_id=36,
            timestamp=self.base_time + timedelta(seconds=35),
        )

        result = self.engine.process([track])

        assert result[(0, 1)].behavior_type == BehaviorType.LOITERING
        print("Test 5: Loitering duration detection passed")

    def test_behavior_transition(self):
        self.engine.reset()

        self.add_observations(
            self.engine,
            movement_per_frame=0,
        )

        previous = self.engine.get_behavior(0, 1)
        assert previous.behavior_type == BehaviorType.STANDING

        track = self.make_track(
            frame_id=6,
            x=300,
        )

        result = self.engine.process([track])
        current = result[(0, 1)]

        assert current.behavior_type == BehaviorType.WALKING
        assert previous.end_time == track.last_seen
        assert current.start_time == track.last_seen

        print("Test 6: Behavior transition and timestamps passed")

    def test_camera_isolation(self):
        self.engine.reset()

        self.add_observations(
            self.engine,
            camera_id=0,
            track_id=1,
        )

        camera_zero_behavior = self.engine.get_behavior(0, 1)

        self.add_observations(
            self.engine,
            camera_id=1,
            track_id=1,
            movement_per_frame=40,
        )

        camera_one_behavior = self.engine.get_behavior(1, 1)

        assert camera_zero_behavior.behavior_type == BehaviorType.STANDING
        assert camera_one_behavior.behavior_type == BehaviorType.WALKING

        assert self.engine.get_behavior(0, 1) is camera_zero_behavior

        print("Test 7: Camera-specific behavior isolation passed")

    def test_non_person_filtering(self):
        self.engine.reset()

        track = self.make_track(class_name="car")

        result = self.engine.process([track])

        assert result == {}
        assert self.engine.get_behavior(0, 1) is None

        print("Test 8: Non-person filtering passed")

    def test_inactive_track_filtering(self):
        self.engine.reset()

        track = self.make_track(status=TrackStatus.LOST)

        result = self.engine.process([track])

        assert result == {}

        print("Test 9: Inactive-track filtering passed")

    def test_reset(self):
        self.engine.reset()

        self.add_observations(self.engine)

        self.engine.reset()

        assert self.engine.active_behaviors == {}
        assert self.engine.histories == {}
        assert self.engine.standing_since == {}

        print("Test 10: Behavior engine reset passed")

    def test_invalid_input(self):
        self.engine.reset()

        try:
            self.engine.process("invalid")
        except TypeError:
            pass
        else:
            raise AssertionError("Invalid input was not rejected")

        try:
            self.engine.process(["invalid"])
        except TypeError:
            pass
        else:
            raise AssertionError("Invalid track was not rejected")

        print("Test 11: Invalid input handling passed")

    def run_all(self):
        print("Testing BehaviorEngine...")

        self.test_initial_unknown()
        self.test_standing_classification()
        self.test_walking_classification()
        self.test_running_classification()
        self.test_loitering_detection()
        self.test_behavior_transition()
        self.test_camera_isolation()
        self.test_non_person_filtering()
        self.test_inactive_track_filtering()
        self.test_reset()
        self.test_invalid_input()

        print("\nAll BehaviorEngine tests passed!")


if __name__ == "__main__":
    TestBehaviorEngine().run_all()
