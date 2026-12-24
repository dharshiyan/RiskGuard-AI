
from datetime import datetime, timedelta

from src.common import Behavior, BehaviorType, RiskLevel
from src.risk_engine import RiskEngine


class TestRiskEngine:

    def __init__(self):
        self.engine = RiskEngine()
        self.base_time = datetime(2026, 1, 1, 10, 0, 0)

    def make_behavior(
        self,
        track_id=1,
        behavior_type=BehaviorType.UNKNOWN,
        confidence=0.0,
        active=True,
    ):
        behavior = Behavior(
            track_id=track_id,
            behavior_type=behavior_type,
            confidence=confidence,
            start_time=self.base_time,
        )

        if not active:
            behavior.finish(self.base_time + timedelta(seconds=5))

        return behavior

    def process_behavior(
        self,
        behavior,
        camera_id=0,
        scene_results=None,
    ):
        return self.engine.process(
            behaviors={(camera_id, behavior.track_id): behavior},
            scene_results=scene_results or [],
            timestamp=self.base_time,
        )[(camera_id, behavior.track_id)]

    def test_zero_risk(self):
        self.engine.reset()

        behavior = self.make_behavior()

        risk = self.process_behavior(behavior)

        assert risk.risk_score == 0
        assert risk.risk_level == RiskLevel.LOW
        assert risk.reasons == []

        print("Test 1: Zero-risk baseline passed")

    def test_loitering_score(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.LOITERING,
            confidence=0.90,
        )

        risk = self.process_behavior(behavior)

        assert risk.risk_score == 20
        assert risk.risk_level == RiskLevel.LOW
        assert len(risk.reasons) == 1

        print("Test 2: Loitering contribution passed")

    def test_restricted_zone_score(self):
        self.engine.reset()

        behavior = self.make_behavior()

        scene = [{
            "camera_id": 0,
            "track_id": 1,
            "current_zones": ["restricted_area"],
        }]

        risk = self.process_behavior(
            behavior,
            scene_results=scene,
        )

        assert risk.risk_score == 30
        assert risk.risk_level == RiskLevel.MEDIUM

        print("Test 3: Restricted-zone contribution passed")

    def test_running_score(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.RUNNING,
            confidence=0.90,
        )

        risk = self.process_behavior(behavior)

        assert risk.risk_score == 10

        print("Test 4: Running contribution passed")

    def test_falling_score(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.FALLING,
            confidence=0.90,
        )

        risk = self.process_behavior(behavior)

        assert risk.risk_score == 15

        print("Test 5: Falling contribution passed")

    def test_fighting_score(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.FIGHTING,
            confidence=0.90,
        )

        risk = self.process_behavior(behavior)

        assert risk.risk_score == 22.5
        assert risk.risk_level == RiskLevel.LOW
        assert any(
            "Fighting detected" in reason
            and "confidence: 0.90" in reason
            for reason in risk.reasons
        )

        print("Test 6: Confidence-weighted fighting contribution passed")

    def test_fighting_confidence_levels(self):
        test_cases = [
            (0.70, 17.5),
            (0.80, 20.0),
            (0.90, 22.5),
            (1.00, 25.0),
        ]

        for confidence, expected_score in test_cases:
            self.engine.reset()

            behavior = self.make_behavior(
                behavior_type=BehaviorType.FIGHTING,
                confidence=confidence,
            )

            risk = self.process_behavior(behavior)

            assert risk.risk_score == expected_score, (
                f"Expected {expected_score} for confidence "
                f"{confidence}, got {risk.risk_score}"
            )

        print("Test 6A: Fighting confidence levels passed")

    def test_combined_risk_factors(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.LOITERING,
            confidence=0.90,
        )

        scene = [{
            "camera_id": 0,
            "track_id": 1,
            "current_zones": ["restricted_area"],
        }]

        risk = self.process_behavior(
            behavior,
            scene_results=scene,
        )

        assert risk.risk_score == 50
        assert risk.risk_level == RiskLevel.HIGH
        assert len(risk.reasons) == 2

        print("Test 7: Combined risk factors passed")

    def test_critical_risk_level(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.FIGHTING,
            confidence=0.90,
        )

        scene = [{
            "camera_id": 0,
            "track_id": 1,
            "current_zones": ["restricted_area"],
        }]

        # Fighting (25) + restricted zone (30) + loitering (20)
        behavior = self.make_behavior(
            behavior_type=BehaviorType.LOITERING,
            confidence=0.90,
        )

        # Temporarily enable a combined score of 75 by using
        # the configured factors through the scoring function.
        score, _ = self.engine._calculate_score({
            "loitering": True,
            "restricted_zone": True,
            "running": False,
            "falling": False,
            "fighting": True,
        })

        assert score == 75
        assert self.engine._get_risk_level(score) == RiskLevel.CRITICAL

        print("Test 8: Critical risk-level assignment passed")

    def test_low_confidence_filtering(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.FIGHTING,
            confidence=0.30,
        )

        risk = self.process_behavior(behavior)

        assert risk.risk_score == 0
        assert risk.risk_level == RiskLevel.LOW

        print("Test 9: Low-confidence behavior filtering passed")

    def test_inactive_behavior_filtering(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.FIGHTING,
            confidence=0.95,
            active=False,
        )

        risk = self.process_behavior(behavior)

        assert risk.risk_score == 0

        print("Test 10: Inactive behavior filtering passed")


    def test_disabled_factor(self):
        self.engine.reset()

        original_enabled = self.engine.factors["running"]["enabled"]

        try:
            self.engine.factors["running"]["enabled"] = False

            behavior = self.make_behavior(
                behavior_type=BehaviorType.RUNNING,
                confidence=0.95,
            )

            risk = self.process_behavior(behavior)

            assert risk.risk_score == 0

        finally:
            self.engine.factors["running"]["enabled"] = original_enabled

        print("Test 11: Disabled risk factor handling passed")


    def test_camera_isolation(self):
        self.engine.reset()

        behavior_camera_zero = self.make_behavior(
            track_id=1,
            behavior_type=BehaviorType.RUNNING,
            confidence=0.90,
        )

        behavior_camera_one = self.make_behavior(
            track_id=1,
            behavior_type=BehaviorType.FIGHTING,
            confidence=0.90,
        )

        result_zero = self.engine.process(
            {(0, 1): behavior_camera_zero},
            [],
        )

        result_one = self.engine.process(
            {(1, 1): behavior_camera_one},
            [],
        )

        assert result_zero[(0, 1)].risk_score == 10
        assert result_one[(1, 1)].risk_score == 22.5

        assert self.engine.get_risk(0, 1).risk_score == 10
        assert self.engine.get_risk(1, 1).risk_score == 22.5

        print("Test 12: Camera-specific risk isolation passed")

    def test_reset(self):
        self.engine.reset()

        behavior = self.make_behavior(
            behavior_type=BehaviorType.FIGHTING,
            confidence=0.90,
        )

        self.process_behavior(behavior)

        assert self.engine.get_risk(0, 1) is not None

        self.engine.reset_track(0, 1)

        assert self.engine.get_risk(0, 1) is None

        self.process_behavior(behavior)
        self.engine.reset()

        assert self.engine.previous_risks == {}

        print("Test 13: Risk engine reset passed")

    def test_invalid_input(self):
        self.engine.reset()

        invalid_inputs = [
            ("not a dictionary", []),
            ({}, "not a list"),
            ({(0, 1): "invalid behavior"}, []),
            ({(0,): self.make_behavior()}, []),
            ({(0, 2): self.make_behavior(track_id=1)}, []),
        ]

        for behaviors, scenes in invalid_inputs:
            try:
                self.engine.process(behaviors, scenes)
            except (TypeError, ValueError):
                pass
            else:
                raise AssertionError("Invalid input was not rejected")

        malformed_scene = [{
            "camera_id": 0,
            "track_id": 1,
            # current_zones is missing
        }]

        try:
            self.engine.process({}, malformed_scene)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed scene was not rejected")

        duplicate_scenes = [
            {
                "camera_id": 0,
                "track_id": 1,
                "current_zones": [],
            },
            {
                "camera_id": 0,
                "track_id": 1,
                "current_zones": [],
            },
        ]

        try:
            self.engine.process({}, duplicate_scenes)
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate scene records were not rejected")

        print("Test 14: Invalid input handling passed")

    def run_all(self):
        print("Testing RiskEngine...")

        self.test_zero_risk()
        self.test_loitering_score()
        self.test_restricted_zone_score()
        self.test_running_score()
        self.test_falling_score()
        self.test_fighting_score()
        self.test_fighting_confidence_levels()
        self.test_combined_risk_factors()
        self.test_critical_risk_level()
        self.test_low_confidence_filtering()
        self.test_inactive_behavior_filtering()
        self.test_disabled_factor()
        self.test_camera_isolation()
        self.test_reset()
        self.test_invalid_input()


        print("\nAll RiskEngine tests passed!")


if __name__ == "__main__":
    TestRiskEngine().run_all()
