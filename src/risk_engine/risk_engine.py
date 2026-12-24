
from datetime import datetime
from math import isfinite

from src.common import Behavior, BehaviorType, Risk, RiskLevel
from src.infrastructure.config.config_manager import ConfigManager


class RiskEngine:
    """
    Calculate explainable risk scores from behavior and scene observations.

    Scores represent configured rule contributions, not the probability
    that a person will commit an incident.
    """

    def __init__(self):
        config_manager = ConfigManager()

        config = config_manager.risk["risk"]
        behavior_config = config_manager.behavior["behavior"]

        self.enabled = config["enabled"]

        self.minimum_score = float(config["scoring"]["minimum_score"])
        self.maximum_score = float(config["scoring"]["maximum_score"])

        self.levels = config["levels"]
        self.factors = config["factors"]

        self.minimum_behavior_confidence = float(
            behavior_config["confidence"]["minimum_threshold"]
        )

        self.temporal_enabled = config["temporal"]["enabled"]
        self.alerts_enabled = config["alerts"]["enabled"]
        self.minimum_alert_level = config["alerts"]["minimum_level"]

        self.previous_risks: dict[tuple[int, int], Risk] = {}

        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if not 0 <= self.minimum_score < self.maximum_score <= 100:
            raise ValueError("Invalid risk score boundaries")

        if not 0.0 <= self.minimum_behavior_confidence <= 1.0:
            raise ValueError("Invalid behavior confidence threshold")

        if not self.factors:
            raise ValueError("At least one risk factor is required")

        enabled_weight = 0.0

        for name, factor in self.factors.items():
            if "enabled" not in factor or "weight" not in factor:
                raise ValueError(f"Invalid configuration for factor: {name}")

            weight = factor["weight"]

            if (
                isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not isfinite(weight)
                or not 0.0 <= weight <= 1.0
            ):
                raise ValueError(f"Invalid weight for factor: {name}")

            if factor["enabled"]:
                enabled_weight += weight

        if enabled_weight > 1.0:
            raise ValueError("Enabled risk factor weights cannot exceed 1.0")

        required_levels = {
            "low",
            "medium",
            "high",
            "critical",
        }

        if set(self.levels) != required_levels:
            raise ValueError("Risk levels must define low, medium, high and critical")

        for name, limits in self.levels.items():
            minimum = limits["minimum"]
            maximum = limits["maximum"]

            if (
                not isinstance(minimum, (int, float))
                or not isinstance(maximum, (int, float))
                or minimum > maximum
            ):
                raise ValueError(f"Invalid boundaries for risk level: {name}")

        ordered_levels = sorted(
            self.levels.values(),
            key=lambda item: item["minimum"],
        )

        if ordered_levels[0]["minimum"] != self.minimum_score:
            raise ValueError("Risk levels do not start at minimum_score")

        if ordered_levels[-1]["maximum"] != self.maximum_score:
            raise ValueError("Risk levels do not end at maximum_score")

        for previous, current in zip(
            ordered_levels,
            ordered_levels[1:],
        ):
            if previous["maximum"] + 1 != current["minimum"]:
                raise ValueError("Risk level ranges must be continuous")

    @staticmethod
    def _validate_track_key(key) -> None:
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError(
                "Track key must be a (camera_id, track_id) tuple"
            )

        camera_id, track_id = key

        if (
            isinstance(camera_id, bool)
            or not isinstance(camera_id, int)
            or camera_id < 0
        ):
            raise ValueError("camera_id must be a non-negative integer")

        if (
            isinstance(track_id, bool)
            or not isinstance(track_id, int)
            or track_id < 0
        ):
            raise ValueError("track_id must be a non-negative integer")

    def _get_risk_level(self, score: float) -> RiskLevel:
        for level_name, limits in self.levels.items():
            if limits["minimum"] <= score <= limits["maximum"]:
                return RiskLevel(level_name)

        raise ValueError(f"No risk level configured for score: {score}")


    def _calculate_score(
        self,
        observations: dict[str, bool],
        fighting_confidence: float = 1.0,
    ) -> tuple[float, list[str]]:

        if (
            isinstance(fighting_confidence, bool)
            or not isinstance(fighting_confidence, (int, float))
            or not isfinite(fighting_confidence)
            or not 0.0 <= fighting_confidence <= 1.0
        ):
            raise ValueError(
                "fighting_confidence must be between 0.0 and 1.0"
            )

        score = 0.0
        reasons = []

        for factor_name, factor_config in self.factors.items():
            if not factor_config["enabled"]:
                continue

            if not observations.get(factor_name, False):
                continue

            confidence = (
                fighting_confidence
                if factor_name == "fighting"
                else 1.0
            )

            contribution = (
                factor_config["weight"] * 100.0 * confidence
            )

            score += contribution

            if factor_name == "fighting":
                reasons.append(
                    f"Fighting detected "
                    f"(confidence: {confidence:.2f}, "
                    f"+{contribution:.1f})"
                )
            else:
                reasons.append(
                    f"{factor_name.replace('_', ' ').title()} detected "
                    f"(+{contribution:.1f})"
                )

        score = max(
            self.minimum_score,
            min(self.maximum_score, score),
        )

        return round(score, 2), reasons

    def _get_behavior_observations(
        self,
        behavior: Behavior | None,
    ) -> dict[str, bool]:

        observations = {
            "loitering": False,
            "running": False,
            "falling": False,
            "fighting": False,
        }

        if behavior is None or not behavior.is_active:
            return observations

        if behavior.confidence < self.minimum_behavior_confidence:
            return observations

        mapping = {
            BehaviorType.LOITERING: "loitering",
            BehaviorType.RUNNING: "running",
            BehaviorType.FALLING: "falling",
            BehaviorType.FIGHTING: "fighting",
        }

        factor = mapping.get(behavior.behavior_type)

        if factor is not None:
            observations[factor] = True

        return observations

    def _get_fighting_confidence(
        self,
        behavior: Behavior | None,
    ) -> float:
        """Return accepted fighting confidence, otherwise zero."""

        if behavior is None or not behavior.is_active:
            return 0.0

        if behavior.behavior_type != BehaviorType.FIGHTING:
            return 0.0

        if behavior.confidence < self.minimum_behavior_confidence:
            return 0.0

        return behavior.confidence

    @staticmethod
    def _validate_scene_results(scene_results: list[dict]) -> None:
        seen_keys = set()

        for index, result in enumerate(scene_results):
            if not isinstance(result, dict):
                raise TypeError(
                    f"Scene result {index} must be a dictionary"
                )

            required = {"camera_id", "track_id", "current_zones"}

            if not required.issubset(result):
                raise ValueError(
                    f"Scene result {index} is missing required fields"
                )

            key = (result["camera_id"], result["track_id"])
            RiskEngine._validate_track_key(key)

            if key in seen_keys:
                raise ValueError(
                    f"Duplicate scene result for camera/track: {key}"
                )

            seen_keys.add(key)

            zones = result["current_zones"]

            if not isinstance(zones, (list, tuple, set)):
                raise TypeError(
                    f"current_zones in scene result {index} must be a collection"
                )

            if any(
                not isinstance(zone_id, str) or not zone_id.strip()
                for zone_id in zones
            ):
                raise ValueError(
                    f"Scene result {index} contains an invalid zone ID"
                )

    def process(
        self,
        behaviors: dict[tuple[int, int], Behavior],
        scene_results: list[dict],
        timestamp: datetime | None = None,
    ) -> dict[tuple[int, int], Risk]:
        """
        Process behavior and scene observations.

        Returns:
            Risk records keyed by (camera_id, track_id).
        """
        if not isinstance(behaviors, dict):
            raise TypeError("behaviors must be a dictionary")

        if not isinstance(scene_results, list):
            raise TypeError("scene_results must be a list")

        if timestamp is not None and not isinstance(timestamp, datetime):
            raise TypeError("timestamp must be a datetime")

        for key, behavior in behaviors.items():
            self._validate_track_key(key)

            if not isinstance(behavior, Behavior):
                raise TypeError("Every behavior value must be a Behavior")

            if behavior.track_id != key[1]:
                raise ValueError(
                    "Behavior track_id does not match its dictionary key"
                )

        self._validate_scene_results(scene_results)

        if not self.enabled:
            return {}

        timestamp = timestamp or datetime.now()

        scene_lookup = {
            (result["camera_id"], result["track_id"]): result
            for result in scene_results
        }

        results = {}

        for key, behavior in behaviors.items():
            camera_id, track_id = key

            scene_result = scene_lookup.get(key, {})

            observations = self._get_behavior_observations(behavior)

            observations["restricted_zone"] = bool(
                scene_result.get("current_zones", [])
            )


            fighting_confidence = self._get_fighting_confidence(
                behavior
            )

            score, reasons = self._calculate_score(
                observations,
                fighting_confidence=fighting_confidence,
            )
            level = self._get_risk_level(score)

            risk = Risk(
                track_id=track_id,
                risk_score=score,
                risk_level=level,
                reasons=reasons,
                timestamp=timestamp,
            )

            results[key] = risk
            self.previous_risks[key] = risk

        return results

    def get_risk(
        self,
        camera_id: int,
        track_id: int,
    ) -> Risk | None:
        return self.previous_risks.get((camera_id, track_id))

    def reset_track(self, camera_id: int, track_id: int) -> None:
        self._validate_track_key((camera_id, track_id))
        self.previous_risks.pop((camera_id, track_id), None)

    def reset(self) -> None:
        self.previous_risks.clear()
