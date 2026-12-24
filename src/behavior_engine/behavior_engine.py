
from collections import deque
from datetime import datetime

from src.common import Behavior, BehaviorType, Track, TrackStatus
from src.infrastructure.config.config_manager import ConfigManager
from src.behavior_engine.interaction_analyzer import InteractionAnalyzer
from src.behavior_engine.fighting_detector import FightingDetector

class BehaviorEngine:
    """
    Classifies basic person movement using tracking history.

    Movement speed is normalized by bounding-box height and time.
    This is a heuristic, not a calibrated physical speed measurement.
    """

    STANDING_SPEED = 0.15
    WALKING_SPEED = 1.0

    def __init__(self):
        config = ConfigManager().behavior["behavior"]

        self.enabled = config["enabled"]
        self.minimum_observations = config["temporal"]["minimum_observations"]
        self.observation_window = config["temporal"]["observation_window"]
        self.minimum_confidence = config["confidence"]["minimum_threshold"]
        self.loitering_threshold = config["activities"]["loitering"]["duration_threshold"]
        self.interaction_analyzer = InteractionAnalyzer()
        self.fighting_detector = FightingDetector()
        self.fighting_candidates: list[dict] = []

        if self.minimum_observations < 2:
            raise ValueError("minimum_observations must be at least 2")

        if self.observation_window < self.minimum_observations:
            raise ValueError(
                "observation_window must be >= minimum_observations"
            )

        if self.loitering_threshold < 0:
            raise ValueError("loitering duration cannot be negative")

        self.histories: dict[tuple[int, int], deque] = {}
        self.active_behaviors: dict[tuple[int, int], Behavior] = {}

        # Tracks continuous standing independently of the rolling window.
        self.standing_since: dict[tuple[int, int], datetime] = {}

    @staticmethod
    def _get_position(track: Track) -> tuple[float, float]:
        """Return the bottom-centre position of a person's bounding box."""
        return (
            (track.bbox.x1 + track.bbox.x2) / 2.0,
            float(track.bbox.y2),
        )

    @staticmethod
    def _calculate_speed(history: deque) -> float:
        """Calculate normalized displacement in body-heights per second."""
        if len(history) < 2:
            return 0.0

        first_position, first_time, _ = history[0]
        last_position, last_time, last_height = history[-1]

        elapsed = (last_time - first_time).total_seconds()

        if elapsed <= 0 or last_height <= 0:
            return 0.0

        dx = last_position[0] - first_position[0]
        dy = last_position[1] - first_position[1]
        distance = (dx**2 + dy**2) ** 0.5

        return distance / last_height / elapsed

    def _classify(
        self,
        key: tuple[int, int],
        speed: float,
        timestamp: datetime,
    ) -> tuple[BehaviorType, float]:

        if speed <= self.STANDING_SPEED:
            if key not in self.standing_since:
                self.standing_since[key] = timestamp

            standing_duration = (
                timestamp - self.standing_since[key]
            ).total_seconds()

            if standing_duration >= self.loitering_threshold:
                return BehaviorType.LOITERING, 0.90

            return BehaviorType.STANDING, 0.85

        # Any movement above the standing threshold interrupts
        # continuous standing.
        self.standing_since.pop(key, None)

        if speed <= self.WALKING_SPEED:
            return BehaviorType.WALKING, 0.85

        return BehaviorType.RUNNING, 0.90

    def _update_behavior(
        self,
        key: tuple[int, int],
        behavior_type: BehaviorType,
        confidence: float,
        timestamp: datetime,
    ) -> Behavior:

        current = self.active_behaviors.get(key)

        if current is not None and current.behavior_type == behavior_type:
            current.confidence = confidence
            return current

        if current is not None:
            current.finish(timestamp)

        behavior = Behavior(
            track_id=key[1],
            behavior_type=behavior_type,
            confidence=confidence,
            start_time=timestamp,
        )

        self.active_behaviors[key] = behavior
        return behavior

    def process(
        self,
        tracks: list[Track],
    ) -> dict[tuple[int, int], Behavior]:
        """
        Process active person tracks.

        Returns current behaviors keyed by (camera_id, track_id).
        Fighting candidates override individual movement classifications.
        """
        if not isinstance(tracks, list):
            raise TypeError("tracks must be a list")

        if any(not isinstance(track, Track) for track in tracks):
            raise TypeError("Every item must be a Track")

        if not self.enabled:
            return {}

        results = {}

        for track in tracks:
            if track.status != TrackStatus.TRACKED:
                continue

            if track.class_name.lower() != "person":
                continue

            key = (track.camera_id, track.track_id)
            timestamp = track.last_seen

            position = self._get_position(track)
            height = max(float(track.bbox.height), 1.0)

            history = self.histories.setdefault(
                key,
                deque(maxlen=self.observation_window),
            )

            # Ignore duplicate or out-of-order observations.
            if history and timestamp <= history[-1][1]:
                current = self.active_behaviors.get(key)

                if current is not None:
                    results[key] = current

                continue

            history.append((position, timestamp, height))

            if len(history) < self.minimum_observations:
                behavior = self._update_behavior(
                    key,
                    BehaviorType.UNKNOWN,
                    0.0,
                    timestamp,
                )
                results[key] = behavior
                continue

            speed = self._calculate_speed(history)

            behavior_type, confidence = self._classify(
                key,
                speed,
                timestamp,
            )

            if confidence < self.minimum_confidence:
                behavior_type = BehaviorType.UNKNOWN
                confidence = 0.0

            behavior = self._update_behavior(
                key,
                behavior_type,
                confidence,
                timestamp,
            )

            results[key] = behavior

        # Run pairwise fighting analysis once after movement classification.
        fighting_behaviors = self._process_fighting(tracks)

        # Fighting candidates take priority over movement classification.
        results.update(fighting_behaviors)

        return results

    def get_behavior(
        self,
        camera_id: int,
        track_id: int,
    ) -> Behavior | None:
        return self.active_behaviors.get((camera_id, track_id))

    def reset_track(self, camera_id: int, track_id: int) -> None:
        key = (camera_id, track_id)

        behavior = self.active_behaviors.pop(key, None)

        if behavior is not None:
            behavior.finish()

        self.histories.pop(key, None)
        self.standing_since.pop(key, None)

    def reset(self) -> None:
        for behavior in self.active_behaviors.values():
            behavior.finish()

        self.active_behaviors.clear()
        self.histories.clear()
        self.standing_since.clear()

        self.fighting_candidates = []
        self.interaction_analyzer.reset()


    def process_interactions(self, tracks: list[Track]) -> list[dict]:
        """
        Analyse interactions between tracked people.

        Returns candidate person-pair interactions.
        This does not independently classify fighting.
        """
        if not isinstance(tracks, list):
            raise TypeError("Tracks must be provided as a list.")

        return self.interaction_analyzer.process(tracks)


    def reset_interactions(self) -> None:
        """Reset all person-pair interaction histories."""
        self.interaction_analyzer.reset()


    def _process_fighting(self, tracks: list[Track]) -> dict:
        """
        Detect fighting candidates and update both participants'
        individual behavior records.
        """
        interactions = self.interaction_analyzer.process(tracks)

        self.fighting_candidates = self.fighting_detector.process(interactions)

        fighting_behaviors = {}

        for candidate in self.fighting_candidates:
            if not candidate["candidate"]:
                continue

            camera_id = candidate["camera_id"]
            confidence = candidate["fighting_likelihood"]

            timestamp = next(
                (
                    interaction["history"][-1][0]
                    for interaction in interactions
                    if interaction["camera_id"] == camera_id
                    and tuple(interaction["track_ids"]) == candidate["track_ids"]
                ),
                datetime.now(),
            )

            for track_id in candidate["track_ids"]:
                key = (camera_id, track_id)

                behavior = self._update_behavior(
                    key,
                    BehaviorType.FIGHTING,
                    confidence,
                    timestamp,
                )

                fighting_behaviors[key] = behavior

        return fighting_behaviors