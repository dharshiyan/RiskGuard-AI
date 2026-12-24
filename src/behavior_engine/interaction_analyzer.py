from datetime import datetime
from itertools import combinations

from src.common import Track, TrackStatus


class InteractionAnalyzer:
    """
    Detects close interactions between tracked people.

    This module detects proximity and maintains temporal interaction
    history. It does not independently classify fighting.
    """

    def __init__(
        self,
        distance_threshold: float = 1.5,
        minimum_observations: int = 3,
        history_size: int = 30,
        maximum_gap_seconds: float = 0.5,
    ):
        if distance_threshold <= 0:
            raise ValueError("Distance threshold must be positive.")

        if minimum_observations < 1:
            raise ValueError("Minimum observations must be at least 1.")

        if history_size < minimum_observations:
            raise ValueError(
                "History size cannot be smaller than minimum observations."
            )

        if maximum_gap_seconds <= 0:
            raise ValueError("Maximum gap must be positive.")

        self.distance_threshold = distance_threshold
        self.minimum_observations = minimum_observations
        self.history_size = history_size
        self.maximum_gap_seconds = maximum_gap_seconds

        # (camera_id, track_id_1, track_id_2) -> interaction state
        self.interactions = {}

    @staticmethod
    def _get_person_center(track: Track) -> tuple[float, float]:
        return track.bbox.center

    @staticmethod
    def _get_person_height(track: Track) -> float:
        return float(track.bbox.height)

    def _calculate_normalized_distance(
        self,
        track_a: Track,
        track_b: Track,
    ) -> float:
        center_a = self._get_person_center(track_a)
        center_b = self._get_person_center(track_b)

        dx = center_a[0] - center_b[0]
        dy = center_a[1] - center_b[1]

        distance = (dx**2 + dy**2) ** 0.5

        average_height = (
            self._get_person_height(track_a)
            + self._get_person_height(track_b)
        ) / 2.0

        if average_height <= 0:
            raise ValueError("Person bounding-box height must be positive.")

        return distance / average_height

    @staticmethod
    def _validate_track(track: Track) -> None:
        if not isinstance(track, Track):
            raise TypeError("Every item must be a Track.")

        if track.camera_id < 0 or track.track_id < 0:
            raise ValueError("Camera and track IDs must be nonnegative.")

    def process(self, tracks: list[Track]) -> list[dict]:
        """
        Analyse person pairs in the supplied tracks.

        Returns candidate interactions, including whether the pair
        has met the minimum consecutive-observation requirement.
        """

        if not isinstance(tracks, list):
            raise TypeError("Tracks must be provided as a list.")

        for track in tracks:
            self._validate_track(track)

        camera_tracks: dict[int, list[Track]] = {}

        for track in tracks:
            if track.status != TrackStatus.TRACKED:
                continue

            if track.class_name.lower() != "person":
                continue

            if track.bbox.height <= 0:
                continue

            camera_tracks.setdefault(track.camera_id, []).append(track)

        current_pair_keys = set()
        results = []

        for camera_id, people in camera_tracks.items():
            for track_a, track_b in combinations(people, 2):

                if track_a.track_id == track_b.track_id:
                    continue

                track_id_1, track_id_2 = sorted(
                    (track_a.track_id, track_b.track_id)
                )

                pair_key = (camera_id, track_id_1, track_id_2)

                normalized_distance = self._calculate_normalized_distance(
                    track_a,
                    track_b,
                )

                if normalized_distance > self.distance_threshold:
                    self.interactions.pop(pair_key, None)
                    continue

                current_pair_keys.add(pair_key)

                timestamp = max(
                    track_a.last_seen,
                    track_b.last_seen,
                )

                previous = self.interactions.get(pair_key)


                if previous is None:
                    state = {
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "consecutive_observations": 1,
                        "history": [(timestamp, normalized_distance)],
                    }

                else:
                    elapsed = (
                        timestamp - previous["last_seen"]
                    ).total_seconds()

                    if elapsed < 0:
                        raise ValueError(
                            "Interaction timestamp cannot move backwards."
                        )

                    # Ignore duplicate timestamps instead of appending
                    # the same observation more than once.
                    if elapsed == 0:
                        state = previous

                    elif elapsed > self.maximum_gap_seconds:
                        state = {
                            "first_seen": timestamp,
                            "last_seen": timestamp,
                            "consecutive_observations": 1,
                            "history": [(timestamp, normalized_distance)],
                        }

                    else:
                        history = (
                            previous["history"][-self.history_size + 1:]
                            + [(timestamp, normalized_distance)]
                        )

                        state = {
                            "first_seen": previous["first_seen"],
                            "last_seen": timestamp,
                            "consecutive_observations": (
                                previous["consecutive_observations"] + 1
                            ),
                            "history": history,
                        }
                self.interactions[pair_key] = state

                results.append({
                    "camera_id": camera_id,
                    "track_ids": (track_id_1, track_id_2),
                    "normalized_distance": round(
                        normalized_distance, 4
                    ),
                    "consecutive_observations": (
                        state["consecutive_observations"]
                    ),
                    "first_seen": state["first_seen"],
                    "last_seen": state["last_seen"],
                    "confirmed": (
                        state["consecutive_observations"]
                        >= self.minimum_observations
                    ),
                    "history": list(state["history"]),
                })

            # Clear old pairs that are no longer close in this camera.
            for pair_key in list(self.interactions):
                if pair_key[0] == camera_id and pair_key not in current_pair_keys:
                    self.interactions.pop(pair_key, None)

        return results

    def reset_camera(self, camera_id: int) -> None:
        if not isinstance(camera_id, int) or isinstance(camera_id, bool):
            raise TypeError("Camera ID must be an integer.")

        if camera_id < 0:
            raise ValueError("Camera ID must be nonnegative.")

        for pair_key in list(self.interactions):
            if pair_key[0] == camera_id:
                self.interactions.pop(pair_key)

    def reset(self) -> None:
        self.interactions.clear()