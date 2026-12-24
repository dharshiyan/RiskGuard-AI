from datetime import datetime
from math import isfinite


class FightingDetector:
    """
    Rule-based fighting candidate detector.

    Analyses pairwise interaction history and returns a likelihood
    score. It is not a trained fighting classifier.
    """

    def __init__(
        self,
        minimum_observations: int = 5,
        motion_threshold: float = 1.5,
        candidate_threshold: float = 0.65,
        maximum_history: int = 30,
    ):
        if minimum_observations < 3:
            raise ValueError("Minimum observations must be at least 3.")

        if motion_threshold <= 0:
            raise ValueError("Motion threshold must be positive.")

        if not 0.0 <= candidate_threshold <= 1.0:
            raise ValueError("Candidate threshold must be between 0 and 1.")

        if maximum_history < minimum_observations:
            raise ValueError(
                "Maximum history cannot be smaller than minimum observations."
            )

        self.minimum_observations = minimum_observations
        self.motion_threshold = motion_threshold
        self.candidate_threshold = candidate_threshold
        self.maximum_history = maximum_history

    @staticmethod
    def _validate_interaction(interaction: dict) -> None:
        if not isinstance(interaction, dict):
            raise TypeError("Each interaction must be a dictionary.")

        required = {
            "camera_id",
            "track_ids",
            "normalized_distance",
            "consecutive_observations",
            "history",
        }

        missing = required - interaction.keys()

        if missing:
            raise ValueError(
                f"Missing interaction fields: {sorted(missing)}"
            )

        camera_id = interaction["camera_id"]

        if (
            not isinstance(camera_id, int)
            or isinstance(camera_id, bool)
            or camera_id < 0
        ):
            raise ValueError("Invalid camera ID.")

        track_ids = interaction["track_ids"]

        if (
            not isinstance(track_ids, (tuple, list))
            or len(track_ids) != 2
            or any(
                not isinstance(track_id, int)
                or isinstance(track_id, bool)
                or track_id < 0
                for track_id in track_ids
            )
            or track_ids[0] >= track_ids[1]
        ):
            raise ValueError("Invalid person-pair track IDs.")

        distance = interaction["normalized_distance"]

        if (
            isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not isfinite(distance)
            or distance < 0
        ):
            raise ValueError("Invalid normalized distance.")

        observations = interaction["consecutive_observations"]

        if (
            not isinstance(observations, int)
            or isinstance(observations, bool)
            or observations < 1
        ):
            raise ValueError("Invalid observation count.")

        history = interaction["history"]

        if not isinstance(history, (list, tuple)):
            raise TypeError("Interaction history must be a list or tuple.")

        previous_timestamp = None

        for item in history:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("Invalid interaction history entry.")

            timestamp, historical_distance = item

            if not isinstance(timestamp, datetime):
                raise TypeError("History timestamps must be datetime objects.")

            if (
                isinstance(historical_distance, bool)
                or not isinstance(historical_distance, (int, float))
                or not isfinite(historical_distance)
                or historical_distance < 0
            ):
                raise ValueError("Invalid historical distance.")

            if (
                previous_timestamp is not None
                and timestamp <= previous_timestamp
            ):
                raise ValueError(
                    "Interaction history timestamps must increase."
                )

            previous_timestamp = timestamp

    def _calculate_motion_score(self, history: list) -> tuple[float, int]:
        """
        Calculate normalized relative-distance movement.

        This measures changes in pair separation, not actual body
        or limb velocity.
        """

        rates = []

        for index in range(1, len(history)):
            previous_time, previous_distance = history[index - 1]
            current_time, current_distance = history[index]

            elapsed = (current_time - previous_time).total_seconds()

            if elapsed <= 0:
                continue

            rate = abs(current_distance - previous_distance) / elapsed
            rates.append(rate)

        if not rates:
            return 0.0, 0

        average_rate = sum(rates) / len(rates)

        motion_score = min(
            average_rate / self.motion_threshold,
            1.0,
        )

        # Count repeated changes in the direction of separation.
        directions = []

        for index in range(1, len(history)):
            change = history[index][1] - history[index - 1][1]

            if abs(change) < 0.01:
                continue

            directions.append(1 if change > 0 else -1)

        reversals = sum(
            directions[index] != directions[index - 1]
            for index in range(1, len(directions))
        )

        return motion_score, reversals

    def process(self, interactions: list[dict]) -> list[dict]:
        if not isinstance(interactions, list):
            raise TypeError("Interactions must be provided as a list.")

        results = []
        seen_pairs = set()

        for interaction in interactions:
            self._validate_interaction(interaction)

            camera_id = interaction["camera_id"]
            track_ids = tuple(interaction["track_ids"])
            pair_key = (camera_id, *track_ids)

            if pair_key in seen_pairs:
                raise ValueError("Duplicate person pair in interactions.")

            seen_pairs.add(pair_key)

            history = list(interaction["history"])[-self.maximum_history:]

            if len(history) < self.minimum_observations:
                continue

            motion_score, reversals = self._calculate_motion_score(history)

            distance = interaction["normalized_distance"]

            # Proximity is weak supporting evidence, not proof of fighting.
            proximity_score = max(0.0, 1.0 - distance / 1.5)

            reversal_score = min(
                reversals / max(len(history) - 2, 1),
                1.0,
            )

            persistence_score = min(
                interaction["consecutive_observations"]
                / (self.minimum_observations * 3),
                1.0,
            )

            likelihood = (
                0.10 * proximity_score
                + 0.50 * motion_score
                + 0.25 * reversal_score
                + 0.15 * persistence_score
            )

            likelihood = round(
                max(0.0, min(likelihood, 1.0)),
                4,
            )

            results.append({
                "camera_id": camera_id,
                "track_ids": track_ids,
                "fighting_likelihood": likelihood,
                "candidate": likelihood >= self.candidate_threshold,
                "motion_score": round(motion_score, 4),
                "reversal_count": reversals,
                "proximity_score": round(proximity_score, 4),
                "persistence_score": round(persistence_score, 4),
                "observations": len(history),
                "evidence": [
                    "close_proximity" if proximity_score > 0 else None,
                    "relative_distance_motion" if motion_score > 0 else None,
                    "repeated_direction_changes" if reversals > 0 else None,
                ],
            })

            results[-1]["evidence"] = [
                item for item in results[-1]["evidence"]
                if item is not None
            ]

        return results