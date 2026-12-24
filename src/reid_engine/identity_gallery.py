
from datetime import datetime

import numpy as np

from src.common import Identity
from src.reid_engine.feature_matcher import FeatureMatcher
from src.infrastructure.config.config_manager import ConfigManager


class IdentityGallery:
    """Maintain global identities and their appearance features."""

    def __init__(self):
        config = ConfigManager().reid["reid"]

        self.matcher = FeatureMatcher()

        self.max_features = config["gallery"]["max_features_per_identity"]
        self.update_strategy = config["gallery"]["update_strategy"]

        if self.max_features <= 0:
            raise ValueError("Maximum features must be positive.")

        if self.update_strategy != "moving_average":
            raise ValueError(
                f"Unsupported gallery update strategy: "
                f"{self.update_strategy}"
            )

        self.identities: dict[int, Identity] = {}

        # Global identity -> normalized appearance prototype
        self.prototypes: dict[int, np.ndarray] = {}

        # Global identity -> recent appearance feature history
        self.feature_history: dict[int, list[np.ndarray]] = {}

        # (camera_id, track_id) -> global identity_id
        self.track_identity_map: dict[tuple[int, int], int] = {}

        self._next_identity_id = 1

    @staticmethod
    def _validate_feature(feature: np.ndarray) -> np.ndarray:
        if not isinstance(feature, np.ndarray):
            raise TypeError("Feature must be a NumPy array.")

        if feature.ndim != 1 or feature.size == 0:
            raise ValueError("Feature must be a non-empty 1D vector.")

        if not np.issubdtype(feature.dtype, np.number):
            raise TypeError("Feature must contain numeric values.")

        feature = feature.astype(np.float32, copy=True)

        if not np.isfinite(feature).all():
            raise ValueError("Feature contains invalid values.")

        norm = np.linalg.norm(feature)

        if norm <= 1e-12:
            raise ValueError("Feature cannot be a zero vector.")

        return feature / norm

    def _create_identity(
        self,
        camera_id: int,
        track_id: int,
        feature: np.ndarray,
        timestamp: datetime,
    ) -> int:

        identity_id = self._next_identity_id
        self._next_identity_id += 1

        identity = Identity(
            identity_id=identity_id,
            first_seen=timestamp,
            last_seen=timestamp,
        )

        identity.add_observation(
            camera_id=camera_id,
            track_id=track_id,
            timestamp=timestamp,
        )

        self.identities[identity_id] = identity
        self.prototypes[identity_id] = feature.copy()
        self.feature_history[identity_id] = [feature.copy()]

        self.track_identity_map[(camera_id, track_id)] = identity_id

        return identity_id

    def _update_identity(
        self,
        identity_id: int,
        camera_id: int,
        track_id: int,
        feature: np.ndarray,
        timestamp: datetime,
    ) -> None:

        identity = self.identities[identity_id]

        identity.add_observation(
            camera_id=camera_id,
            track_id=track_id,
            timestamp=timestamp,
        )

        history = self.feature_history[identity_id]
        history.append(feature.copy())

        if len(history) > self.max_features:
            history.pop(0)

        # Update the normalized prototype using a running mean.
        old_prototype = self.prototypes[identity_id]

        updated = old_prototype + (feature - old_prototype) / (
            identity.total_observations
        )

        norm = np.linalg.norm(updated)

        if norm > 1e-12:
            self.prototypes[identity_id] = (
                updated / norm
            ).astype(np.float32)

    def observe(
        self,
        camera_id: int,
        track_id: int,
        feature: np.ndarray,
        timestamp: datetime | None = None,
    ) -> tuple[int, float, bool]:

        """Register an observation and return identity, score and new flag."""

        if not isinstance(camera_id, int) or camera_id < 0:
            raise ValueError("camera_id must be a non-negative integer.")

        if not isinstance(track_id, int) or track_id < 0:
            raise ValueError("track_id must be a non-negative integer.")

        if timestamp is None:
            timestamp = datetime.now()

        if not isinstance(timestamp, datetime):
            raise TypeError("timestamp must be a datetime.")

        feature = self._validate_feature(feature)

        track_key = (camera_id, track_id)

        # Previously associated camera-track pair.
        if track_key in self.track_identity_map:
            identity_id = self.track_identity_map[track_key]

            self._update_identity(
                identity_id,
                camera_id,
                track_id,
                feature,
                timestamp,
            )

            return identity_id, 1.0, False

        # Compare a new camera-track pair against global identities.
        if self.prototypes:
            identity_id, score = self.matcher.find_best_match(
                feature,
                self.prototypes,
            )
        else:
            identity_id, score = None, 0.0

        if identity_id is not None:
            self.track_identity_map[track_key] = identity_id

            self._update_identity(
                identity_id,
                camera_id,
                track_id,
                feature,
                timestamp,
            )

            return identity_id, score, False

        # No sufficiently similar identity exists.
        identity_id = self._create_identity(
            camera_id,
            track_id,
            feature,
            timestamp,
        )

        return identity_id, 1.0, True

    def get_identity(self, identity_id: int) -> Identity | None:
        return self.identities.get(identity_id)

    def get_track_identity(
        self,
        camera_id: int,
        track_id: int,
    ) -> int | None:
        return self.track_identity_map.get((camera_id, track_id))

    def get_gallery_features(self) -> dict[int, np.ndarray]:
        return {
            identity_id: feature.copy()
            for identity_id, feature in self.prototypes.items()
        }

    def get_all_identities(self) -> dict[int, Identity]:
        return self.identities.copy()

    def reset(self) -> None:
        self.identities.clear()
        self.prototypes.clear()
        self.feature_history.clear()
        self.track_identity_map.clear()
        self._next_identity_id = 1
