
from datetime import datetime

import numpy as np

from src.common import Track, TrackStatus
from src.infrastructure.config.config_manager import ConfigManager
from src.reid_engine.identity_gallery import IdentityGallery


class CrossCameraAssociator:
    """Associate camera-specific tracks with global person identities."""

    def __init__(self, gallery: IdentityGallery | None = None):
        config = ConfigManager().reid["reid"]["association"]

        self.gallery = gallery if gallery is not None else IdentityGallery()

        self.cross_camera_enabled = config["cross_camera"]
        self.temporal_consistency = config["temporal_consistency"]
        self.minimum_confidence = float(config["minimum_confidence"])

        if not 0.0 <= self.minimum_confidence <= 1.0:
            raise ValueError("Minimum confidence must be between 0 and 1.")

    def associate(
        self,
        track: Track,
        feature: np.ndarray,
        timestamp: datetime | None = None,
    ) -> tuple[int | None, float, bool]:
        """
        Associate a tracked person with a global identity.

        Returns:
            (identity_id, confidence, is_new_identity)

            identity_id is None when a potentially valid match is rejected
            by the camera or temporal consistency checks.
        """

        if not isinstance(track, Track):
            raise TypeError("track must be a Track instance.")

        if track.status != TrackStatus.TRACKED:
            raise ValueError("Only active tracks can be associated.")

        if track.class_name.lower() != "person":
            raise ValueError("Only person tracks can be associated.")

        if timestamp is None:
            timestamp = track.last_seen

        if not isinstance(timestamp, datetime):
            raise TypeError("timestamp must be a datetime.")

        # Validate and normalize the feature before any gallery operation.
        feature = self.gallery._validate_feature(feature)

        camera_id = track.camera_id
        track_id = track.track_id

        existing_identity_id = self.gallery.get_track_identity(
            camera_id,
            track_id,
        )

        # Existing camera-track association is retained.
        if existing_identity_id is not None:
            identity_id, score, is_new = self.gallery.observe(
                camera_id,
                track_id,
                feature,
                timestamp,
            )
            return identity_id, score, is_new

        # If there are no identities yet, create the first identity.
        gallery_features = self.gallery.get_gallery_features()

        if not gallery_features:
            return self.gallery.observe(
                camera_id,
                track_id,
                feature,
                timestamp,
            )

        # Find the best appearance match across the global gallery.
        best_identity_id, best_score = self.gallery.matcher.find_best_match(
            feature,
            gallery_features,
        )

        # No sufficiently similar identity exists: create a new one.
        if best_identity_id is None:
            return self.gallery.observe(
                camera_id,
                track_id,
                feature,
                timestamp,
            )

        identity = self.gallery.get_identity(best_identity_id)

        if identity is None:
            raise RuntimeError("Matched identity is missing from the gallery.")

        # Do not merge two different tracks from the same camera.
        if camera_id in identity.camera_ids:
            return None, best_score, False
        # Reject observations that would move identity history backwards.
        if self.temporal_consistency and timestamp < identity.last_seen:
            return None, best_score, False

        # Check whether cross-camera association is enabled.
        if not self.cross_camera_enabled:
            return None, best_score, False

        # Apply the configured association confidence requirement.
        if best_score < self.minimum_confidence:
            return None, best_score, False




        # Gallery matching and associator validation agree on this identity.
        identity_id, score, is_new = self.gallery.observe(
            camera_id,
            track_id,
            feature,
            timestamp,
        )

        return identity_id, score, is_new

    def get_identity(
        self,
        camera_id: int,
        track_id: int,
    ) -> int | None:
        """Return the global identity assigned to a camera-track pair."""

        return self.gallery.get_track_identity(camera_id, track_id)

    def reset(self) -> None:
        """Clear all global identity associations."""

        self.gallery.reset()
