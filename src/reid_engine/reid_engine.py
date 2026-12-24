
from datetime import datetime

import numpy as np

from src.common import Frame, Track, TrackStatus
from src.reid_engine.crop_extractor import PersonCropExtractor
from src.reid_engine.feature_extractor import OSNetFeatureExtractor
from src.reid_engine.identity_gallery import IdentityGallery
from src.reid_engine.cross_camera_associator import CrossCameraAssociator


class ReIDEngine:
    """Coordinate person feature extraction and global identity association."""

    def __init__(
        self,
        crop_extractor: PersonCropExtractor | None = None,
        feature_extractor: OSNetFeatureExtractor | None = None,
        gallery: IdentityGallery | None = None,
        associator: CrossCameraAssociator | None = None,
    ):
        self.crop_extractor = (
            crop_extractor if crop_extractor is not None
            else PersonCropExtractor()
        )

        self.feature_extractor = (
            feature_extractor if feature_extractor is not None
            else OSNetFeatureExtractor()
        )

        self.gallery = gallery if gallery is not None else IdentityGallery()

        self.associator = (
            associator if associator is not None
            else CrossCameraAssociator(self.gallery)
        )

        if self.associator.gallery is not self.gallery:
            raise ValueError(
                "Associator and ReIDEngine must use the same gallery."
            )

    def process(
        self,
        frame: Frame,
        tracks: list[Track],
    ) -> dict[tuple[int, int], dict]:
        """
        Process active person tracks from one camera frame.

        Returns:
            {
                (camera_id, track_id): {
                    "identity_id": int | None,
                    "confidence": float,
                    "is_new": bool
                }
            }
        """

        if not isinstance(frame, Frame):
            raise TypeError("frame must be a Frame instance.")

        if not isinstance(tracks, list):
            raise TypeError("tracks must be provided as a list.")

        if frame.image is None or not isinstance(frame.image, np.ndarray):
            raise ValueError("Frame must contain a valid image.")

        if frame.image.ndim != 3 or frame.image.shape[2] != 3:
            raise ValueError("Frame image must have three color channels.")

        if frame.image.shape[0] == 0 or frame.image.shape[1] == 0:
            raise ValueError("Frame image cannot be empty.")

        # Select active person tracks belonging to this frame and camera.
        valid_tracks = []

        for track in tracks:
            if not isinstance(track, Track):
                raise TypeError("Every item in tracks must be a Track.")

            if track.camera_id != frame.camera_id:
                raise ValueError(
                    "Track camera_id does not match frame camera_id."
                )

            if track.frame_id != frame.frame_id:
                raise ValueError(
                    "Track frame_id does not match frame frame_id."
                )

            if (
                track.status == TrackStatus.TRACKED
                and track.class_name.lower() == "person"
            ):
                valid_tracks.append(track)

        if not valid_tracks:
            return {}

        # Extract person crops.
        crops = [
            self.crop_extractor.extract(frame, track)
            for track in valid_tracks
        ]

        # Extract all appearance features in batches.
        features = self.feature_extractor.extract(crops)

        if features.ndim != 2 or features.shape[0] != len(valid_tracks):
            raise RuntimeError(
                "Feature extractor returned an invalid feature batch."
            )

        # Associate each feature with its global identity.
        assignments = {}

        for track, feature in zip(valid_tracks, features):
            identity_id, confidence, is_new = self.associator.associate(
                track=track,
                feature=feature,
                timestamp=track.last_seen,
            )

            assignments[(track.camera_id, track.track_id)] = {
                "identity_id": identity_id,
                "confidence": float(confidence),
                "is_new": is_new,
            }

        return assignments

    def get_identity(self, identity_id: int):
        """Retrieve a global identity."""

        return self.gallery.get_identity(identity_id)

    def get_track_identity(
        self,
        camera_id: int,
        track_id: int,
    ) -> int | None:
        """Retrieve the global identity for a camera-specific track."""

        return self.gallery.get_track_identity(camera_id, track_id)

    def get_all_identities(self):
        """Retrieve all registered global identities."""

        return self.gallery.get_all_identities()

    def reset(self) -> None:
        """Reset all global identity information."""

        self.associator.reset()
