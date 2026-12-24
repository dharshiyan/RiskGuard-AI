
from src.common import Detection, Frame
from src.tracking_engine.tracking_engine import TrackingEngine
from src.reid_engine.reid_engine import ReIDEngine


class TrackingReIDPipeline:
    """Coordinate camera-specific tracking and global person Re-ID."""

    def __init__(
        self,
        tracking_engine: TrackingEngine | None = None,
        reid_engine: ReIDEngine | None = None,
    ):
        self.tracking_engine = (
            tracking_engine
            if tracking_engine is not None
            else TrackingEngine()
        )

        self.reid_engine = (
            reid_engine
            if reid_engine is not None
            else ReIDEngine()
        )

    def register_camera(self, camera_id: int) -> None:
        """Register a camera with the tracking engine."""

        self.tracking_engine.register_camera(camera_id)

    def unregister_camera(self, camera_id: int) -> None:
        """Remove a camera and its tracking state."""

        self.tracking_engine.unregister_camera(camera_id)

    def process(
        self,
        frame: Frame,
        detections: list[Detection],
    ) -> dict:
        """
        Process one frame through tracking and Re-ID.

        Returns:
            {
                "camera_id": int,
                "frame_id": int,
                "tracks": list[Track],
                "identity_assignments": {
                    (camera_id, track_id): {
                        "identity_id": int | None,
                        "confidence": float,
                        "is_new": bool
                    }
                }
            }
        """

        if not isinstance(frame, Frame):
            raise TypeError("frame must be a Frame instance.")

        if not isinstance(detections, list):
            raise TypeError("detections must be provided as a list.")

        for detection in detections:
            if not isinstance(detection, Detection):
                raise TypeError(
                    "Every item in detections must be a Detection."
                )

        # Stage 1: Update camera-specific tracking.
        active_tracks = self.tracking_engine.update(
            frame=frame,
            detections=detections,
        )

        # Stage 2: Associate active person tracks with global identities.
        identity_assignments = self.reid_engine.process(
            frame=frame,
            tracks=active_tracks,
        )

        return {
            "camera_id": frame.camera_id,
            "frame_id": frame.frame_id,
            "tracks": active_tracks,
            "identity_assignments": identity_assignments,
        }

    def reset_camera(self, camera_id: int) -> None:
        """Reset tracking state for one camera."""

        self.tracking_engine.reset_camera(camera_id)

    def reset(self) -> None:
        """Reset tracking and global identity state."""

        self.tracking_engine.reset()
        self.reid_engine.reset()
