
from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from src.common import Detection, Frame
from src.infrastructure.config import ConfigManager


class ByteTrackAdapter:
    """
    Adapter between RiskGuard-AI detections and Ultralytics ByteTrack.

    Each camera must have its own ByteTrackAdapter instance.
    The YOLO detector can remain shared across cameras.
    """

    OUTPUT_COLUMNS = (
        "x1",
        "y1",
        "x2",
        "y2",
        "track_id",
        "confidence",
        "class_id",
        "detection_index",
    )

    def __init__(self, camera_id: int):
        if camera_id < 0:
            raise ValueError("camera_id cannot be negative")

        self.camera_id = camera_id
        self.last_frame_id = None

        config = ConfigManager()
        tracking_cfg = config.tracking["tracking"]

        tracker_args = SimpleNamespace(
            track_high_thresh=tracking_cfg["bytetrack"]["track_high_thresh"],
            track_low_thresh=tracking_cfg["bytetrack"]["track_low_thresh"],
            new_track_thresh=tracking_cfg["bytetrack"]["new_track_thresh"],
            track_buffer=tracking_cfg["bytetrack"]["track_buffer"],
            match_thresh=tracking_cfg["bytetrack"]["match_thresh"],
            fuse_score=tracking_cfg["bytetrack"]["fuse_score"],
        )

        self.tracker = BYTETracker(
            args=tracker_args,
        )

    def _convert_detections(
        self,
        detections: list[Detection],
        image_shape: tuple[int, int],
    ) -> Boxes:
        """
        Convert project Detection objects into Ultralytics Boxes.

        Expected Boxes data format:
        [x1, y1, x2, y2, confidence, class_id]
        """

        height, width = image_shape

        if not detections:
            data = np.empty((0, 6), dtype=np.float32)
        else:
            data = np.asarray(
                [
                    [
                        detection.bbox.x1,
                        detection.bbox.y1,
                        detection.bbox.x2,
                        detection.bbox.y2,
                        detection.confidence,
                        detection.class_id,
                    ]
                    for detection in detections
                ],
                dtype=np.float32,
            )

        return Boxes(
            boxes=data,
            orig_shape=(height, width),
        )

    def update(
        self,
        frame: Frame,
        detections: list[Detection],
    ) -> np.ndarray:
        """
        Update ByteTrack using detections from one camera frame.

        Returns:
            NumPy array with columns:
            [x1, y1, x2, y2, track_id, confidence, class_id, detection_index]
        """

        if frame.camera_id != self.camera_id:
            raise ValueError(
                f"Frame belongs to camera {frame.camera_id}, "
                f"but this tracker belongs to camera {self.camera_id}"
            )

        if (
            self.last_frame_id is not None
            and frame.frame_id <= self.last_frame_id
        ):
            raise ValueError("Frame IDs must increase for each camera")

        if frame.image is None or frame.image.ndim < 2:
            raise ValueError("Frame must contain a valid image")

        results = self._convert_detections(
            detections=detections,
            image_shape=frame.image.shape[:2],
        )

        tracks = self.tracker.update(results)

        self.last_frame_id = frame.frame_id

        return np.asarray(
            tracks,
            dtype=np.float32,
        ).reshape(-1, 8)

    def reset(self) -> None:
        """Reset tracking state for this camera."""

        self.tracker.reset()
        self.last_frame_id = None
