
import numpy as np

from src.common import Frame, Track, TrackStatus


class PersonCropExtractor:
    """
    Extracts person image crops using tracking bounding boxes.
    """

    def extract(self, frame: Frame, track: Track) -> np.ndarray:

        if frame.image is None:
            raise ValueError("Frame image cannot be None")

        if not isinstance(frame.image, np.ndarray):
            raise ValueError("Frame image must be a NumPy array")

        if frame.image.ndim != 3 or frame.image.shape[2] != 3:
            raise ValueError("Frame image must have 3 color channels")

        if frame.image.shape[0] == 0 or frame.image.shape[1] == 0:
            raise ValueError("Frame image cannot be empty")

        if frame.camera_id != track.camera_id:
            raise ValueError("Frame and track camera IDs do not match")

        if frame.frame_id != track.frame_id:
            raise ValueError("Track does not belong to the current frame")

        if track.status != TrackStatus.TRACKED:
            raise ValueError("Cannot extract crops from inactive tracks")

        if track.class_name.lower() != "person":
            raise ValueError("Track does not represent a person")

        height, width = frame.image.shape[:2]
        bbox = track.bbox

        x1 = max(0, int(np.floor(bbox.x1)))
        y1 = max(0, int(np.floor(bbox.y1)))
        x2 = min(width, int(np.ceil(bbox.x2)))
        y2 = min(height, int(np.ceil(bbox.y2)))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding box does not overlap the frame")

        crop = frame.image[y1:y2, x1:x2]

        if crop.size == 0:
            raise ValueError("Extracted person crop is empty")

        return np.ascontiguousarray(crop)
