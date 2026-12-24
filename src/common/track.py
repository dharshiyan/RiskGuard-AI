
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from .bbox import BoundingBox
from .detection import Detection


class TrackStatus(Enum):
    """Lifecycle states of an object track."""

    TRACKED = "tracked"
    LOST = "lost"
    REMOVED = "removed"


@dataclass(slots=True)
class Track:
    """
    Represents a tracked object across video frames.

    A Track connects multiple detections belonging to
    the same object within a camera stream.
    """

    track_id: int
    camera_id: int

    bbox: BoundingBox
    confidence: float

    class_id: int
    class_name: str

    frame_id: int

    first_seen: datetime = field(default_factory=datetime.now)
    last_seen: datetime = field(default_factory=datetime.now)

    hits: int = 1
    missed_frames: int = 0

    status: TrackStatus = TrackStatus.TRACKED

    def __post_init__(self):
        if self.track_id < 0:
            raise ValueError("track_id cannot be negative")

        if self.camera_id < 0:
            raise ValueError("camera_id cannot be negative")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        if self.hits < 1:
            raise ValueError("hits must be at least 1")

        if self.missed_frames < 0:
            raise ValueError("missed_frames cannot be negative")

    def update_from_detection(
        self,
        detection: Detection,
        frame_id: int,
        timestamp: datetime | None = None,
    ) -> None:
        """
        Update the track using a newly associated detection.
        """

        if self.status == TrackStatus.REMOVED:
            raise ValueError("Cannot update a removed track")

        if frame_id < self.frame_id:
            raise ValueError("frame_id cannot move backwards")

        current_time = timestamp or datetime.now()

        self.bbox = detection.bbox
        self.confidence = detection.confidence

        self.class_id = detection.class_id
        self.class_name = detection.class_name

        self.frame_id = frame_id
        self.last_seen = current_time

        self.hits += 1
        self.missed_frames = 0

        self.status = TrackStatus.TRACKED

    def mark_missed(self) -> None:
        """
        Mark the track as temporarily undetected.
        """

        if self.status == TrackStatus.REMOVED:
            return

        self.missed_frames += 1
        self.status = TrackStatus.LOST

    def mark_removed(self) -> None:
        """
        Permanently terminate the track.
        """

        self.status = TrackStatus.REMOVED

    @property
    def is_active(self) -> bool:
        """Check whether the track is currently tracked."""

        return self.status == TrackStatus.TRACKED

    @property
    def duration_seconds(self) -> float:
        """Calculate the elapsed time since the first detection."""

        return (self.last_seen - self.first_seen).total_seconds()
