from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class BehaviorType(Enum):
    UNKNOWN = "unknown"
    WALKING = "walking"
    RUNNING = "running"
    STANDING = "standing"
    LOITERING = "loitering"
    FALLING = "falling"
    FIGHTING = "fighting"


@dataclass(slots=True)
class Behavior:
    """
    Represents a behavior observed for a tracked person.
    """

    track_id: int
    behavior_type: BehaviorType

    confidence: float

    start_time: datetime = field(default_factory=datetime.now)
    end_time: datetime | None = None

    def __post_init__(self):
        if self.track_id < 0:
            raise ValueError("track_id cannot be negative")

        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")

        if self.end_time is not None and self.end_time < self.start_time:
            raise ValueError("end_time cannot be before start_time")

    @property
    def duration_seconds(self) -> float:
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    @property
    def is_active(self) -> bool:
        return self.end_time is None

    def finish(self, timestamp: datetime | None = None) -> None:
        """Mark the behavior observation as completed."""

        if self.end_time is not None:
            return

        end = timestamp or datetime.now()

        if end < self.start_time:
            raise ValueError("End time cannot be before start time")

        self.end_time = end