from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True)
class Identity:
    """
    Represents a person's global identity across multiple cameras.
    """

    identity_id: int

    first_seen: datetime = field(default_factory=datetime.now)
    last_seen: datetime = field(default_factory=datetime.now)

    camera_ids: set[int] = field(default_factory=set)
    track_ids: set[int] = field(default_factory=set)

    total_observations: int = 0

    def __post_init__(self):
        if self.identity_id < 0:
            raise ValueError("identity_id cannot be negative")

        if self.total_observations < 0:
            raise ValueError("total_observations cannot be negative")

    def add_observation(
        self,
        camera_id: int,
        track_id: int,
        timestamp: datetime | None = None,
    ) -> None:
        """Register a new observation of this identity."""

        if camera_id < 0:
            raise ValueError("camera_id cannot be negative")

        if track_id < 0:
            raise ValueError("track_id cannot be negative")

        current_time = timestamp or datetime.now()

        if current_time < self.last_seen:
            raise ValueError("Observation timestamp cannot move backwards")

        self.camera_ids.add(camera_id)
        self.track_ids.add(track_id)

        self.last_seen = current_time
        self.total_observations += 1

    @property
    def camera_count(self) -> int:
        return len(self.camera_ids)

    @property
    def duration_seconds(self) -> float:
        return (self.last_seen - self.first_seen).total_seconds()