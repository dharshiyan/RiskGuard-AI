
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(slots=True)
class Risk:
    """
    Represents the assessed risk associated with a tracked person.
    """

    track_id: int
    risk_score: float
    risk_level: RiskLevel

    reasons: list[str] = field(default_factory=list)

    timestamp: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if self.track_id < 0:
            raise ValueError("track_id cannot be negative")

        if not 0.0 <= self.risk_score <= 100.0:
            raise ValueError("risk_score must be between 0 and 100")

        if not isinstance(self.risk_level, RiskLevel):
            raise ValueError("risk_level must be a RiskLevel value")

        if any(not reason.strip() for reason in self.reasons):
            raise ValueError("Risk reasons cannot be empty")

    @property
    def is_high_risk(self) -> bool:
        return self.risk_level in {
            RiskLevel.HIGH,
            RiskLevel.CRITICAL,
        }

    def add_reason(self, reason: str) -> None:
        """Add an explanation for the assessed risk."""

        if not reason or not reason.strip():
            raise ValueError("Reason cannot be empty")

        self.reasons.append(reason.strip())
