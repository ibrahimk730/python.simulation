"""Validated claim data models."""

from dataclasses import dataclass
from enum import IntEnum
import math


class ClaimType(IntEnum):
    FREE = 0
    BLOCKED = 1
    CONGESTED = 2


@dataclass(frozen=True)
class OccupancyClaim:
    sender_id: int
    target_cell: tuple[int, int]
    claim: ClaimType
    timestamp: int
    confidence: float = 1.0
    is_malicious: bool = False
    claim_id: str | None = None
    report_time_trust: float | None = None

    def __post_init__(self):
        cell = self.target_cell
        if not isinstance(cell, (tuple, list)) or len(cell) != 2:
            raise ValueError("target_cell must contain exactly two integers")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in cell):
            raise ValueError("target_cell must contain exactly two integers")
        if isinstance(self.timestamp, bool) or not isinstance(self.timestamp, int) or self.timestamp < 0:
            raise ValueError("timestamp must be a nonnegative integer")
        if not math.isfinite(float(self.confidence)) or not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        try:
            claim = ClaimType(int(self.claim))
        except (ValueError, TypeError):
            raise ValueError("claim must be FREE, BLOCKED, or CONGESTED") from None
        if claim == ClaimType.CONGESTED:
            # Retained for simulator compatibility; primary occupancy logic treats it as occupied.
            pass
        object.__setattr__(self, "target_cell", (int(cell[0]), int(cell[1])))
        object.__setattr__(self, "claim", claim)
        if self.report_time_trust is not None and not 0.0 <= float(self.report_time_trust) <= 1.0:
            raise ValueError("report_time_trust must be in [0, 1]")


PendingClaim = OccupancyClaim
