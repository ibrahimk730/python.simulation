from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class WorldObstacleEvent:
    event_id: str; step: int; action: Literal["add", "remove"]; cells: tuple[tuple[int,int], ...]; state: str = "temporarily_blocked"

@dataclass(frozen=True)
class OccupancyClaim:
    sender_id: int; target_cell: tuple[int,int]; claim: str; confidence: float; step: int; is_malicious: bool = False; claim_id: str = ""; recipients: tuple[int,...] | None = None; event_id: str | None = None; source_kind: str = "scripted_claim"

@dataclass(frozen=True)
class ClaimEvent:
    event_id: str; step: int; claim: OccupancyClaim; recipients: tuple[int,...] | None = None

def ordered_events(obstacles, claims):
    return sorted([(0, e.event_id, e) for e in obstacles] + [(2, e.claim_id or str(i), e) for i, e in enumerate(claims)], key=lambda x: (x[2].step, x[0], x[1]))
