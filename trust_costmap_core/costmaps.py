"""Five interchangeable occupancy-to-traversal-cost methods."""

from dataclasses import dataclass
import math
from typing import Protocol
import numpy as np

from .claims import ClaimType, OccupancyClaim


@dataclass(frozen=True)
class CostmapConfig:
    hard_threshold: float = 0.65
    lambda_cost: float = 10.0
    probability_exponent: float = 2.0
    claim_decay_gamma: float = 0.01
    occupied_log_odds: float = 1.0
    free_log_odds: float = -1.0
    prior_free_probability: float = 0.20
    prior_unknown_probability: float = 0.50
    direct_sensor_block_probability: float = 0.999
    direct_sensor_free_probability: float = 0.001
    peer_safety_block_threshold: float = 0.999
    claim_prune_weight_epsilon: float = 1e-4
    claim_max_age: int | None = None
    use_current_trust: bool = True
    use_time_decay: bool = True
    use_soft_cost: bool = True
    footprint_rows: int = 2
    footprint_cols: int = 2


class CostmapMethod(Protocol):
    name: str
    def receive_claim(self, claim, trust_model, now: int) -> bool: ...
    def update_from_sensor(self, observations, now: int) -> set[tuple[int, int]]: ...
    def traversal_cost(self, anchor_cell, now: int = 0) -> float: ...
    def is_blocked_for_planning(self, anchor_cell, now: int = 0) -> bool: ...
    def occupancy_probability(self, cell, now: int = 0) -> float: ...
    def display_grid(self, now: int = 0) -> np.ndarray: ...
    def active_claim_count(self, now=None) -> int: ...
    def estimated_memory_bytes(self) -> int: ...


class _BaseCostmap:
    name = "base"
    def __init__(self, initial_grid, config):
        self.initial_grid = np.asarray(initial_grid, dtype=int).copy()
        if self.initial_grid.ndim != 2:
            raise ValueError("initial_grid must be 2D")
        self.rows, self.cols = self.initial_grid.shape
        self.config = config
        # simulator CellState values: 1 static, 2 dynamic, 4 temporary.
        self.safety = np.isin(self.initial_grid, [1, 2, 4])
        self.direct = {}
        self.revision = 0
        self._claims = []
        self._trust_model = None
        self._claim_trust = {}
        self._evidence = np.zeros_like(self.initial_grid, dtype=float)

    def in_bounds(self, cell):
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def _footprint(self, anchor):
        r, c = anchor
        return [(r + dr, c + dc) for dr in range(self.config.footprint_rows) for dc in range(self.config.footprint_cols)]

    def _valid_safety(self, cell):
        if not self.in_bounds(cell):
            return True
        if self.safety[cell]:
            return True
        return self.direct.get(tuple(cell)) == "blocked"

    def is_blocked_for_planning(self, anchor_cell, now=0):
        return any(self._valid_safety(cell) for cell in self._footprint(anchor_cell))

    def _prior(self, cell):
        value = int(self.initial_grid[cell])
        return self.config.prior_unknown_probability if value == 3 else self.config.prior_free_probability

    @staticmethod
    def _sigmoid(x):
        x = max(-60.0, min(60.0, float(x)))
        return 1.0 / (1.0 + math.exp(-x))

    def _prob_from_evidence(self, cell, evidence):
        prior = self._prior(cell)
        bias = math.log(prior / (1.0 - prior)) if 0 < prior < 1 else 0.0
        return self._sigmoid(bias + evidence)

    def update_from_sensor(self, observations, now):
        changed = set()
        for cell, state in observations.items():
            cell = tuple(cell)
            if not self.in_bounds(cell) or self.safety[cell]:
                continue
            blocked = int(state) in (1, 2, 4)
            old = self.direct.get(cell)
            self.direct[cell] = "blocked" if blocked else "free"
            if old != self.direct[cell]:
                changed.add(cell)
        if changed:
            self.revision += 1
        return changed

    def receive_claim(self, claim, trust_model, now):
        raise NotImplementedError

    def _peer_probability(self, cell, now):
        return self._prob_from_evidence(cell, self._evidence[cell])

    def occupancy_probability(self, cell, now=0):
        cell = tuple(cell)
        if not self.in_bounds(cell):
            return 1.0
        if self._valid_safety(cell):
            return 1.0
        if self.direct.get(cell) == "free":
            return self.config.direct_sensor_free_probability
        return min(1.0, max(0.0, self._peer_probability(cell, int(now))))

    def traversal_cost(self, anchor_cell, now=0):
        if self.is_blocked_for_planning(anchor_cell, now):
            return float("inf")
        if not self.config.use_soft_cost:
            return float("inf") if any(self.occupancy_probability(cell, now) > self.config.hard_threshold for cell in self._footprint(anchor_cell)) else 1.0
        return max(1.0 + self.config.lambda_cost * self.occupancy_probability(cell, now) ** self.config.probability_exponent for cell in self._footprint(anchor_cell))

    def display_grid(self, now=0):
        grid = np.zeros((self.rows, self.cols), dtype=int)
        for r in range(self.rows):
            for c in range(self.cols):
                if self._valid_safety((r, c)):
                    grid[r, c] = 1
                elif self.occupancy_probability((r, c), now) >= self.config.hard_threshold:
                    grid[r, c] = 4
        return grid

    def active_claim_count(self, now=None):
        return len(self._claims)

    def prune_claims(self, now, trust_model=None):
        kept=[]; removed=0
        for claim in self._claims:
            age=max(0, int(now)-int(claim.timestamp))
            trust=trust_model.score(claim.sender_id) if trust_model else 1.0
            weight=abs(float(claim.confidence)*trust)
            if (self.config.claim_max_age is not None and age > self.config.claim_max_age) or weight < self.config.claim_prune_weight_epsilon:
                removed += 1
            else: kept.append(claim)
        if removed:
            self._claims=kept; self.revision += 1
            if hasattr(self, "_evidence") and self.name in {"hard_threshold", "soft_probabilistic", "trust_fused"}:
                self._evidence.fill(0.0)
                for claim in self._claims:
                    weight=float(claim.confidence)
                    if self.name == "trust_fused": weight *= claim.report_time_trust if claim.report_time_trust is not None else (trust_model.score(claim.sender_id) if trust_model else 1.0)
                    self._evidence[claim.target_cell] += weight if claim.claim != ClaimType.FREE else -weight
        return removed

    def revision_token(self, trust_model=None):
        return (self.revision, getattr(trust_model, "revision", 0))

    def estimated_memory_bytes(self):
        return int(self.initial_grid.nbytes + self._evidence.nbytes + len(self._claims) * 96 + len(self.direct) * 32)

    def diagnostics(self, now=0):
        by_sender = {}
        for claim in self._claims:
            by_sender[str(claim.sender_id)] = by_sender.get(str(claim.sender_id), 0) + 1
        return {"method_name": self.name, "active_claim_count": self.active_claim_count(now), "planning_revision": self.revision, "claims_by_sender": by_sender}


class HardThresholdCostmap(_BaseCostmap):
    name = "hard_threshold"
    def _peer_probability(self, cell, now):
        # Threshold mode is the compatibility behavior: report evidence is
        # interpreted directly, without a free-space prior hiding a strong claim.
        return self._sigmoid(self._evidence[cell])

    def receive_claim(self, claim, trust_model, now):
        if not self.in_bounds(claim.target_cell) or self._valid_safety(claim.target_cell):
            return False
        self._claims.append(claim)
        weight = float(claim.confidence)
        self._evidence[claim.target_cell] += weight if claim.claim != ClaimType.FREE else -weight
        self.revision += 1
        return True

    def is_blocked_for_planning(self, anchor_cell, now=0):
        if super().is_blocked_for_planning(anchor_cell, now):
            return True
        return any(self.occupancy_probability(cell, now) > self.config.hard_threshold for cell in self._footprint(anchor_cell))

    def traversal_cost(self, anchor_cell, now=0):
        return float("inf") if self.is_blocked_for_planning(anchor_cell, now) else 1.0


class SoftProbabilisticCostmap(_BaseCostmap):
    name = "soft_probabilistic"
    def receive_claim(self, claim, trust_model, now):
        if not self.in_bounds(claim.target_cell) or self._valid_safety(claim.target_cell): return False
        self._claims.append(claim)
        weight = float(claim.confidence)
        self._evidence[claim.target_cell] += weight if claim.claim != ClaimType.FREE else -weight
        self.revision += 1
        return True


class TimeDecayCostmap(_BaseCostmap):
    name = "time_decay"
    def receive_claim(self, claim, trust_model, now):
        if not self.in_bounds(claim.target_cell) or self._valid_safety(claim.target_cell): return False
        self._claims.append(claim); self.revision += 1; return True

    def _peer_probability(self, cell, now):
        evidence = 0.0
        for claim in self._claims:
            if claim.target_cell != tuple(cell): continue
            age = max(0, int(now) - claim.timestamp)
            if self.config.claim_max_age is not None and age > self.config.claim_max_age: continue
            weight = claim.confidence * (math.exp(-self.config.claim_decay_gamma * age) if self.config.use_time_decay else 1.0)
            evidence += weight if claim.claim != ClaimType.FREE else -weight
        return self._prob_from_evidence(cell, evidence)


class TrustFusedCostmap(SoftProbabilisticCostmap):
    name = "trust_fused"
    def receive_claim(self, claim, trust_model, now):
        if not self.in_bounds(claim.target_cell) or self._valid_safety(claim.target_cell): return False
        if claim.report_time_trust is None and trust_model is not None:
            from dataclasses import replace
            claim = replace(claim, report_time_trust=float(trust_model.score(claim.sender_id)))
        self._claims.append(claim)
        weight = claim.confidence * (claim.report_time_trust if claim.report_time_trust is not None else 1.0)
        self._evidence[claim.target_cell] += weight if claim.claim != ClaimType.FREE else -weight
        self.revision += 1; return True


class SourceLinkedCostmap(TimeDecayCostmap):
    name = "source_linked"
    def _peer_probability(self, cell, now):
        evidence = 0.0
        trust = self._trust_model
        for claim in self._claims:
            if claim.target_cell != tuple(cell): continue
            age = max(0, int(now) - claim.timestamp)
            if self.config.claim_max_age is not None and age > self.config.claim_max_age: continue
            sender_weight = trust.score(claim.sender_id) if (trust and self.config.use_current_trust) else (claim.report_time_trust if claim.report_time_trust is not None else 1.0)
            decay = math.exp(-self.config.claim_decay_gamma * age) if self.config.use_time_decay else 1.0
            evidence += claim.confidence * sender_weight * decay * (1.0 if claim.claim != ClaimType.FREE else -1.0)
        return self._prob_from_evidence(cell, evidence)

    def receive_claim(self, claim, trust_model, now):
        if not self.in_bounds(claim.target_cell) or self._valid_safety(claim.target_cell): return False
        self._trust_model = trust_model
        if claim.report_time_trust is None and trust_model is not None:
            from dataclasses import replace
            claim = replace(claim, report_time_trust=float(trust_model.score(claim.sender_id)))
        self._claims.append(claim); self.revision += 1; return True


def make_costmap_method(method_name, initial_grid, config=None):
    config = config or CostmapConfig()
    from dataclasses import replace
    if method_name == "source_linked_no_time_decay":
        method_name, config = "source_linked", replace(config, use_time_decay=False)
    elif method_name in {"source_linked_report_time_trust", "source_linked_no_retroactive_trust"}:
        method_name, config = "source_linked", replace(config, use_current_trust=False)
    elif method_name == "source_linked_hard_threshold":
        method_name, config = "source_linked", replace(config, use_soft_cost=False)
    methods = {"hard_threshold": HardThresholdCostmap, "soft_probabilistic": SoftProbabilisticCostmap,
               "time_decay": TimeDecayCostmap, "trust_fused": TrustFusedCostmap, "source_linked": SourceLinkedCostmap}
    try: return methods[method_name](initial_grid, config)
    except KeyError: raise ValueError(f"Unknown costmap method: {method_name}") from None
