"""Trust models, including delay-sensitive contradiction penalties."""

from dataclasses import dataclass
import copy
import math

from .claims import OccupancyClaim


@dataclass(frozen=True)
class TrustConfig:
    initial_value: float = 0.70
    accept_threshold: float = 0.55
    reward: float = 0.08
    contradiction_beta: float = 0.30
    contradiction_eta: float = 0.01


class TrustModel:
    revision: int = 0
    def score(self, sender_id: int) -> float:
        raise NotImplementedError

    def should_accept(self, claim: OccupancyClaim) -> bool:
        return self.score(claim.sender_id) >= self.accept_threshold

    def observe_claim(self, claim: OccupancyClaim) -> None:
        pass

    def verify_claim(self, claim, truth_matches: bool, verification_timestamp: int | None = None, verifier_type: str = "direct_sensor", verifier_id=None, confidence: float = 1.0) -> None:
        raise NotImplementedError

    def snapshot(self):
        return {}


class ScalarTrustModel(TrustModel):
    def __init__(self, self_id=0, config: TrustConfig | None = None, **kwargs):
        self.self_id = int(self_id)
        self.config = config or TrustConfig(**{k: v for k, v in kwargs.items() if k in {
            "initial_value", "accept_threshold", "reward", "contradiction_beta", "contradiction_eta"}})
        self.values = {}
        self.accept_threshold = self.config.accept_threshold
        self.revision = 0

    def score(self, sender_id):
        sender_id = int(sender_id)
        if sender_id == self.self_id:
            return 1.0
        self.values.setdefault(sender_id, self.config.initial_value)
        return self.values[sender_id]

    def verify_claim(self, claim, truth_matches, verification_timestamp=None, verifier_type="direct_sensor", verifier_id=None, confidence=1.0):
        sender = int(claim.sender_id)
        if sender == self.self_id:
            return
        current = self.score(sender)
        if truth_matches:
            value = min(1.0, current + self.config.reward)
        else:
            verified_at = claim.timestamp if verification_timestamp is None else int(verification_timestamp)
            age = max(0, verified_at - int(claim.timestamp))
            delay_weight = math.exp(-self.config.contradiction_eta * age)
            value = max(0.0, current - self.config.contradiction_beta * delay_weight * current)
        if value != current:
            self.values[sender] = value
            self.revision += 1

    def snapshot(self):
        return copy.deepcopy(self.values)


class BayesianTrustModel(TrustModel):
    def __init__(self, self_id=0, config: TrustConfig | None = None, prior_alpha=7.0, prior_beta=3.0, **kwargs):
        self.self_id = int(self_id)
        self.config = config or TrustConfig(**{k: v for k, v in kwargs.items() if k in {
            "initial_value", "accept_threshold", "reward", "contradiction_beta", "contradiction_eta"}})
        self.prior_alpha, self.prior_beta = float(prior_alpha), float(prior_beta)
        self.accept_threshold = self.config.accept_threshold
        self.params = {}
        self.revision = 0

    def score(self, sender_id):
        sender_id = int(sender_id)
        if sender_id == self.self_id:
            return 1.0
        a, b = self.params.setdefault(sender_id, [self.prior_alpha, self.prior_beta])
        return a / (a + b)

    def verify_claim(self, claim, truth_matches, verification_timestamp=None, verifier_type="direct_sensor", verifier_id=None, confidence=1.0):
        if int(claim.sender_id) == self.self_id:
            return
        a, b = self.params.setdefault(int(claim.sender_id), [self.prior_alpha, self.prior_beta])
        if truth_matches:
            a += 1.0
        else:
            b += 1.0
        self.revision += 1

    def snapshot(self):
        return {k: {"alpha": a, "beta": b, "score": a / (a + b)} for k, (a, b) in self.params.items()}
