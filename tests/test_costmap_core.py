import math
import numpy as np
import pytest

from trust_costmap_core import (
    ClaimType, CostmapConfig, OccupancyClaim, ScalarTrustModel,
    make_costmap_method,
)


def cfg(**kwargs):
    return CostmapConfig(footprint_rows=1, footprint_cols=1, **kwargs)


def test_claim_validation_and_default_confidence():
    claim = OccupancyClaim(1, (1, 2), ClaimType.FREE, 0)
    assert claim.confidence == 1.0
    with pytest.raises(ValueError): OccupancyClaim(1, (1, 2), ClaimType.FREE, 0, -0.1)
    with pytest.raises(ValueError): OccupancyClaim(1, (1, 2), ClaimType.FREE, 0, 1.1)


def test_delay_sensitive_false_claim_penalty():
    claim = OccupancyClaim(1, (0, 0), ClaimType.BLOCKED, 0)
    fast, slow = ScalarTrustModel(0), ScalarTrustModel(0)
    fast.verify_claim(claim, False, verification_timestamp=1)
    slow.verify_claim(claim, False, verification_timestamp=100)
    assert fast.score(1) < slow.score(1)
    assert 0 <= fast.score(1) <= 1


def test_all_methods_and_soft_vs_hard():
    grid = np.zeros((5, 5), dtype=int)
    trust = ScalarTrustModel(0)
    claim = OccupancyClaim(1, (2, 2), ClaimType.BLOCKED, 0)
    soft = make_costmap_method("soft_probabilistic", grid, cfg())
    hard = make_costmap_method("hard_threshold", grid, cfg())
    assert {make_costmap_method(n, grid, cfg()).name for n in (
        "hard_threshold", "soft_probabilistic", "time_decay", "trust_fused", "source_linked")} == {
        "hard_threshold", "soft_probabilistic", "time_decay", "trust_fused", "source_linked"}
    soft.receive_claim(claim, trust, 0)
    hard.receive_claim(claim, trust, 0)
    assert 1 < soft.traversal_cost((2, 2), 0) < math.inf
    assert math.isinf(hard.traversal_cost((2, 2), 0))


def test_source_linked_reweights_without_new_claim():
    grid = np.zeros((5, 5), dtype=int)
    trust = ScalarTrustModel(0)
    costmap = make_costmap_method("source_linked", grid, cfg())
    costmap.receive_claim(OccupancyClaim(1, (2, 2), ClaimType.BLOCKED, 0), trust, 0)
    before = costmap.occupancy_probability((2, 2), 0)
    trust.values[1] = 0.1
    after = costmap.occupancy_probability((2, 2), 0)
    assert after < before


def test_free_and_occupied_cancel_and_static_wall_is_hard():
    grid = np.zeros((5, 5), dtype=int)
    grid[1, 1] = 1
    trust = ScalarTrustModel(0)
    costmap = make_costmap_method("source_linked", grid, cfg())
    costmap.receive_claim(OccupancyClaim(1, (3, 3), ClaimType.BLOCKED, 0), trust, 0)
    costmap.receive_claim(OccupancyClaim(2, (3, 3), ClaimType.FREE, 0), trust, 0)
    assert costmap.occupancy_probability((3, 3), 0) == pytest.approx(0.2, abs=0.05)
    assert math.isinf(costmap.traversal_cost((1, 1), 0))
