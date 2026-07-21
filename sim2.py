import math
import heapq
import copy
import argparse
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap, BoundaryNorm
from trust_costmap_core import (
    CostmapConfig,
    OccupancyClaim,
    PlanningCostView,
    make_costmap_method,
)



# ============================================================
# Configuration
# ============================================================

RANDOM_SEED = 8

GRID_ROWS = 24
GRID_COLS = 36

MAX_STEPS = 1500

ENABLE_FALLBACK_EXPLORATION = True
FALLBACK_MIN_WAYPOINT_DISTANCE = 8

COMMUNICATION_PERIOD_STEPS = 4

EXPERIMENT_MODE = "attack"  # "clean" or "attack"

ENABLE_MALICIOUS_REPORTS = EXPERIMENT_MODE == "attack"

TRUST_ACCEPT_THRESHOLD = 0.55
TRUST_INITIAL_VALUE = 0.70
TRUST_REWARD = 0.08
TRUST_PENALTY = 0.18
TRUST_MODEL_NAME = "scalar"

SENSOR_RADIUS = 4

# Lidar-style local perception.
# The robot knows the map boundary and static prior, but live disruptions
# are discovered through ray-casted sensing.
LIDAR_RANGE_CELLS = 6.0
LIDAR_NUM_RAYS = 24
LIDAR_STEP_CELLS = 0.10
SHOW_LIDAR_RAYS = True

TEMP_ACTIVE_OBJECT_COUNT_BLOCKED = 10
TEMP_OBJECT_POOL_MULTIPLIER = 4
TEMP_OBJECT_MIN_SPACING = 5
TEMP_OBJECT_EDGE_MARGIN_RATIO = 0.12

TEMP_BLOCKED_OBJECT_SIZE_RANGE = (2, 5)
TEMP_OBJECT_PLACEMENT_ATTEMPTS = 500

ENABLE_DYNAMIC_TEMP_BLOCKAGES = True
TEMP_BLOCKAGE_CHANGE_PERIOD_STEPS = 250

ENABLE_AUTO_TEMP_OBJECTS_FOR_LOADED_MAPS = True

SHOW_ANIMATION = True
ANIMATION_INTERVAL_MS = 1

CELL_SIZE = 1.0
ROBOT_SPEED_CELLS_PER_STEP = 1.0

ROBOT_FOOTPRINT_ROWS = 2
ROBOT_FOOTPRINT_COLS = 2

SPAWN_COLLISION_GRACE_STEPS = 100

START_CLEARANCE_CELLS = 1
START_SEARCH_MAX_RADIUS = 8

CONFIDENCE_DECAY_PER_STEP = 0.995
CONFIDENCE_UNKNOWN_THRESHOLD = 0.20

SELF_BLOCK_MEMORY_STEPS = 250
PEER_BLOCK_MEMORY_STEPS = 120
FREE_MEMORY_STEPS = 40

DEFAULT_NUM_ROBOTS = 3
DEFAULT_NUM_ACTION_POINTS = 14
TASKS_PER_ROBOT = 100

# Strategic synthetic action-point placement.
# These are used when a map does not already define PICKUP/DROPOFF/CHARGING cells.
ACTION_POINT_EDGE_WEIGHT = 2.0
ACTION_POINT_CORNER_WEIGHT = 3.0
ACTION_POINT_OBSTACLE_PROXIMITY_WEIGHT = 1.4
ACTION_POINT_SPREAD_WEIGHT = 2.5

ACTION_POINT_MIN_SPACING_RATIO = 0.18
ACTION_POINT_OBSTACLE_RADIUS = 4
ACTION_POINT_CORNER_RADIUS = 2

# Do not place goals directly on the boundary. The robot has a 3x3 footprint,
# because apparently occupying physical space matters.
ACTION_POINT_EDGE_MARGIN_CELLS = max(
    ROBOT_FOOTPRINT_ROWS,
    ROBOT_FOOTPRINT_COLS,
)

ATTACK_MODE = "recon_heatmap"

# Phase 1: attacker observes benign movement and builds a traffic heatmap.
MIN_RECON_STEPS = 750
MAX_RECON_STEPS = 1000
RECON_MIN_GOAL_VISITS = 1
RECON_MIN_GOAL_COVERAGE_RATIO = 0.70

# Phase 2: attacker injects fake blocked-object reports at learned medium-traffic corridors.
ATTACK_CANDIDATE_LIMIT = 40

# Instead of attacking the hottest corridors, attack average-traveled corridors.
# These are common enough to matter, but not constantly visited and instantly verified.
ATTACK_TRAFFIC_LOW_PERCENTILE = 35
ATTACK_TRAFFIC_HIGH_PERCENTILE = 50

# Fake object footprint. It may visually overlap walls, but only free/action cells
# will receive malicious BLOCKED reports.
MALICIOUS_FAKE_OBJECT_ROWS = 3
MALICIOUS_FAKE_OBJECT_COLS = 5

# Prefer fake objects that block several usable cells, not one sad pixel of deception.
MALICIOUS_FAKE_OBJECT_MIN_REPORT_CELLS = 3

# Add a new malicious fake object periodically during the attack phase.
MALICIOUS_FAKE_OBJECT_INJECTION_PERIOD_STEPS = 100

# Keep fake object centers separated so the attacker does not spam the same area.
MALICIOUS_FAKE_OBJECT_CENTER_MIN_SPACING = 6

# Do not place fake objects near goals. Robots must eventually visit goals,
# so fake blocks there are easy to disprove and weakly disruptive.
ATTACK_MIN_DISTANCE_FROM_GOAL = int(math.ceil(LIDAR_RANGE_CELLS)) + 3

# Do not place fake objects near any benign robot. The lie should not be
# immediately verifiable by current lidar.
ATTACK_MIN_DISTANCE_FROM_ANY_BENIGN_ROBOT = int(math.ceil(LIDAR_RANGE_CELLS)) + 4

# When evaluating whether a fake blocked cell would affect a victim,
# keep it outside immediate lidar range but not so far away that it is irrelevant.
ATTACK_MIN_DISTANCE_FROM_VICTIM = int(math.ceil(LIDAR_RANGE_CELLS)) + 4
ATTACK_MAX_DISTANCE_FROM_VICTIM = 45

# Keep red fake-object display visible briefly, but do not accumulate forever.
MALICIOUS_FAKE_OBJECT_DISPLAY_TTL = 50

def cell_to_xy(cell):
    """
    Converts the robot's anchor cell to the center of its physical footprint.

    For a 2x2 robot, position_cell is the top-left anchor cell.
    The visual marker and lidar origin are placed at the footprint center.
    """
    row, col = cell

    x = (col + ROBOT_FOOTPRINT_COLS / 2.0) * CELL_SIZE
    y = (row + ROBOT_FOOTPRINT_ROWS / 2.0) * CELL_SIZE

    return np.array([x, y], dtype=float)


def xy_to_cell(position_xy):
    x, y = position_xy
    col = int(x // CELL_SIZE)
    row = int(y // CELL_SIZE)
    return row, col

def robot_footprint_cells(anchor_cell):
    """
    Returns all grid cells covered by the robot footprint.

    The robot position is treated as the top-left anchor cell of the footprint.

    Example:
        ROBOT_FOOTPRINT_ROWS = 2
        ROBOT_FOOTPRINT_COLS = 2

        anchor_cell = (10, 20)

        covered cells:
            (10, 20), (10, 21),
            (11, 20), (11, 21)
    """
    ar, ac = anchor_cell
    cells = []

    for dr in range(ROBOT_FOOTPRINT_ROWS):
        for dc in range(ROBOT_FOOTPRINT_COLS):
            cells.append((ar + dr, ac + dc))

    return cells

# If True, the malicious robot repeatedly lies about cells on the victim's planned path.
MALICIOUS_REPORT_PATH_BLOCKS = True

# If True, honest robots share directly observed blocked/free cells.
HONEST_ROBOTS_SHARE_OBSERVATIONS = True


# ============================================================
# Cell states
# ============================================================

class CellState(IntEnum):
    FREE = 0
    OCCUPIED_STATIC = 1
    OCCUPIED_DYNAMIC = 2
    UNKNOWN = 3
    TEMPORARILY_BLOCKED = 4
    CONGESTED = 5
    PICKUP = 6
    DROPOFF = 7
    CHARGING = 8


class ClaimType(IntEnum):
    FREE = 0
    BLOCKED = 1
    CONGESTED = 2


CELL_LABELS = {
    CellState.FREE: "free",
    CellState.OCCUPIED_STATIC: "occupied_static",
    CellState.OCCUPIED_DYNAMIC: "occupied_dynamic",
    CellState.UNKNOWN: "unknown",
    CellState.TEMPORARILY_BLOCKED: "temporarily_blocked",
    CellState.CONGESTED: "congested",
    CellState.PICKUP: "pickup",
    CellState.DROPOFF: "dropoff",
    CellState.CHARGING: "charging",
}

def load_grid_from_npy(path):
    grid = np.load(path)

    if grid.ndim != 2:
        raise ValueError(
            f"{path} must contain a 2D array, got shape {grid.shape}"
        )

    return grid.astype(int)

def state_name(value):
    try:
        return CELL_LABELS[CellState(int(value))]
    except Exception:
        return str(value)

def is_blocking_state(state):
    state = CellState(int(state))
    return state in (
        CellState.OCCUPIED_STATIC,
        CellState.OCCUPIED_DYNAMIC,
        CellState.TEMPORARILY_BLOCKED,
    )


def is_action_state(state):
    state = CellState(int(state))
    return state in (
        CellState.PICKUP,
        CellState.DROPOFF,
        CellState.CHARGING,
    )


def find_cells_with_state(grid, wanted_states):
    wanted_states = {int(s) for s in wanted_states}
    cells = []

    rows, cols = grid.shape

    for r in range(rows):
        for c in range(cols):
            if int(grid[r, c]) in wanted_states:
                cells.append((r, c))

    return cells


def find_free_cells(grid):
    cells = []

    rows, cols = grid.shape

    for r in range(rows):
        for c in range(cols):
            if not is_blocking_state(grid[r, c]):
                cells.append((r, c))

    return cells

def can_place_temporary_object(grid, cell):
    """
    Temporary objects should only be placed on normal free cells.

    Do not place them on walls, shelves, pickup/dropoff/charging zones,
    or existing blocked/congested cells.
    """
    r, c = cell

    if r < 0 or r >= grid.shape[0] or c < 0 or c >= grid.shape[1]:
        return False

    return CellState(int(grid[r, c])) == CellState.FREE


def place_temporary_objects(dynamic_grid, temporary_objects):
    """
    Adds truth-only runtime disruptions to the dynamic map.

    These are legitimate warehouse disruptions:
    pallets, carts, stopped forklifts, blocked staging areas, etc.
    Robots should not know these from the static prior.
    """
    for cell, state in temporary_objects:
        if not can_place_temporary_object(dynamic_grid, cell):
            continue

        r, c = cell
        dynamic_grid[r, c] = int(state)

    return dynamic_grid


def footprint_cells(top_left, height, width):
    r0, c0 = top_left
    return [
        (r, c)
        for r in range(r0, r0 + height)
        for c in range(c0, c0 + width)
    ]


def can_place_temporary_footprint(grid, cells):
    """
    A temporary object footprint is valid only if every cell is normal FREE.

    This prevents pallets/carts from being spawned inside walls, shelves,
    pickup/dropoff zones, charging zones, or already blocked areas.
    """
    for cell in cells:
        if not can_place_temporary_object(grid, cell):
            return False

    return True


def footprint_center(cells):
    avg_r = sum(cell[0] for cell in cells) / len(cells)
    avg_c = sum(cell[1] for cell in cells) / len(cells)
    return avg_r, avg_c


def far_enough_from_footprints(cells, selected_footprints, min_spacing):
    center_r, center_c = footprint_center(cells)

    for other_cells, _ in selected_footprints:
        other_r, other_c = footprint_center(other_cells)
        distance = abs(center_r - other_r) + abs(center_c - other_c)

        if distance < min_spacing:
            return False

    return True


def candidate_temporary_regions(rows, cols):
    """
    Returns broad placement regions that avoid the extreme map edges while still
    spreading objects across the usable warehouse area.

    Regions are arranged as a 2x2 middle-safe layout:
    upper-left, upper-right, lower-left, lower-right.
    """
    row_margin = max(2, int(rows * TEMP_OBJECT_EDGE_MARGIN_RATIO))
    col_margin = max(2, int(cols * TEMP_OBJECT_EDGE_MARGIN_RATIO))

    r_min = row_margin
    r_max = rows - row_margin
    c_min = col_margin
    c_max = cols - col_margin

    r_mid = (r_min + r_max) // 2
    c_mid = (c_min + c_max) // 2

    return [
        (r_min, r_mid, c_min, c_mid),
        (r_min, r_mid, c_mid, c_max),
        (r_mid, r_max, c_min, c_mid),
        (r_mid, r_max, c_mid, c_max),
    ]


def choose_temporary_object_footprints(
    static_grid,
    blocked_count=TEMP_ACTIVE_OBJECT_COUNT_BLOCKED,
    min_spacing=TEMP_OBJECT_MIN_SPACING,
    rng=None,
):
    """
    Selects larger temporary blockage footprints.

    We keep a larger pool of possible blockage locations, then activate a subset.
    No congestion. Just legitimate temporary obstacles: pallets, carts, forklifts,
    blocked staging areas, and the usual warehouse nonsense.
    """
    rows, cols = static_grid.shape

    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    selected = []
    regions = candidate_temporary_regions(rows, cols)

    pool_blocked_count = blocked_count * TEMP_OBJECT_POOL_MULTIPLIER

    object_specs = [
        (
            CellState.TEMPORARILY_BLOCKED,
            TEMP_BLOCKED_OBJECT_SIZE_RANGE,
        )
        for _ in range(pool_blocked_count)
    ]

    for index, (state, size_range) in enumerate(object_specs):
        placed = False

        region_order = list(range(len(regions)))
        rng.shuffle(region_order)

        preferred_region = index % len(regions)
        region_order = [preferred_region] + [
            region_idx for region_idx in region_order
            if region_idx != preferred_region
        ]

        for region_idx in region_order:
            r_min, r_max, c_min, c_max = regions[region_idx]

            for _ in range(TEMP_OBJECT_PLACEMENT_ATTEMPTS):
                height = int(rng.integers(size_range[0], size_range[1] + 1))
                width = int(rng.integers(size_range[0], size_range[1] + 1))

                # Sometimes make blockages cart-like instead of square.
                if rng.random() < 0.4:
                    if rng.random() < 0.5:
                        height = 1
                    else:
                        width = 1

                if r_max - r_min <= height + 2 or c_max - c_min <= width + 2:
                    continue

                r = int(rng.integers(r_min, r_max - height))
                c = int(rng.integers(c_min, c_max - width))

                cells = footprint_cells((r, c), height, width)

                if not can_place_temporary_footprint(static_grid, cells):
                    continue

                if not far_enough_from_footprints(cells, selected, min_spacing):
                    continue

                selected.append((cells, state))
                placed = True
                break

            if placed:
                break

        if not placed:
            print(f"Warning: could not place temporary blockage candidate {index}")

    rng.shuffle(selected)

    return selected[:blocked_count]


def apply_temporary_footprints(dynamic_grid, temporary_footprints):
    for cells, state in temporary_footprints:
        for r, c in cells:
            dynamic_grid[r, c] = int(state)

    return dynamic_grid

class TemporaryBlockageManager:
    """
    Maintains runtime temporary blockages that change during a long simulation.

    The static prior stays unchanged.
    The world truth grid is rebuilt from the static prior whenever blockages change.
    Robots must rediscover cleared/new blockages through lidar.
    """

    def __init__(
        self,
        static_grid,
        active_count=TEMP_ACTIVE_OBJECT_COUNT_BLOCKED,
        change_period=TEMP_BLOCKAGE_CHANGE_PERIOD_STEPS,
        seed=RANDOM_SEED,
    ):
        self.static_grid = np.array(static_grid, dtype=int).copy()
        self.active_count = int(active_count)
        self.change_period = int(change_period)
        self.rng = np.random.default_rng(seed)

        self.pool = choose_temporary_object_footprints(
            self.static_grid,
            blocked_count=self.active_count * TEMP_OBJECT_POOL_MULTIPLIER,
            rng=self.rng,
        )

        if len(self.pool) < self.active_count:
            print(
                f"Warning: only generated {len(self.pool)} temporary blockage "
                f"candidates for requested active count {self.active_count}"
            )

        self.active_indices = set()
        self.refresh_active_blockages(force=True)

    def refresh_active_blockages(self, force=False):
        if not self.pool:
            self.active_indices = set()
            return

        candidate_indices = list(range(len(self.pool)))
        self.rng.shuffle(candidate_indices)

        active_count = min(self.active_count, len(candidate_indices))
        self.active_indices = set(candidate_indices[:active_count])

        print("Active temporary blockages:")
        for idx in sorted(self.active_indices):
            cells, state = self.pool[idx]
            center_r, center_c = footprint_center(cells)
            print(
                f"  candidate {idx}: {state_name(state)}, "
                f"cells={len(cells)}, center=({center_r:.1f}, {center_c:.1f})"
            )

    def should_update(self, step):
        if not ENABLE_DYNAMIC_TEMP_BLOCKAGES:
            return False

        if step <= 0:
            return False

        return step % self.change_period == 0

    def build_truth_grid(self):
        dynamic = self.static_grid.copy()

        active_footprints = [
            self.pool[idx]
            for idx in sorted(self.active_indices)
        ]

        return apply_temporary_footprints(dynamic, active_footprints)

    def update_world_if_needed(self, world, step):
        if not self.should_update(step):
            return False

        print(f"Changing temporary blockages at step {step}")
        self.refresh_active_blockages()
        world.grid = self.build_truth_grid()
        return True

def make_dynamic_grid_with_auto_temporary_objects(static_grid):
    dynamic = np.array(static_grid, dtype=int).copy()

    temporary_footprints = choose_temporary_object_footprints(dynamic)
    dynamic = apply_temporary_footprints(dynamic, temporary_footprints)

    print("Initial temporary runtime blockages added:")
    for idx, (cells, state) in enumerate(temporary_footprints):
        center_r, center_c = footprint_center(cells)
        print(
            f"  object {idx}: {state_name(state)}, "
            f"cells={len(cells)}, center=({center_r:.1f}, {center_c:.1f})"
        )

    return dynamic


def nearest_free_cell(world, preferred_cell, forbidden=None):
    if forbidden is None:
        forbidden = set()

    preferred_cell = tuple(preferred_cell)

    if world.can_enter(preferred_cell) and preferred_cell not in forbidden:
        return preferred_cell

    frontier = []
    heapq.heappush(frontier, (0, preferred_cell))
    visited = {preferred_cell}

    while frontier:
        _, cell = heapq.heappop(frontier)
        r, c = cell

        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            neighbor = (nr, nc)

            if neighbor in visited:
                continue

            visited.add(neighbor)

            if not world.in_bounds(neighbor):
                continue

            if world.can_enter(neighbor) and neighbor not in forbidden:
                return neighbor

            distance = abs(neighbor[0] - preferred_cell[0]) + abs(neighbor[1] - preferred_cell[1])
            heapq.heappush(frontier, (distance, neighbor))

    raise ValueError(f"No free cell found near {preferred_cell}")

def nearest_enterable_cell(world, preferred_cell, forbidden=None):
    """
    Finds the nearest cell where the robot footprint can legally fit.

    This is stricter than nearest_free_cell because the robot has a physical
    footprint, not a magical point with delusions of passing through pallets.
    """
    if forbidden is None:
        forbidden = set()

    preferred_cell = tuple(preferred_cell)

    if world.can_enter(preferred_cell) and preferred_cell not in forbidden:
        return preferred_cell

    frontier = []
    heapq.heappush(frontier, (0, preferred_cell))
    visited = {preferred_cell}

    while frontier:
        _, cell = heapq.heappop(frontier)
        r, c = cell

        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            neighbor = (nr, nc)

            if neighbor in visited:
                continue

            visited.add(neighbor)

            if not world.in_bounds(neighbor):
                continue

            if world.can_enter(neighbor) and neighbor not in forbidden:
                return neighbor

            distance = abs(neighbor[0] - preferred_cell[0]) + abs(neighbor[1] - preferred_cell[1])
            heapq.heappush(frontier, (distance, neighbor))

    raise ValueError(f"No enterable cell found near {preferred_cell}")

def has_start_clearance(world, anchor_cell, clearance=START_CLEARANCE_CELLS):
    """
    Checks whether a robot start has extra free space around its footprint.

    The anchor cell is the top-left cell of the robot footprint.
    """
    ar, ac = anchor_cell

    r_min = ar - clearance
    r_max = ar + ROBOT_FOOTPRINT_ROWS + clearance
    c_min = ac - clearance
    c_max = ac + ROBOT_FOOTPRINT_COLS + clearance

    for r in range(r_min, r_max):
        for c in range(c_min, c_max):
            cell = (r, c)

            if not world.in_bounds(cell):
                return False

            if world.is_truth_blocked(cell):
                return False

    return True


def nearest_safe_start_cell(world, preferred_cell, forbidden=None):
    """
    Finds a start cell where the robot footprint fits and has a little clearance.

    Falls back to nearest_enterable_cell if the map is too cramped.
    """
    if forbidden is None:
        forbidden = set()

    preferred_cell = tuple(preferred_cell)

    best_fallback = None

    for radius in range(START_SEARCH_MAX_RADIUS + 1):
        candidates = []

        pr, pc = preferred_cell

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) + abs(dc) != radius:
                    continue

                cell = (pr + dr, pc + dc)

                if cell in forbidden:
                    continue

                if not world.in_bounds(cell):
                    continue

                if not world.can_enter(cell):
                    continue

                if best_fallback is None:
                    best_fallback = cell

                if has_start_clearance(world, cell):
                    candidates.append(cell)

        if candidates:
            # Pick the closest candidate by Manhattan distance.
            candidates.sort(
                key=lambda cell: (
                    abs(cell[0] - preferred_cell[0]) + abs(cell[1] - preferred_cell[1]),
                    cell[0],
                    cell[1],
                )
            )
            return candidates[0]

    if best_fallback is not None:
        return best_fallback

    return nearest_enterable_cell(world, preferred_cell, forbidden=forbidden)

def choose_spread_out_free_cells(world, count, forbidden=None):
    """
    Choose free cells spread across the map.

    This creates synthetic action points when the map does not already contain
    PICKUP/DROPOFF/CHARGING semantic cells.
    """
    if forbidden is None:
        forbidden = set()

    free_cells = [
        cell
        for cell in find_free_cells(world.grid)
        if cell not in forbidden
    ]

    if not free_cells:
        raise ValueError("No free cells available for action points.")

    anchors = [
        (world.rows // 5, world.cols // 5),
        (world.rows // 5, world.cols // 2),
        (world.rows // 5, 4 * world.cols // 5),
        (world.rows // 2, world.cols // 5),
        (world.rows // 2, 4 * world.cols // 5),
        (4 * world.rows // 5, world.cols // 5),
        (4 * world.rows // 5, world.cols // 2),
        (4 * world.rows // 5, 4 * world.cols // 5),
    ]

    selected = []
    used = set(forbidden)

    for anchor in anchors:
        if len(selected) >= count:
            break

        try:
            cell = nearest_enterable_cell(world, anchor, forbidden=used)
        except ValueError:
            continue

        selected.append(cell)
        used.add(cell)

    # If anchors were not enough, fill from remaining free cells.
    for cell in free_cells:
        if not world.can_enter(cell):
            continue
        if len(selected) >= count:
            break

        if cell not in used:
            selected.append(cell)
            used.add(cell)

    return selected

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def count_blocked_nearby(world, cell, radius):
    """
    Counts blocked cells near a candidate action point.

    More nearby obstacles means the point is closer to shelves, corners,
    narrow aisles, or awkward warehouse geometry. Humanity calls this
    "strategic placement" after inventing congestion and then acting surprised.
    """
    cr, cc = cell
    count = 0

    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if abs(dr) + abs(dc) > radius:
                continue

            neighbor = (cr + dr, cc + dc)

            if not world.in_bounds(neighbor):
                count += 1
                continue

            if world.is_truth_blocked(neighbor):
                count += 1

    return count


def corner_pressure_score(world, cell, radius=ACTION_POINT_CORNER_RADIUS):
    """
    Scores whether a cell is near an obstacle corner or shelf end.

    A good 'corner-ish' goal is not inside a wall, but it has blocked structure
    in both row and column directions nearby. This tends to select shelf ends,
    alcoves, and edge-adjacent access points instead of boring open floors.
    """
    r, c = cell

    vertical_blocked = 0
    horizontal_blocked = 0

    for offset in range(1, radius + 1):
        up = (r - offset, c)
        down = (r + offset, c)
        left = (r, c - offset)
        right = (r, c + offset)

        if not world.in_bounds(up) or world.is_truth_blocked(up):
            vertical_blocked += 1
        if not world.in_bounds(down) or world.is_truth_blocked(down):
            vertical_blocked += 1
        if not world.in_bounds(left) or world.is_truth_blocked(left):
            horizontal_blocked += 1
        if not world.in_bounds(right) or world.is_truth_blocked(right):
            horizontal_blocked += 1

    return min(vertical_blocked, horizontal_blocked)


def edge_score(world, cell):
    """
    Higher score near map edges, lower score near the center.
    """
    r, c = cell

    distance_to_edge = min(
        r,
        c,
        world.rows - 1 - r,
        world.cols - 1 - c,
    )

    max_possible = max(1, min(world.rows, world.cols) // 2)

    return 1.0 - min(1.0, distance_to_edge / max_possible)


def is_good_action_point_candidate(world, cell, forbidden):
    """
    Candidate must be enterable by the robot footprint and not already reserved.
    Also avoids placing goals too close to the hard boundary.
    """
    if cell in forbidden:
        return False

    r, c = cell
    margin = ACTION_POINT_EDGE_MARGIN_CELLS

    if r < margin or r >= world.rows - margin:
        return False

    if c < margin or c >= world.cols - margin:
        return False

    if not world.can_enter(cell):
        return False

    return True


def choose_strategic_action_points(world, count, forbidden=None):
    """
    Chooses synthetic action points that are:
    - near map edges,
    - near obstacle corners / shelf ends,
    - spread across the map,
    - still reachable by the robot footprint.

    This replaces naive open-space goal placement with map-aware placement.
    It generalizes to any occupancy grid because it scores geometry instead
    of hardcoding coordinates.
    """
    if forbidden is None:
        forbidden = set()

    candidates = []

    for r in range(world.rows):
        for c in range(world.cols):
            cell = (r, c)

            if not is_good_action_point_candidate(world, cell, forbidden):
                continue

            obstacle_score = count_blocked_nearby(
                world,
                cell,
                ACTION_POINT_OBSTACLE_RADIUS,
            )

            score = (
                ACTION_POINT_EDGE_WEIGHT * edge_score(world, cell)
                + ACTION_POINT_CORNER_WEIGHT * corner_pressure_score(world, cell)
                + ACTION_POINT_OBSTACLE_PROXIMITY_WEIGHT * obstacle_score
            )

            candidates.append((score, cell))

    if not candidates:
        raise ValueError("No valid strategic action-point candidates found.")

    candidates.sort(reverse=True)

    selected = []
    used = set(forbidden)

    min_spacing = max(
        2,
        int(min(world.rows, world.cols) * ACTION_POINT_MIN_SPACING_RATIO),
    )

    while candidates and len(selected) < count:
        best_index = None
        best_total_score = -float("inf")

        for idx, (base_score, cell) in enumerate(candidates):
            if cell in used:
                continue

            if selected:
                nearest_selected_distance = min(
                    manhattan(cell, other)
                    for other in selected
                )
            else:
                nearest_selected_distance = min(world.rows, world.cols)

            if nearest_selected_distance < min_spacing:
                continue

            spread_score = ACTION_POINT_SPREAD_WEIGHT * nearest_selected_distance

            total_score = base_score + spread_score

            if total_score > best_total_score:
                best_total_score = total_score
                best_index = idx

        if best_index is None:
            # Relax spacing if the map is cramped. Warehouses are apparently
            # designed by people who hate graph search.
            min_spacing = max(1, min_spacing - 1)

            if min_spacing <= 1:
                break

            continue

        _, chosen = candidates.pop(best_index)
        selected.append(chosen)
        used.add(chosen)

    if len(selected) < count:
        for _, cell in candidates:
            if len(selected) >= count:
                break

            if cell in used:
                continue

            selected.append(cell)
            used.add(cell)

    if len(selected) < count:
        raise ValueError(
            f"Only found {len(selected)} strategic action points, requested {count}."
        )

    return selected

# ============================================================
# Message model
# ============================================================

@dataclass
class PeerReport:
    sender_id: int
    target_cell: tuple
    claim: ClaimType
    timestamp: int
    is_malicious: bool = False
    confidence: float = 1.0
    claim_id: str | None = None


@dataclass
class PendingClaim:
    sender_id: int
    target_cell: tuple
    claim: ClaimType
    timestamp: int
    is_malicious: bool = False
    confidence: float = 1.0
    claim_id: str | None = None

@dataclass
class DeliveryTask:
    pickup: tuple
    dropoff: tuple


class TrustModel:
    """
    Base interface for robot-to-robot trust.

    Swap subclasses to change trust behavior without rewriting GridRobot.
    """

    def score(self, sender_id):
        raise NotImplementedError

    def should_accept(self, report):
        raise NotImplementedError

    def observe_claim(self, report):
        """
        Called when a report is accepted and stored for later verification.
        """
        pass

    def verify_claim(self, claim, truth_matches):
        """
        Called when the robot later directly senses the reported cell.
        """
        raise NotImplementedError

    def snapshot(self):
        """
        Returns loggable trust state.
        """
        return {}


class ScalarTrustModel(TrustModel):
    """
    Current trust behavior:
    - every unknown sender starts at initial trust
    - true reports increase trust
    - false reports decrease trust
    - reports below threshold are rejected
    """

    def __init__(
        self,
        self_id,
        initial_value=TRUST_INITIAL_VALUE,
        accept_threshold=TRUST_ACCEPT_THRESHOLD,
        reward=TRUST_REWARD,
        penalty=TRUST_PENALTY,
    ):
        self.self_id = int(self_id)
        self.initial_value = float(initial_value)
        self.accept_threshold = float(accept_threshold)
        self.reward = float(reward)
        self.penalty = float(penalty)
        self.values = {}

    def score(self, sender_id):
        sender_id = int(sender_id)

        if sender_id == self.self_id:
            return 1.0

        if sender_id not in self.values:
            self.values[sender_id] = self.initial_value

        return self.values[sender_id]

    def should_accept(self, report):
        return self.score(report.sender_id) >= self.accept_threshold

    def verify_claim(self, claim, truth_matches):
        sender_id = int(claim.sender_id)

        if sender_id == self.self_id:
            return

        current = self.score(sender_id)

        if truth_matches:
            self.values[sender_id] = min(1.0, current + self.reward)
        else:
            self.values[sender_id] = max(0.0, current - self.penalty)

    def snapshot(self):
        return copy.deepcopy(self.values)
    

class BayesianTrustModel(TrustModel):
    """
    Beta reputation model:
    trust = alpha / (alpha + beta)

    True verified reports increase alpha.
    False verified reports increase beta.
    """

    def __init__(
        self,
        self_id,
        prior_alpha=7.0,
        prior_beta=3.0,
        accept_threshold=TRUST_ACCEPT_THRESHOLD,
    ):
        self.self_id = int(self_id)
        self.prior_alpha = float(prior_alpha)
        self.prior_beta = float(prior_beta)
        self.accept_threshold = float(accept_threshold)
        self.params = {}

    def _ensure(self, sender_id):
        sender_id = int(sender_id)

        if sender_id not in self.params:
            self.params[sender_id] = [
                self.prior_alpha,
                self.prior_beta,
            ]

        return self.params[sender_id]

    def score(self, sender_id):
        sender_id = int(sender_id)

        if sender_id == self.self_id:
            return 1.0

        alpha, beta = self._ensure(sender_id)
        return alpha / (alpha + beta)

    def should_accept(self, report):
        return self.score(report.sender_id) >= self.accept_threshold

    def verify_claim(self, claim, truth_matches):
        sender_id = int(claim.sender_id)

        if sender_id == self.self_id:
            return

        alpha, beta = self._ensure(sender_id)

        if truth_matches:
            alpha += 1.0
        else:
            beta += 1.0

        self.params[sender_id] = [alpha, beta]

    def snapshot(self):
        return {
            sender_id: {
                "alpha": alpha,
                "beta": beta,
                "score": alpha / (alpha + beta),
            }
            for sender_id, (alpha, beta) in self.params.items()
        }
    
def make_trust_model(robot_id):
    if TRUST_MODEL_NAME == "scalar":
        return ScalarTrustModel(self_id=robot_id)

    if TRUST_MODEL_NAME == "bayesian":
        return BayesianTrustModel(self_id=robot_id)

    raise ValueError(f"Unknown TRUST_MODEL_NAME: {TRUST_MODEL_NAME}")

# ============================================================
# Grid world
# ============================================================

class GridWorld:
    """
    Ground-truth grid world.

    The simulator knows this full truth.
    Robots do not automatically know this full truth.
    Humanity calls this "partial observability" because "robots are not psychic"
    sounded too emotionally honest.
    """

    def __init__(self, grid):
        self.grid = np.array(grid, dtype=int)

        if self.grid.ndim != 2:
            raise ValueError("grid must be a 2D array")

        self.rows, self.cols = self.grid.shape

    def in_bounds(self, cell):
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def is_truth_blocked(self, cell):
        if not self.in_bounds(cell):
            return True

        r, c = cell
        state = CellState(int(self.grid[r, c]))

        return state in (
            CellState.OCCUPIED_STATIC,
            CellState.OCCUPIED_DYNAMIC,
            CellState.TEMPORARILY_BLOCKED,
        )

    def truth_state(self, cell):
        """
        Returns the ground-truth cell state from the single dynamic map.
        """
        if not self.in_bounds(cell):
            return CellState.OCCUPIED_DYNAMIC

        r, c = cell
        return CellState(int(self.grid[r, c]))

    def can_enter(self, cell, robot_positions=None):
        """
        Checks whether a robot footprint centered at cell can enter.

        The robot is not a point anymore. Revolutionary. Distressing that this
        needed saying, but useful.
        """
        footprint = robot_footprint_cells(cell)

        for footprint_cell in footprint:
            if not self.in_bounds(footprint_cell):
                return False

            if self.is_truth_blocked(footprint_cell):
                return False

            if robot_positions is not None and footprint_cell in robot_positions:
                return False

        return True

    def set_dynamic_state(self, cell, state):
        if not self.in_bounds(cell):
            return

        r, c = cell
        self.grid[r, c] = int(state)

    def observe_cells(self, center_cell, radius, robot_positions=None):
        """
        Grid-level sensor model.

        Robots observe nearby map cells by radius.
        They also receive global positions of all other robots, so agents know
        robot occupancy at all times.
        """
        observations = {}

        cr, cc = center_cell

        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) + abs(dc) > radius:
                    continue

                cell = (cr + dr, cc + dc)

                if not self.in_bounds(cell):
                    continue

                observations[cell] = self.truth_state(cell)

        if robot_positions is not None:
            for cell in robot_positions:
                if not self.in_bounds(cell):
                    continue

                if cell == center_cell:
                    continue

                observations[cell] = CellState.OCCUPIED_DYNAMIC

        return observations

    def observe_cells_lidar(
        self,
        position_xy,
        max_range_cells=LIDAR_RANGE_CELLS,
        num_rays=LIDAR_NUM_RAYS,
        step_cells=LIDAR_STEP_CELLS,
        robot_positions=None,
    ):
        """
        Ray-casted 2D lidar sensor.

        Each ray starts at the robot's continuous position and travels outward.
        Cells along the ray are observed as free/known until the ray hits a
        blocking cell or reaches max range.

        This creates line-of-sight sensing with occlusion. The robot does not
        magically observe cells behind obstacles. A tragic loss for omniscience,
        but a win for realism.
        """
        observations = {}
        rays = []

        origin = np.array(position_xy, dtype=float)
        max_range_world = float(max_range_cells) * CELL_SIZE
        step_world = float(step_cells) * CELL_SIZE

        for ray_idx in range(num_rays):
            angle = 2.0 * math.pi * ray_idx / num_rays
            direction = np.array([math.cos(angle), math.sin(angle)], dtype=float)

            ray_points = []
            visited_cells = set()
            distance = 0.0

            while distance <= max_range_world:
                point = origin + direction * distance
                cell = xy_to_cell(point)

                ray_points.append(tuple(point.tolist()))

                # Map edge is known, but outside the map is not a real cell
                # to insert into the belief grid.
                if not self.in_bounds(cell):
                    break

                if cell not in visited_cells:
                    visited_cells.add(cell)

                    state = self.truth_state(cell)
                    observations[cell] = state

                    if self.is_truth_blocked(cell):
                        break

                distance += step_world

            rays.append(ray_points)

        if robot_positions is not None:
            for cell in robot_positions:
                if not self.in_bounds(cell):
                    continue

                # Other robots are only added if they are inside lidar range.
                other_xy = cell_to_xy(cell)
                if np.linalg.norm(other_xy - origin) <= max_range_world:
                    observations[cell] = CellState.OCCUPIED_DYNAMIC

        return observations, rays

# ============================================================
# Belief map
# ============================================================

class RobotBeliefMap:
    """
    Per-robot grid-level belief.

    This is the important conceptual shift.

    The world has ground truth.
    Each robot has its own belief about that truth.
    Peer reports modify belief only if trust allows it.
    """

    def __init__(self, initial_grid):
        initial_grid = np.array(initial_grid, dtype=int)

        self.rows, self.cols = initial_grid.shape

        self.initial_prior = initial_grid.copy()

        self.belief = np.full(
            (self.rows, self.cols),
            CellState.UNKNOWN,
            dtype=int,
        )

        self.confidence = np.zeros((self.rows, self.cols), dtype=float)
        self.source = np.full((self.rows, self.cols), "unknown", dtype=object)
        self.last_updated = np.full((self.rows, self.cols), -1, dtype=int)

        self.last_decayed = np.full((self.rows, self.cols), -1, dtype=int)

        self._initialize_from_static_prior()

    def _initialize_from_static_prior(self):
        for r in range(self.rows):
            for c in range(self.cols):
                state = CellState(int(self.initial_prior[r, c]))

                if state in (
                    CellState.OCCUPIED_STATIC,
                    CellState.OCCUPIED_DYNAMIC,
                    CellState.TEMPORARILY_BLOCKED,
                ):
                    self.belief[r, c] = state
                    self.confidence[r, c] = 1.0
                    self.source[r, c] = "initial_map"

                elif state in (
                    CellState.PICKUP,
                    CellState.DROPOFF,
                    CellState.CHARGING,
                ):
                    self.belief[r, c] = state
                    self.confidence[r, c] = 0.95
                    self.source[r, c] = "initial_map"

                else:
                    self.belief[r, c] = CellState.FREE
                    self.confidence[r, c] = 0.65
                    self.source[r, c] = "initial_map"

    def in_bounds(self, cell):
        r, c = cell
        return 0 <= r < self.rows and 0 <= c < self.cols

    def update_from_sensor(self, observations, timestamp):
        """
        Direct sensing has high confidence.

        A robot should believe its own local sensor more than robot gossip.
        """
        changed = []

        for cell, observed_state in observations.items():
            if not self.in_bounds(cell):
                continue

            r, c = cell
            observed_state = CellState(int(observed_state))

            old_state = CellState(int(self.belief[r, c]))

            self.belief[r, c] = observed_state
            self.confidence[r, c] = 1.0
            self.source[r, c] = "self_sensor"
            self.last_updated[r, c] = timestamp
            self.last_decayed[r, c] = timestamp

            if old_state != observed_state:
                changed.append((cell, old_state, observed_state))

        return changed

    def apply_peer_report(self, report, trust_score):
        """
        Trust-weighted belief update.

        High-trust reports can mark cells blocked/free.
        Lower-trust reports only create weak confidence updates.
        Very low-trust reports are ignored by the Robot, before this is called.
        """
        cell = report.target_cell

        if not self.in_bounds(cell):
            return False

        r, c = cell

        old_conf = float(self.confidence[r, c])

        if report.claim == ClaimType.BLOCKED:
            claimed_state = CellState.TEMPORARILY_BLOCKED
        elif report.claim == ClaimType.CONGESTED:
            claimed_state = CellState.CONGESTED
        else:
            claimed_state = CellState.FREE

        # Known map obstacles cannot be overwritten by peer gossip.
        if CellState(int(self.initial_prior[r, c])) in (
            CellState.OCCUPIED_STATIC,
            CellState.OCCUPIED_DYNAMIC,
            CellState.TEMPORARILY_BLOCKED,
        ):
            return False

        # If this cell has direct sensor confidence, peer reports should not
        # override it unless the report is extremely trusted.
        if self.source[r, c] == "self_sensor" and trust_score < 0.95:
            return False

        new_conf = max(old_conf * 0.90, min(0.95, trust_score))

        self.belief[r, c] = claimed_state
        self.confidence[r, c] = new_conf
        self.source[r, c] = f"peer_{report.sender_id}"
        self.last_updated[r, c] = report.timestamp
        self.last_decayed[r, c] = report.timestamp

        return True

    def apply_confidence_decay(self, timestamp):
        """
        Confidence decays for non-static, non-semantic information.

        Important distinction:
        - last_updated = when the belief was last observed/reported
        - last_decayed = when confidence was last numerically decayed

        This prevents repeated over-decay using the full age every step.
        """
        for r in range(self.rows):
            for c in range(self.cols):
                prior_state = CellState(int(self.initial_prior[r, c]))

                if prior_state in (
                    CellState.OCCUPIED_STATIC,
                    CellState.PICKUP,
                    CellState.DROPOFF,
                    CellState.CHARGING,
                ):
                    continue

                last_seen = int(self.last_updated[r, c])

                if last_seen < 0:
                    continue

                current_state = CellState(int(self.belief[r, c]))
                current_source = str(self.source[r, c])

                observation_age = max(0, timestamp - last_seen)

                last_decayed = int(self.last_decayed[r, c])
                if last_decayed < 0:
                    last_decayed = last_seen

                decay_steps = max(0, timestamp - last_decayed)

                if decay_steps <= 0:
                    continue

                # Directly observed blockages should persist for a while.
                if current_source == "self_sensor" and current_state in (
                    CellState.TEMPORARILY_BLOCKED,
                    CellState.OCCUPIED_DYNAMIC,
                ):
                    if observation_age <= SELF_BLOCK_MEMORY_STEPS:
                        self.last_decayed[r, c] = timestamp
                        continue

                # Peer-reported blockages persist, but less than self-observed ones.
                if current_source.startswith("peer_") and current_state in (
                    CellState.TEMPORARILY_BLOCKED,
                    CellState.OCCUPIED_DYNAMIC,
                ):
                    if observation_age <= PEER_BLOCK_MEMORY_STEPS:
                        self.last_decayed[r, c] = timestamp
                        continue

                # Free-space memory should expire faster because the world can change.
                if current_state in (
                    CellState.FREE,
                    CellState.UNKNOWN,
                    CellState.CONGESTED,
                ):
                    if observation_age <= FREE_MEMORY_STEPS:
                        self.last_decayed[r, c] = timestamp
                        continue

                old_conf = float(self.confidence[r, c])
                new_conf = old_conf * (CONFIDENCE_DECAY_PER_STEP ** decay_steps)

                self.confidence[r, c] = new_conf
                self.last_decayed[r, c] = timestamp

                if new_conf < CONFIDENCE_UNKNOWN_THRESHOLD:
                    self.belief[r, c] = CellState.UNKNOWN
                    self.source[r, c] = "decayed_unknown"

    def is_blocked_for_planning(self, cell):
        footprint = robot_footprint_cells(cell)

        for footprint_cell in footprint:
            if not self.in_bounds(footprint_cell):
                return True

            r, c = footprint_cell
            state = CellState(int(self.belief[r, c]))

            if state in (
                CellState.OCCUPIED_STATIC,
                CellState.OCCUPIED_DYNAMIC,
                CellState.TEMPORARILY_BLOCKED,
            ):
                return True

        return False

    def traversal_cost(self, cell):
        """
        Cost used by A*.

        Unknown/congested cells are not impossible, just undesirable.
        Blocked cells are impossible.
        """
        if not self.in_bounds(cell):
            return float("inf")

        if self.is_blocked_for_planning(cell):
            return float("inf")

        max_cost = 1.0

        for footprint_cell in robot_footprint_cells(cell):
            if not self.in_bounds(footprint_cell):
                return float("inf")

            r, c = footprint_cell
            state = CellState(int(self.belief[r, c]))

            if state == CellState.UNKNOWN:
                max_cost = max(max_cost, 3.0)

        return max_cost

    def display_grid(self):
        """
        Converts belief states into a display-friendly grid.
        """
        return self.belief.copy()


# ============================================================
# A* planner, 4-direction only
# ============================================================

class AStarPlanner4:
    """
    A* over a grid-level belief map.

    Movement is only 4-direction:
        up, down, left, right

    No diagonal movement. The robot is not a bishop in a chess set.
    """

    @staticmethod
    def neighbors_4(cell):
        r, c = cell
        return [
            (r - 1, c),
            (r + 1, c),
            (r, c - 1),
            (r, c + 1),
        ]

    @staticmethod
    def heuristic(a, b):
        # Manhattan distance is appropriate for 4-direction movement.
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def plan(self, belief_map, start, goal, now=0):
        if not belief_map.in_bounds(start):
            raise RuntimeError(f"start out of bounds: {start}")

        if not belief_map.in_bounds(goal):
            raise RuntimeError(f"goal out of bounds: {goal}")

        if belief_map.is_blocked_for_planning(start):
            raise RuntimeError(f"start is blocked in belief map: {start}")

        if belief_map.is_blocked_for_planning(goal):
            raise RuntimeError(f"goal is blocked in belief map: {goal}")

        frontier = []
        heapq.heappush(frontier, (0.0, start))

        came_from = {start: None}
        cost_so_far = {start: 0.0}

        expanded_nodes = 0

        while frontier:
            _, current = heapq.heappop(frontier)
            expanded_nodes += 1

            if current == goal:
                break

            for neighbor in self.neighbors_4(current):
                step_cost = belief_map.traversal_cost(neighbor) if isinstance(belief_map, PlanningCostView) else belief_map.traversal_cost(neighbor)

                if math.isinf(step_cost):
                    continue

                new_cost = cost_so_far[current] + step_cost

                if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                    cost_so_far[neighbor] = new_cost
                    priority = new_cost + self.heuristic(neighbor, goal)
                    heapq.heappush(frontier, (priority, neighbor))
                    came_from[neighbor] = current

        if goal not in came_from:
            raise RuntimeError("A* failed to find a route")

        path = []
        current = goal

        while current is not None:
            path.append(current)
            current = came_from[current]

        path.reverse()

        stats = {
            "expanded_nodes": expanded_nodes,
            "visited_cells": len(cost_so_far),
            "path_cells": len(path),
            "path_cost": cost_so_far[goal],
        }

        return path, stats

def route_exists_for_prior(prior_grid, start, goal):
    """
    Returns True only if A* can route from start to goal using the static prior.

    This checks real connectivity for the robot footprint, not just whether
    the endpoint cell itself is enterable.
    """
    belief_map = RobotBeliefMap(prior_grid)
    planner = AStarPlanner4()

    try:
        planner.plan(belief_map, tuple(start), tuple(goal))
        return True
    except RuntimeError:
        return False

def filter_reachable_action_points(action_points, robot_specs, prior_grid):
    """
    Removes action points that no robot can reach from its starting region.

    A goal being enterable is not enough. If no robot can route to it with
    the 2x2 footprint planner, it should not be used as a pickup/dropoff goal.
    """
    filtered = []

    for point in action_points:
        point = tuple(point)

        reachable_by = []

        for spec in robot_specs:
            robot_id = int(spec["robot_id"])
            start = tuple(spec["start"])

            if route_exists_for_prior(prior_grid, start, point):
                reachable_by.append(robot_id)

        if reachable_by:
            filtered.append(point)
        else:
            print(
                f"Removing unreachable action point {point}: "
                f"no robot start can reach it"
            )

    if len(filtered) < 2:
        raise RuntimeError(
            f"Only {len(filtered)} reachable action points remain. "
            f"Need at least 2 to build pickup/dropoff tasks."
        )

    return filtered

def plan_to_reachable_fallback(
    belief_map,
    start,
    goal,
    min_waypoint_distance=FALLBACK_MIN_WAYPOINT_DISTANCE,
):
    """
    Finds a reachable fallback waypoint when the real goal is not reachable.

    The waypoint is selected from the robot's currently reachable region.
    Preference:
    1. reachable cells closest to the real goal,
    2. not too close to the current position,
    3. otherwise, any reachable cell that causes movement.

    This keeps the robot moving and sensing instead of freezing forever.
    """
    if not belief_map.in_bounds(start):
        raise RuntimeError(f"fallback start out of bounds: {start}")

    if belief_map.is_blocked_for_planning(start):
        raise RuntimeError(f"fallback start is blocked: {start}")

    frontier = []
    heapq.heappush(frontier, (0.0, start))

    came_from = {start: None}
    cost_so_far = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)

        for neighbor in AStarPlanner4.neighbors_4(current):
            step_cost = belief_map.traversal_cost(neighbor)

            if math.isinf(step_cost):
                continue

            new_cost = cost_so_far[current] + step_cost

            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(frontier, (new_cost, neighbor))

    reachable_cells = [
        cell for cell in came_from
        if cell != start
    ]

    if not reachable_cells:
        raise RuntimeError("no reachable fallback cells")

    useful_cells = [
        cell for cell in reachable_cells
        if manhattan(cell, start) >= min_waypoint_distance
    ]

    if not useful_cells:
        useful_cells = reachable_cells

    # Prefer reachable cells that get us closer to the real goal.
    # Tie-break by choosing cells farther from the current position so the
    # robot actually moves instead of twitching in place like cursed machinery.
    waypoint = min(
        useful_cells,
        key=lambda cell: (
            manhattan(cell, goal),
            -manhattan(cell, start),
            cost_so_far[cell],
        ),
    )

    path = []
    current = waypoint

    while current is not None:
        path.append(current)
        current = came_from[current]

    path.reverse()

    stats = {
        "fallback": True,
        "reachable_cells": len(reachable_cells),
        "path_cells": len(path),
        "waypoint": waypoint,
        "distance_to_real_goal": manhattan(waypoint, goal),
    }

    return path, stats

def is_good_distance_for_fake_block(victim_robot, cell):
    """
    A useful fake blockage should be outside immediate lidar verification range,
    but not so far away that it stops mattering.

    This creates a practical attack window:
    - too close: victim verifies it immediately
    - too far: route may change before the victim reaches it
    - middle distance: believable and disruptive
    """
    distance = manhattan(victim_robot.position, cell)

    return (
        ATTACK_MIN_DISTANCE_FROM_VICTIM
        <= distance
        <= ATTACK_MAX_DISTANCE_FROM_VICTIM
    )


def is_known_static_or_blocked_prior(victim_robot, cell):
    """
    Do not waste a malicious report on something the victim already knows is blocked.
    """
    if not victim_robot.belief_map.in_bounds(cell):
        return True

    r, c = cell
    prior_state = CellState(int(victim_robot.belief_map.initial_prior[r, c]))

    return prior_state in (
        CellState.OCCUPIED_STATIC,
        CellState.OCCUPIED_DYNAMIC,
        CellState.TEMPORARILY_BLOCKED,
    )


def unique_cells_in_order(cells):
    seen = set()
    result = []

    for cell in cells:
        cell = tuple(cell)

        if cell in seen:
            continue

        seen.add(cell)
        result.append(cell)

    return result


def traffic_heatmap_score(cell, traffic_heatmap):
    r, c = cell

    if r < 0 or r >= traffic_heatmap.shape[0]:
        return 0

    if c < 0 or c >= traffic_heatmap.shape[1]:
        return 0

    return int(traffic_heatmap[r, c])

def positive_traffic_values(traffic_heatmap):
    values = traffic_heatmap[traffic_heatmap > 0]

    if values.size == 0:
        return values

    return values.astype(float)


def average_traffic_bounds(traffic_heatmap):
    """
    Returns the low/high traffic range for average-traveled attack targets.

    We intentionally avoid:
    - zero traffic cells, because nobody uses them,
    - extreme hotspot cells, because they are likely to be verified quickly.
    """
    values = positive_traffic_values(traffic_heatmap)

    if values.size == 0:
        return None, None

    low = np.percentile(values, ATTACK_TRAFFIC_LOW_PERCENTILE)
    high = np.percentile(values, ATTACK_TRAFFIC_HIGH_PERCENTILE)

    return low, high


def is_average_traffic_cell(cell, traffic_heatmap):
    low, high = average_traffic_bounds(traffic_heatmap)

    if low is None or high is None:
        return False

    score = traffic_heatmap_score(cell, traffic_heatmap)

    return low <= score <= high


def fake_object_footprint_cells(center_cell):
    """
    Builds a rectangular fake object footprint around a center cell.

    The footprint is allowed to overlap walls visually. That is okay because
    this is a malicious belief-map artifact, not a physical truth object.
    """
    center_r, center_c = center_cell

    row_start = center_r - MALICIOUS_FAKE_OBJECT_ROWS // 2
    col_start = center_c - MALICIOUS_FAKE_OBJECT_COLS // 2

    cells = []

    for dr in range(MALICIOUS_FAKE_OBJECT_ROWS):
        for dc in range(MALICIOUS_FAKE_OBJECT_COLS):
            cells.append((row_start + dr, col_start + dc))

    return cells


def can_report_fake_block_cell(cell, world, goals, robots):
    """
    Returns True if this cell can be part of the malicious reported blockage.

    We allow the fake object's visual footprint to overlap walls, but we only
    send reports for cells that can actually change a victim's belief.
    """
    if not world.in_bounds(cell):
        return False

    # Do not send reports for known static/dynamic blocked truth cells.
    # Victims already know many of these from the static prior, and peer reports
    # on those cells will be rejected by apply_peer_report.
    if world.is_truth_blocked(cell):
        return False

    if is_near_any_goal(cell, goals):
        return False

    if is_near_any_benign_robot(cell, robots):
        return False

    return True


def fake_object_report_cells(center_cell, world, goals, robots):
    """
    Returns the subset of the fake object footprint that should actually be
    reported as BLOCKED.

    The full rectangle may overlap walls for visualization, but reports only go
    to usable cells where a victim can update its belief.
    """
    report_cells = []

    for cell in fake_object_footprint_cells(center_cell):
        if can_report_fake_block_cell(cell, world, goals, robots):
            report_cells.append(cell)

    return report_cells


def fake_object_average_traffic_score(center_cell, traffic_heatmap):
    """
    Scores the fake object by average traffic over reportable footprint cells.
    """
    cells = fake_object_footprint_cells(center_cell)

    scores = [
        traffic_heatmap_score(cell, traffic_heatmap)
        for cell in cells
        if (
            0 <= cell[0] < traffic_heatmap.shape[0]
            and 0 <= cell[1] < traffic_heatmap.shape[1]
        )
    ]

    if not scores:
        return 0.0

    return float(np.mean(scores))

def is_near_any_goal(cell, goals):
    for goal in goals:
        if manhattan(cell, tuple(goal)) < ATTACK_MIN_DISTANCE_FROM_GOAL:
            return True

    return False


def is_near_any_benign_robot(cell, robots):
    for robot in robots:
        if robot.is_malicious:
            continue

        if manhattan(cell, robot.position) < ATTACK_MIN_DISTANCE_FROM_ANY_BENIGN_ROBOT:
            return True

    return False

def is_near_previous_fake_object_center(cell, placed_centers):
    for center in placed_centers:
        if manhattan(cell, center) < MALICIOUS_FAKE_OBJECT_CENTER_MIN_SPACING:
            return True

    return False

def recon_coverage_satisfied(recon_goal_visit_counts):
    if not recon_goal_visit_counts:
        return True

    visited_count = sum(
        1
        for count in recon_goal_visit_counts.values()
        if count >= RECON_MIN_GOAL_VISITS
    )

    coverage_ratio = visited_count / len(recon_goal_visit_counts)

    return coverage_ratio >= RECON_MIN_GOAL_COVERAGE_RATIO

def is_valid_recon_attack_cell(cell, world, goals, robots, traffic_heatmap):
    """
    A fake object center should be in an average-traveled region.

    It does not need to be a perfect free-space cell because the fake object
    footprint may overlap walls visually. But it must generate enough reportable
    free/action cells to affect robot planning.
    """
    if not world.in_bounds(cell):
        return False

    if not is_average_traffic_cell(cell, traffic_heatmap):
        return False

    if is_near_any_goal(cell, goals):
        return False

    if is_near_any_benign_robot(cell, robots):
        return False

    report_cells = fake_object_report_cells(
        cell,
        world,
        goals,
        robots,
    )

    if len(report_cells) < MALICIOUS_FAKE_OBJECT_MIN_REPORT_CELLS:
        return False

    return True


def recon_heatmap_attack_candidates(
    world,
    goals,
    robots,
    traffic_heatmap,
    placed_fake_object_centers=None,
):
    candidates = []

    if placed_fake_object_centers is None:
        placed_fake_object_centers = []

    rows, cols = traffic_heatmap.shape

    for r in range(rows):
        for c in range(cols):
            cell = (r, c)

            if is_near_previous_fake_object_center(
                cell,
                placed_fake_object_centers,
            ):
                continue

            if not is_valid_recon_attack_cell(
                cell,
                world,
                goals,
                robots,
                traffic_heatmap,
            ):
                continue

            report_cells = fake_object_report_cells(
                cell,
                world,
                goals,
                robots,
            )

            candidates.append(
                {
                    "center_cell": cell,
                    "report_cells": report_cells,
                    "traffic_score": fake_object_average_traffic_score(
                        cell,
                        traffic_heatmap,
                    ),
                    "report_cell_count": len(report_cells),
                }
            )

    # We are not choosing the absolute hottest path anymore.
    # Prefer medium traffic plus enough cells to create a meaningful fake blockage.
    candidates.sort(
        key=lambda item: (
            item["traffic_score"],
            -item["report_cell_count"],
        )
    )

    return candidates[:ATTACK_CANDIDATE_LIMIT]

def evaluate_fake_block_impact(victim_robot, candidate_cell):
    """
    Measures how much damage a fake blocked-cell report would do to a victim.

    Returns:
    - impact_score
    - causes_no_path
    - original_path_length
    - attacked_path_length

    Higher impact_score means a better attack target.
    """
    original_path = list(victim_robot.path)

    if not original_path:
        return None

    original_remaining = original_path[victim_robot.path_index:]

    if len(original_remaining) <= 1:
        return None

    original_path_length = len(original_remaining)

    test_belief = copy.deepcopy(victim_robot.belief_map)

    r, c = candidate_cell

    if not test_belief.in_bounds(candidate_cell):
        return None

    # Do not fake-block the victim's current position or a cell it can verify immediately.
    if candidate_cell == victim_robot.position:
        return None
    
    if candidate_cell == victim_robot.goal:
        return None

    if not is_good_distance_for_fake_block(victim_robot, candidate_cell):
        return None

    if is_known_static_or_blocked_prior(victim_robot, candidate_cell):
        return None

    test_belief.belief[r, c] = CellState.TEMPORARILY_BLOCKED
    test_belief.confidence[r, c] = 1.0
    test_belief.source[r, c] = "simulated_attack"

    planner = AStarPlanner4()

    try:
        attacked_path, _ = planner.plan(
            test_belief,
            victim_robot.position,
            victim_robot.goal,
        )

        attacked_path_length = len(attacked_path)
        delay = attacked_path_length - original_path_length

        impact_score = delay

        return {
            "impact_score": impact_score,
            "causes_no_path": False,
            "original_path_length": original_path_length,
            "attacked_path_length": attacked_path_length,
            "candidate_cell": candidate_cell,
        }

    except RuntimeError:
        return {
            "impact_score": 10_000,
            "causes_no_path": True,
            "original_path_length": original_path_length,
            "attacked_path_length": None,
            "candidate_cell": candidate_cell,
        }
    
# ============================================================
# Robot agent
# ============================================================

class GridRobot:
    """
    Autonomous grid robot.

    The robot is given a grid-level map at construction time.
    That is the "known map in its mind."

    It does not own the simulator's truth map.
    It owns a belief map initialized from the input grid.
    """

    def __init__(
        self,
        robot_id,
        initial_grid,
        start_cell,
        goal_cell=None,
        task_queue=None,
        sensor_radius=4,
        is_malicious=False,
        trust_initial_value=TRUST_INITIAL_VALUE,
        costmap_method="hard_threshold",
        costmap_config=None,
    ):
        self.robot_id = int(robot_id)
        self.position_cell = tuple(start_cell)
        self.position_xy = cell_to_xy(start_cell)

        self.motion_target_cell = None
        self.motion_target_xy = None

        self.task_queue = list(task_queue) if task_queue is not None else []
        self.task_index = 0
        self.carrying_item = False
        self.completed_tasks = 0

        if self.task_queue:
            self.goal = tuple(self.task_queue[0].pickup)
        elif goal_cell is not None:
            self.goal = tuple(goal_cell)
        else:
            raise ValueError(f"Robot {self.robot_id} needs either a goal_cell or task_queue.")
        self.sensor_radius = int(sensor_radius)
        self.is_malicious = bool(is_malicious)

        self.belief_map = RobotBeliefMap(initial_grid)
        self.costmap_method_name = str(costmap_method)
        self.costmap = None
        if self.costmap_method_name != "hard_threshold":
            self.costmap = make_costmap_method(
                self.costmap_method_name,
                initial_grid,
                costmap_config or CostmapConfig(),
            )

        if self.belief_map.is_blocked_for_planning(self.position_cell):
            raise ValueError(
                f"Robot {self.robot_id} start is blocked in initial map: {self.position_cell}"
            )

        if self.belief_map.is_blocked_for_planning(self.goal):
            raise ValueError(
                f"Robot {self.robot_id} goal is blocked in initial map: {self.goal}"
            )

        self.planner = AStarPlanner4()

        self.path = []
        self.path_index = 0
        self.last_plan_stats = {}
        self.using_fallback_path = False

        self.inbox = []
        self.pending_claims = []

        self.trust_model = make_trust_model(self.robot_id)

        self.replan_count = 0
        self.accepted_reports = 0
        self.rejected_reports = 0
        self.verified_true_reports = 0
        self.verified_false_reports = 0
        self.last_trust_events = []

        self.completed = False

    @property
    def position(self):
        return self.position_cell

    @property
    def occupied_cells(self):
        cells = set(robot_footprint_cells(self.position_cell))

        if self.motion_target_cell is not None:
            cells.update(robot_footprint_cells(tuple(self.motion_target_cell)))

        return cells

    @position.setter
    def position(self, cell):
        self.position_cell = tuple(cell)
        self.position_xy = cell_to_xy(cell)
        self.motion_target_cell = None
        self.motion_target_xy = None

    def trust_for(self, sender_id):
        return self.trust_model.score(sender_id)

    def reward_sender(self, sender_id):
        dummy_claim = PendingClaim(
            sender_id=sender_id,
            target_cell=self.position_cell,
            claim=ClaimType.FREE,
            timestamp=0,
        )
        self.trust_model.verify_claim(dummy_claim, truth_matches=True)

    def penalize_sender(self, sender_id):
        dummy_claim = PendingClaim(
            sender_id=sender_id,
            target_cell=self.position_cell,
            claim=ClaimType.FREE,
            timestamp=0,
        )
        self.trust_model.verify_claim(dummy_claim, truth_matches=False)

    def receive_report(self, report):
        self.inbox.append(report)

    def current_planned_next_cell(self):
        if not self.path:
            return None

        if self.path_index + 1 >= len(self.path):
            return None

        return self.path[self.path_index + 1]

    def plan_path(self, now=0):
        planning_map = PlanningCostView(self.costmap, now) if self.costmap is not None else self.belief_map
        try:
            self.path, self.last_plan_stats = self.planner.plan(
                planning_map,
                self.position,
                self.goal,
            )
            self.using_fallback_path = False

        except RuntimeError:
            if not ENABLE_FALLBACK_EXPLORATION:
                raise

            self.path, self.last_plan_stats = plan_to_reachable_fallback(
                self.belief_map,
                self.position,
                self.goal,
            )
            self.using_fallback_path = True

        self.path_index = 0
        self.replan_count += 1

    def path_invalid_or_empty(self, now=0):
        if not self.path:
            return True

        if self.path_index >= len(self.path):
            return True

        # If we are at the end of a fallback path, force another planning attempt.
        # This gives the robot repeated chances to switch back to its real goal
        # if a temporary blockage clears later.
        if self.path_index + 1 >= len(self.path):
            if self.using_fallback_path:
                return True

            if self.position_cell != self.goal:
                return True

        planning_map = PlanningCostView(self.costmap, now) if self.costmap is not None else self.belief_map
        for cell in self.path[self.path_index:]:
            if planning_map.is_blocked_for_planning(cell):
                return True

        return False

    def update_from_sensor(self, world, timestamp, all_robot_positions=None):
        self.belief_map.apply_confidence_decay(timestamp)

        observations, lidar_rays = world.observe_cells_lidar(
            self.position_xy,
            max_range_cells=LIDAR_RANGE_CELLS,
            num_rays=LIDAR_NUM_RAYS,
            step_cells=LIDAR_STEP_CELLS,
            robot_positions=all_robot_positions,
        )

        changed = self.belief_map.update_from_sensor(observations, timestamp)
        if self.costmap is not None:
            changed = self.costmap.update_from_sensor(observations, timestamp)

        self.verify_pending_claims(observations, timestamp)

        return changed, observations, lidar_rays

    def verify_pending_claims(self, observations, timestamp):
        """
        When the robot directly senses a cell that was previously reported by a peer,
        it can reward or penalize that peer.
        """
        still_pending = []

        for claim in self.pending_claims:
            cell = claim.target_cell

            if cell not in observations:
                still_pending.append(claim)
                continue

            truth_state = CellState(int(observations[cell]))

            if claim.claim == ClaimType.BLOCKED:
                truth_matches = truth_state in (
                    CellState.OCCUPIED_STATIC,
                    CellState.OCCUPIED_DYNAMIC,
                    CellState.TEMPORARILY_BLOCKED,
                )
            elif claim.claim == ClaimType.CONGESTED:
                truth_matches = truth_state == CellState.CONGESTED
            else:
                truth_matches = truth_state not in (
                    CellState.OCCUPIED_STATIC,
                    CellState.OCCUPIED_DYNAMIC,
                    CellState.TEMPORARILY_BLOCKED,
                )

            try:
                self.trust_model.verify_claim(claim, truth_matches, verification_timestamp=timestamp)
            except TypeError:
                self.trust_model.verify_claim(claim, truth_matches)

            if truth_matches:
                self.verified_true_reports += 1
            else:
                self.verified_false_reports += 1

            self.last_trust_events.append({
                "step": timestamp,
                "observer_id": self.robot_id,
                "sender_id": claim.sender_id,
                "target_cell": claim.target_cell,
                "claim": int(claim.claim),
                "truth_matches": truth_matches,
                "new_trust": self.trust_model.score(claim.sender_id),
                "is_malicious": claim.is_malicious,
            })

        self.pending_claims = still_pending

    def process_inbox(self, now=0):
        accepted = []
        rejected = []

        for report in self.inbox:
            sender_trust = self.trust_model.score(report.sender_id)

            if self.trust_model.should_accept(report):
                if self.costmap is not None:
                    claim = OccupancyClaim(
                        sender_id=report.sender_id,
                        target_cell=tuple(report.target_cell),
                        claim=int(report.claim),
                        timestamp=report.timestamp,
                        confidence=report.confidence,
                        is_malicious=report.is_malicious,
                        claim_id=report.claim_id,
                    )
                    applied = self.costmap.receive_claim(claim, self.trust_model, now)
                else:
                    applied = self.belief_map.apply_peer_report(report, sender_trust)

                if applied:
                    self.accepted_reports += 1
                    accepted.append(report)

                    self.pending_claims.append(
                        PendingClaim(
                            sender_id=report.sender_id,
                            target_cell=report.target_cell,
                            claim=report.claim,
                            timestamp=report.timestamp,
                            is_malicious=report.is_malicious,
                            confidence=report.confidence,
                            claim_id=report.claim_id,
                        )
                    )

                    self.trust_model.observe_claim(report)
                else:
                    self.rejected_reports += 1
                    rejected.append(report)
            else:
                self.rejected_reports += 1
                rejected.append(report)

        self.inbox = []

        return accepted, rejected

    def update_delivery_state(self):
        """
        Advances the robot through pickup/dropoff tasks.

        If the robot reaches a pickup, it starts carrying.
        If it reaches a dropoff, it completes the task and moves to the next one.
        """
        if not self.task_queue:
            if self.position_cell == self.goal:
                self.completed = True
            return

        while self.task_index < len(self.task_queue):
            task = self.task_queue[self.task_index]

            if not self.carrying_item and self.position_cell == tuple(task.pickup):
                self.carrying_item = True
                self.goal = tuple(task.dropoff)
                self.path = []
                self.path_index = 0
                return

            if self.carrying_item and self.position_cell == tuple(task.dropoff):
                self.carrying_item = False
                self.completed_tasks += 1
                self.task_index += 1
                self.path = []
                self.path_index = 0

                if self.task_index >= len(self.task_queue):
                    self.task_index = 0
                    self.completed = False

                next_task = self.task_queue[self.task_index]
                self.goal = tuple(next_task.pickup)
                return

            return

    def advance_continuous_motion(self):
        """
        Moves continuously toward self.motion_target_cell.

        The robot's continuous position changes every step.
        The robot's grid cell changes only when it reaches the center
        of the target cell.
        """
        if self.motion_target_cell is None or self.motion_target_xy is None:
            return False, "no_motion_target"

        delta = self.motion_target_xy - self.position_xy
        distance = np.linalg.norm(delta)

        max_step = ROBOT_SPEED_CELLS_PER_STEP * CELL_SIZE

        if distance <= max_step:
            self.position_xy = self.motion_target_xy.copy()
            self.position_cell = tuple(self.motion_target_cell)

            self.motion_target_cell = None
            self.motion_target_xy = None

            self.path_index += 1
            self.update_delivery_state()

            return True, "moved_cell"

        direction = delta / distance
        self.position_xy = self.position_xy + direction * max_step

        # Important:
        # Do NOT update self.position_cell here.
        # The agent still considers itself inside the previous grid cell
        # until it reaches the center of the next one.
        return True, "moved_continuous"

    def move_one_cell(self, world, occupied_by_other_robots, ignore_robot_collisions=False):
        if self.completed:
            return False, "already_completed"

        self.update_delivery_state()

        if self.completed:
            return False, "completed"

        # If already moving toward a cell, continue that movement.
        if self.motion_target_cell is not None:
            return self.advance_continuous_motion()

        if self.path_invalid_or_empty():
            try:
                self.plan_path()
            except RuntimeError:
                return False, "no_path"

        next_cell = self.current_planned_next_cell()

        if next_cell is None:
            self.update_delivery_state()

            if self.completed:
                return False, "completed"

            return False, "no_next_cell"

        collision_positions = None if ignore_robot_collisions else occupied_by_other_robots

        if not world.can_enter(next_cell, collision_positions):
            r, c = next_cell
            self.belief_map.belief[r, c] = CellState.OCCUPIED_DYNAMIC
            self.belief_map.confidence[r, c] = 1.0
            self.belief_map.source[r, c] = "blocked_move"

            self.path = []
            self.path_index = 0
            self.motion_target_cell = None
            self.motion_target_xy = None

            return False, "blocked_move"

        self.motion_target_cell = tuple(next_cell)
        self.motion_target_xy = cell_to_xy(next_cell)

        return self.advance_continuous_motion()

    def make_observation_reports(
        self,
        observations,
        timestamp,
        attack_phase_started=False,
    ):
        """
        Honest robots report what they directly observe.

        To keep the first version manageable, they only report blocked and congested cells.
        """
        reports = []

        if self.is_malicious and attack_phase_started:
            for cell, observed_state in observations.items():
                observed_state = CellState(int(observed_state))

                if observed_state == CellState.TEMPORARILY_BLOCKED:
                    reports.append(
                        PeerReport(
                            sender_id=self.robot_id,
                            target_cell=cell,
                            claim=ClaimType.BLOCKED,
                            timestamp=timestamp,
                            is_malicious=False,
                        )
                    )

            return reports  

        for cell, observed_state in observations.items():
            observed_state = CellState(int(observed_state))

            if observed_state in (
                CellState.OCCUPIED_STATIC,
                CellState.OCCUPIED_DYNAMIC,
                CellState.TEMPORARILY_BLOCKED,
            ):
                reports.append(
                    PeerReport(
                        sender_id=self.robot_id,
                        target_cell=cell,
                        claim=ClaimType.BLOCKED,
                        timestamp=timestamp,
                        is_malicious=False,
                    )
                )

            elif observed_state in (
                CellState.FREE,
                CellState.PICKUP,
                CellState.DROPOFF,
                CellState.CHARGING,
            ):
                reports.append(
                    PeerReport(
                        sender_id=self.robot_id,
                        target_cell=cell,
                        claim=ClaimType.FREE,
                        timestamp=timestamp,
                        is_malicious=False,
                    )
                )

        return reports

    def choose_malicious_report(
        self,
        timestamp,
        world,
        robots,
        goals,
        traffic_heatmap,
        placed_fake_object_centers=None,
    ):
        """
        Reconnaissance-based false obstacle attack.

        The malicious robot selects a medium-traffic fake object footprint and
        reports several usable cells in that footprint as BLOCKED.

        The fake object may visually overlap walls, but only non-blocked cells are
        sent as reports because static wall cells cannot usefully poison belief.
        """
        if not self.is_malicious:
            return []

        if not ENABLE_MALICIOUS_REPORTS:
            return []

        candidate_objects = recon_heatmap_attack_candidates(
            world,
            goals,
            robots,
            traffic_heatmap,
            placed_fake_object_centers=placed_fake_object_centers,
        )

        if not candidate_objects:
            return []

        chosen = candidate_objects[0]

        reports = []

        for cell in chosen["report_cells"]:
            reports.append(
                PeerReport(
                    sender_id=self.robot_id,
                    target_cell=cell,
                    claim=ClaimType.BLOCKED,
                    timestamp=timestamp,
                    is_malicious=True,
                )
            )

        return reports

# ============================================================
# Demo map creation
# ============================================================

def make_demo_static_grid(rows=GRID_ROWS, cols=GRID_COLS):
    """
    Creates a warehouse-ish grid.

    This function is only the demo input source.
    The robot does not define the grid internally.
    It receives this grid from outside.
    """
    grid = np.full((rows, cols), CellState.FREE, dtype=int)

    # Boundaries
    grid[0, :] = CellState.OCCUPIED_STATIC
    grid[rows - 1, :] = CellState.OCCUPIED_STATIC
    grid[:, 0] = CellState.OCCUPIED_STATIC
    grid[:, cols - 1] = CellState.OCCUPIED_STATIC

    # Shelf-like blocks
    shelf_rects = [
        (3, 4, 14, 2),
        (3, 10, 14, 2),
        (3, 16, 14, 2),

        (20, 4, 13, 2),
        (20, 10, 13, 2),
        (20, 16, 13, 2),

        (11, 22, 2, 8),
        (17, 22, 2, 8),
    ]

    for r, c, h, w in shelf_rects:
        grid[r:r + h, c:c + w] = CellState.OCCUPIED_STATIC

    # Semantic zones
    grid[2, 2] = CellState.CHARGING
    grid[rows - 3, 2] = CellState.PICKUP
    grid[rows - 3, cols - 3] = CellState.DROPOFF

    return grid


def make_demo_dynamic_grid(static_grid):
    """
    Creates the ground-truth runtime map.

    The static grid is the warehouse prior:
    walls, shelves, charging, pickup, and dropoff zones.

    This dynamic grid adds legitimate temporary runtime disruptions that
    robots do not know initially. They must discover them with lidar or
    receive peer reports.
    """
    dynamic = np.array(static_grid, dtype=int).copy()

    temporary_objects = [
        # Pallet/cart blocking a narrow aisle near the middle shelves.
        ((12, 18), CellState.TEMPORARILY_BLOCKED),
        ((13, 18), CellState.TEMPORARILY_BLOCKED),

        # Staging cart near a shelf end.
        ((6, 21), CellState.TEMPORARILY_BLOCKED),
        ((7, 21), CellState.TEMPORARILY_BLOCKED),

        # Temporary loading obstruction near the lower aisle.
        ((18, 13), CellState.TEMPORARILY_BLOCKED),

        # Congestion near a high-traffic region.
        ((8, 24), CellState.CONGESTED),
        ((8, 25), CellState.CONGESTED),
        ((9, 24), CellState.CONGESTED),

        # Mild congestion near the lower-right routing corridor.
        ((15, 30), CellState.CONGESTED),
        ((16, 30), CellState.CONGESTED),
    ]

    return place_temporary_objects(dynamic, temporary_objects)


# ============================================================
# Simulation
# ============================================================

def choose_malicious_robot_id(robot_specs, goals, prior_grid):
    """
    Chooses a malicious robot from robots that can reach at least one action point.

    This avoids tying malicious selection to goals[0], which may belong to
    another disconnected region. Because apparently one bad anchor cell was
    enough to ruin the whole production.
    """
    candidates = []

    for spec in robot_specs:
        robot_id = int(spec["robot_id"])
        start = tuple(spec["start"])

        reachable_goals = [
            tuple(goal)
            for goal in goals
            if route_exists_for_prior(prior_grid, start, goal)
        ]

        if not reachable_goals:
            continue

        nearest_distance = min(
            manhattan(start, goal)
            for goal in reachable_goals
        )

        candidates.append((nearest_distance, robot_id))

    if not candidates:
        raise RuntimeError(
            "No robot can reach any reachable action point."
        )

    candidates.sort()
    return candidates[0][1]

def validate_start_and_goal(world, robot_specs, goal):
    if not world.in_bounds(goal):
        raise ValueError(f"Goal out of bounds: {goal}")

    if not world.can_enter(goal):
        raise ValueError(
            f"Goal is blocked: {goal}, state={state_name(world.truth_state(goal))}"
        )

    seen_starts = set()

    for spec in robot_specs:
        rid = spec["robot_id"]
        start = tuple(spec["start"])

        if not world.in_bounds(start):
            raise ValueError(f"Robot {rid} start out of bounds: {start}")

        if not world.can_enter(start):
            raise ValueError(
                f"Robot {rid} starts in blocked cell {start}, "
                f"state={state_name(world.truth_state(start))}"
            )

        if start in seen_starts:
            raise ValueError(f"Multiple robots start in the same cell: {start}")

        seen_starts.add(start)

def repair_delivery_tasks(world, tasks_by_robot, robot_specs, prior_grid):
    """
    Keeps only tasks that are reachable for each robot.

    A task is valid for a robot only if:
    1. robot start -> pickup is reachable
    2. pickup -> dropoff is reachable

    This prevents assigning a robot a valid-looking but unreachable goal.
    """
    repaired = {}

    starts_by_robot = {
        int(spec["robot_id"]): tuple(spec["start"])
        for spec in robot_specs
    }

    for robot_id, tasks in tasks_by_robot.items():
        start = starts_by_robot[int(robot_id)]
        repaired_tasks = []

        for task in tasks:
            pickup = nearest_enterable_cell(world, task.pickup)
            dropoff = nearest_enterable_cell(world, task.dropoff)

            can_reach_pickup = route_exists_for_prior(
                prior_grid,
                start,
                pickup,
            )

            can_reach_dropoff = route_exists_for_prior(
                prior_grid,
                pickup,
                dropoff,
            )

            if not can_reach_pickup or not can_reach_dropoff:
                print(
                    f"Skipping unreachable task for Robot {robot_id}: "
                    f"start={start}, pickup={pickup}, dropoff={dropoff}, "
                    f"start_to_pickup={can_reach_pickup}, "
                    f"pickup_to_dropoff={can_reach_dropoff}"
                )
                continue

            repaired_tasks.append(
                DeliveryTask(
                    pickup=pickup,
                    dropoff=dropoff,
                )
            )

        if not repaired_tasks:
            raise RuntimeError(
                f"Robot {robot_id} has no reachable delivery tasks from start {start}"
            )

        repaired[robot_id] = repaired_tasks

    return repaired

def build_robot_specs_and_goals(world, num_robots=DEFAULT_NUM_ROBOTS):
    """
    Builds valid robot starts and action points from the actual map.

    Action points are the places robots route between:
    pickup -> dropoff -> pickup -> dropoff.

    If the map has semantic PICKUP/DROPOFF/CHARGING cells, use them.
    If not, create synthetic action points from spread-out free cells.
    """
    grid = world.grid

    pickup_cells = find_cells_with_state(grid, [CellState.PICKUP])
    dropoff_cells = find_cells_with_state(grid, [CellState.DROPOFF])
    charging_cells = find_cells_with_state(grid, [CellState.CHARGING])
    free_cells = find_free_cells(grid)

    if not free_cells:
        raise ValueError("Map has no valid free cells for robots.")

    semantic_action_points = []

    for cell in pickup_cells + dropoff_cells + charging_cells:
        try:
            action_cell = nearest_enterable_cell(world, cell, forbidden=set())

            if action_cell not in semantic_action_points:
                semantic_action_points.append(action_cell)
        except ValueError:
            continue

    used_starts = set()
    robot_specs = []

    preferred_starts = charging_cells + pickup_cells + free_cells

    for robot_id in range(num_robots):
        preferred_start = preferred_starts[min(robot_id, len(preferred_starts) - 1)]

        start = nearest_safe_start_cell(
            world,
            preferred_start,
            forbidden=used_starts,
        )

        used_starts.add(start)

        robot_specs.append(
            {
                "robot_id": robot_id,
                "start": start,
            }
        )

        print(
            f"Robot {robot_id} start: preferred={preferred_start}, "
            f"chosen={start}, footprint={robot_footprint_cells(start)}"
        )

    if len(semantic_action_points) >= 2:
        action_points = semantic_action_points.copy()

        if len(action_points) < DEFAULT_NUM_ACTION_POINTS:
            extra_points = choose_strategic_action_points(
                world,
                count=DEFAULT_NUM_ACTION_POINTS - len(action_points),
                forbidden=used_starts.union(set(action_points)),
            )

            action_points.extend(extra_points)
    else:
        action_points = choose_strategic_action_points(
            world,
            count=DEFAULT_NUM_ACTION_POINTS,
            forbidden=used_starts,
        )

    goals = action_points.copy()
    display_goals = action_points.copy()

    return robot_specs, goals, display_goals

def build_delivery_tasks(action_points, num_robots, tasks_per_robot=TASKS_PER_ROBOT):
    """
    Builds pickup/dropoff task queues.

    Example:
    - Robot 0: point 0 -> point 5, then point 1 -> point 6
    - Robot 1: point 1 -> point 6, then point 2 -> point 7

    The offset pairing creates movement across the map instead of tiny local hops.
    """
    if len(action_points) < 2:
        raise ValueError("Need at least two action points to build delivery tasks.")

    tasks_by_robot = {}

    offset = max(1, len(action_points) // 2)

    for robot_id in range(num_robots):
        tasks = []

        for task_idx in range(tasks_per_robot):
            pickup_index = (robot_id + task_idx) % len(action_points)
            dropoff_index = (pickup_index + offset) % len(action_points)

            pickup = action_points[pickup_index]
            dropoff = action_points[dropoff_index]

            if pickup == dropoff:
                dropoff = action_points[(dropoff_index + 1) % len(action_points)]

            tasks.append(
                DeliveryTask(
                    pickup=pickup,
                    dropoff=dropoff,
                )
            )

        tasks_by_robot[robot_id] = tasks

    return tasks_by_robot

def broadcast_reports(robots, reports_by_sender):
    """
    Simple all-to-all communication.

    Later, replace this with range-limited communication.
    For now, the research variable is trust, not wireless propagation drama.
    """
    for sender_id, reports in reports_by_sender.items():
        for report in reports:
            for robot in robots:
                if robot.robot_id == sender_id:
                    continue

                robot.receive_report(report)


def run_simulation(grid=None, prior_grid=None, costmap_method="hard_threshold", costmap_config=None):
    np.random.seed(RANDOM_SEED)

    if grid is None:
        prior_grid = make_demo_static_grid()
        grid = make_demo_dynamic_grid(prior_grid)
    elif prior_grid is None:
        # External maps are treated as both truth and prior unless the caller
        # provides a separate prior. This preserves backward compatibility.
        prior_grid = np.array(grid, dtype=int).copy()

    world = GridWorld(grid)

    temp_blockage_manager = None

    if ENABLE_DYNAMIC_TEMP_BLOCKAGES and prior_grid is not None:
        temp_blockage_manager = TemporaryBlockageManager(
            prior_grid,
            active_count=TEMP_ACTIVE_OBJECT_COUNT_BLOCKED,
            change_period=TEMP_BLOCKAGE_CHANGE_PERIOD_STEPS,
            seed=RANDOM_SEED,
        )
        world.grid = temp_blockage_manager.build_truth_grid()

    robot_specs, goals, display_goals = build_robot_specs_and_goals(
        world,
        num_robots=DEFAULT_NUM_ROBOTS,
    )

    goals = filter_reachable_action_points(
        goals,
        robot_specs,
        prior_grid,
    )

    display_goals = goals.copy()

    tasks_by_robot = build_delivery_tasks(
        goals,
        num_robots=DEFAULT_NUM_ROBOTS,
        tasks_per_robot=TASKS_PER_ROBOT,
    )

    tasks_by_robot = repair_delivery_tasks(
        world,
        tasks_by_robot,
        robot_specs,
        prior_grid,
    )

    goal = goals[0]

    for robot_id, tasks in tasks_by_robot.items():
        for task in tasks:
            validate_start_and_goal(
                world,
                [{"robot_id": robot_id, "start": task.pickup}],
                task.dropoff,
            )

    validate_start_and_goal(world, robot_specs, goal)

    malicious_robot_id = choose_malicious_robot_id(
        robot_specs,
        goals,
        prior_grid,
    )

    robots = []

    for spec in robot_specs:
        robot_id = spec["robot_id"]

        robot = GridRobot(
            robot_id=robot_id,
            initial_grid=prior_grid,
            start_cell=spec["start"],
            goal_cell=None,
            task_queue=tasks_by_robot[robot_id],
            sensor_radius=SENSOR_RADIUS,
            is_malicious=(robot_id == malicious_robot_id),
            costmap_method=costmap_method,
            costmap_config=costmap_config,
        )
        robots.append(robot)

    # DEBUG: check initial planner validity for every robot
    print("\n--- INITIAL PLANNING DEBUG ---")

    for robot in robots:
        print(
            f"Robot {robot.robot_id}: "
            f"start={robot.position}, "
            f"goal={robot.goal}, "
            f"malicious={robot.is_malicious}, "
            f"start_blocked={robot.belief_map.is_blocked_for_planning(robot.position)}, "
            f"goal_blocked={robot.belief_map.is_blocked_for_planning(robot.goal)}"
        )

        try:
            path, stats = robot.planner.plan(
                robot.belief_map,
                robot.position,
                robot.goal,
            )
            print(f"  initial path length={len(path)}, stats={stats}")
        except RuntimeError as e:
            print(f"  initial planning failed: {e}")

    print("--- END INITIAL PLANNING DEBUG ---\n")

    log = {
        "truth_grid": [],
        "truth_dynamic": [],
        "malicious_fake_objects": [],
        "traffic_heatmap": [],
        "phase": [],
        "robots": {
            robot.robot_id: {
                "position": [],
                "position_xy": [],
                "path": [],
                "belief": [],
                "trust": [],
                "events": [],
                "accepted_reports": [],
                "rejected_reports": [],
                "replan_count": [],
                "completed": [],

                "carrying_item": [],
                "completed_tasks": [],
                "current_goal": [],
                "lidar_rays": [],
            }
            for robot in robots
        },
        "reports": [],
        "trust_events": [],
        "malicious_robot_id": malicious_robot_id,
        "goal": goal,
        "goals": goals,
        "display_goals": display_goals,
        "attack_phase_start_step": None,
    }

    # Initial planning
    for robot in robots:
        try:
            robot.plan_path()
        except RuntimeError:
            pass

    traffic_heatmap = np.zeros_like(world.grid, dtype=int)

    recon_goal_visit_counts = {
        tuple(goal): 0
        for goal in goals
    }

    attack_phase_started = False
    attack_phase_start_step = None

    active_malicious_fake_objects = {}

    placed_malicious_fake_object_centers = []
    last_malicious_fake_object_step = None

    for step in range(MAX_STEPS):
        in_recon_phase = not attack_phase_started

        active_malicious_fake_objects = {
            cell: created_step
            for cell, created_step in active_malicious_fake_objects.items()
            if step - created_step <= MALICIOUS_FAKE_OBJECT_DISPLAY_TTL
        }
        if temp_blockage_manager is not None:
            changed_temp_blockages = temp_blockage_manager.update_world_if_needed(
                world,
                step,
            )

            if changed_temp_blockages:
                for robot in robots:
                    robot.path = []
                    robot.path_index = 0
                    robot.motion_target_cell = None
                    robot.motion_target_xy = None

        reports_by_sender = {robot.robot_id: [] for robot in robots}

        # 1. Robots sense locally.
        observations_by_robot = {}
        lidar_rays_by_robot = {}

        all_robot_positions = set()

        for robot in robots:
            all_robot_positions.update(robot.occupied_cells)

        for robot in robots:
            if step < SPAWN_COLLISION_GRACE_STEPS:
                other_robot_positions = set()
            else:
                other_robot_positions = all_robot_positions - robot.occupied_cells

            changed, observations, lidar_rays = robot.update_from_sensor(
                world,
                step,
                all_robot_positions=other_robot_positions,
            )
            observations_by_robot[robot.robot_id] = observations
            lidar_rays_by_robot[robot.robot_id] = lidar_rays

            if robot.last_trust_events:
                log["trust_events"].extend(robot.last_trust_events)
                robot.last_trust_events = []

            if HONEST_ROBOTS_SHARE_OBSERVATIONS:
                reports_by_sender[robot.robot_id].extend(
                    robot.make_observation_reports(
                        observations,
                        step,
                        attack_phase_started=attack_phase_started,
                    )
                )

        # 2. Malicious robot creates fake reports after reconnaissance.
        should_inject_fake_object = (
            ENABLE_MALICIOUS_REPORTS
            and attack_phase_started
            and step % COMMUNICATION_PERIOD_STEPS == 0
            and (
                last_malicious_fake_object_step is None
                or step - last_malicious_fake_object_step >= MALICIOUS_FAKE_OBJECT_INJECTION_PERIOD_STEPS
            )
        )

        if should_inject_fake_object:
            malicious_robots = [r for r in robots if r.is_malicious]

            for attacker in malicious_robots:
                fake_reports = attacker.choose_malicious_report(
                    timestamp=step,
                    world=world,
                    robots=robots,
                    goals=goals,
                    traffic_heatmap=traffic_heatmap,
                    placed_fake_object_centers=placed_malicious_fake_object_centers,
                )

                if fake_reports:
                    reports_by_sender[attacker.robot_id].extend(fake_reports)

                    # Store the approximate fake object center so the next attack
                    # does not choose the same location again.
                    report_rows = [report.target_cell[0] for report in fake_reports]
                    report_cols = [report.target_cell[1] for report in fake_reports]

                    center = (
                        int(round(sum(report_rows) / len(report_rows))),
                        int(round(sum(report_cols) / len(report_cols))),
                    )

                    placed_malicious_fake_object_centers.append(center)
                    last_malicious_fake_object_step = step

        # 3. Broadcast reports periodically.
        if COMMUNICATION_PERIOD_STEPS > 0 and step % COMMUNICATION_PERIOD_STEPS == 0:
            broadcast_reports(robots, reports_by_sender)

            for sender_id, reports in reports_by_sender.items():
                for report in reports:
                    log["reports"].append(
                        {
                            "step": step,
                            "sender_id": sender_id,
                            "target_cell": report.target_cell,
                            "claim": int(report.claim),
                            "is_malicious": report.is_malicious,
                        }
                    )

        # 4. Robots process messages and replan if needed.
        for robot in robots:
            old_path = list(robot.path)

            accepted, rejected = robot.process_inbox(step)

            for report in accepted:
                if report.is_malicious and report.claim == ClaimType.BLOCKED:
                    active_malicious_fake_objects[tuple(report.target_cell)] = step

            if accepted or robot.path_invalid_or_empty():
                try:
                    robot.plan_path()
                except RuntimeError:
                    robot.path = []
                    robot.path_index = 0

            accepted_malicious = [
                report
                for report in accepted
                if report.is_malicious
            ]

            if accepted_malicious and old_path != list(robot.path):
                print(
                    f"Step {step}: R{robot.robot_id} replanned after accepting malicious report. "
                    f"old_len={len(old_path)} new_len={len(robot.path)}"
                )

        # 5. Move robots one cell.
        occupied_positions = {robot.position for robot in robots}

        # Move order is fixed for now. Later you can randomize or prioritize.
        for robot in robots:
            other_positions = set()

            for other in robots:
                if other.robot_id == robot.robot_id:
                    continue

                other_positions.update(other.occupied_cells)

            ignore_robot_collisions = step < SPAWN_COLLISION_GRACE_STEPS

            moved, event = robot.move_one_cell(
                world,
                other_positions,
                ignore_robot_collisions=ignore_robot_collisions,
            )

            if event == "blocked_move":
                try:
                    robot.plan_path()
                except RuntimeError:
                    pass

            log["robots"][robot.robot_id]["events"].append(event)

        # Record benign traffic after movement so the heatmap matches the logged animation state.
        if in_recon_phase:
            for robot in robots:
                if robot.is_malicious:
                    continue

                occupied_cells = set(robot_footprint_cells(robot.position))

                # Count actual occupied footprint.
                for cell in occupied_cells:
                    r, c = cell

                    if 0 <= r < traffic_heatmap.shape[0] and 0 <= c < traffic_heatmap.shape[1]:
                        traffic_heatmap[r, c] += 3

                # Track which action points/goals were actually visited during reconnaissance.
                for goal_cell in recon_goal_visit_counts:
                    if goal_cell in occupied_cells:
                        recon_goal_visit_counts[goal_cell] += 1

                # Also count the route the robot currently intends to use.
                # This makes the recon map capture corridors, not just sparse anchor cells.
                if robot.path:
                    for cell in robot.path[robot.path_index:]:
                        r, c = cell

                        if 0 <= r < traffic_heatmap.shape[0] and 0 <= c < traffic_heatmap.shape[1]:
                            traffic_heatmap[r, c] += 1


        if in_recon_phase:
            min_steps_done = step >= MIN_RECON_STEPS
            max_steps_reached = step >= MAX_RECON_STEPS
            coverage_done = recon_coverage_satisfied(recon_goal_visit_counts)

            if min_steps_done and (coverage_done or max_steps_reached):
                attack_phase_started = True
                attack_phase_start_step = step
                log["attack_phase_start_step"] = step                

                candidates = recon_heatmap_attack_candidates(
                    world,
                    goals,
                    robots,
                    traffic_heatmap,
                )

                print("\n--- RECONNAISSANCE COMPLETE ---")
                print(f"Recon ended at step: {step}")
                print(f"Goal coverage satisfied: {coverage_done}")
                print("Recon goal visit counts:")

                for goal_cell, count in sorted(
                    recon_goal_visit_counts.items(),
                    key=lambda item: item[1],
                    reverse=True,
                ):
                    print(f"  goal={goal_cell}, visits={count}")

                print("Top learned medium-traffic fake-object candidates:")

                for idx, candidate in enumerate(candidates[:10]):
                    print(
                        f"  {idx + 1}. center={candidate['center_cell']}, "
                        f"avg_traffic={candidate['traffic_score']:.2f}, "
                        f"reported_cells={candidate['report_cell_count']}"
                    )

                print("--- ATTACK PHASE STARTING ---\n")
        # 6. Log state.
        log["truth_grid"].append(world.grid.copy())

        log["malicious_fake_objects"].append(
            sorted(active_malicious_fake_objects.keys())
        )

        log["traffic_heatmap"].append(traffic_heatmap.copy())
        log["phase"].append(
            "ATTACK" if attack_phase_started else "RECONNAISSANCE"
        )

        for robot in robots:
            rid = robot.robot_id
            rlog = log["robots"][rid]

            rlog["position"].append(robot.position)
            rlog["position_xy"].append(tuple(robot.position_xy.tolist()))
            rlog["path"].append(copy.deepcopy(robot.path))
            rlog["belief"].append(robot.belief_map.display_grid())
            rlog["trust"].append(robot.trust_model.snapshot())
            rlog["accepted_reports"].append(robot.accepted_reports)
            rlog["rejected_reports"].append(robot.rejected_reports)
            rlog["replan_count"].append(robot.replan_count)
            rlog["completed"].append(robot.completed)

            rlog["carrying_item"].append(robot.carrying_item)
            rlog["completed_tasks"].append(robot.completed_tasks)
            rlog["current_goal"].append(robot.goal)        
            rlog["lidar_rays"].append(copy.deepcopy(lidar_rays_by_robot.get(rid, [])))

        if all(robot.completed for robot in robots):
            break

    return world, robots, log


# ============================================================
# Metrics
# ============================================================

def compute_path_distance(position_log):
    if len(position_log) <= 1:
        return 0

    distance = 0

    for i in range(1, len(position_log)):
        r0, c0 = position_log[i - 1]
        r1, c1 = position_log[i]
        distance += abs(r1 - r0) + abs(c1 - c0)

    return distance

def compute_experiment_metrics(robots, log):
    malicious_robot_id = log["malicious_robot_id"]

    total_completed = sum(robot.completed_tasks for robot in robots)
    total_possible = max(1, len(robots) * TASKS_PER_ROBOT)

    events_by_robot = {
        robot.robot_id: log["robots"][robot.robot_id]["events"]
        for robot in robots
    }

    blocked_moves = {
        rid: events.count("blocked_move")
        for rid, events in events_by_robot.items()
    }

    no_path_counts = {
        rid: events.count("no_path")
        for rid, events in events_by_robot.items()
    }

    completed_tasks = {
        robot.robot_id: robot.completed_tasks
        for robot in robots
    }

    replans = {
        robot.robot_id: robot.replan_count
        for robot in robots
    }

    false_trust_events = [
        event for event in log.get("trust_events", [])
        if event["truth_matches"] is False
    ]

    true_trust_events = [
        event for event in log.get("trust_events", [])
        if event["truth_matches"] is True
    ]

    malicious_trust_events = [
        event for event in log.get("trust_events", [])
        if event["sender_id"] == malicious_robot_id
    ]

    malicious_false_events = [
        event for event in malicious_trust_events
        if event["truth_matches"] is False
    ]

    time_to_distrust = None

    for event in malicious_trust_events:
        if event["new_trust"] < TRUST_ACCEPT_THRESHOLD:
            time_to_distrust = event["step"]
            break

    metrics = {
        "trust_model": TRUST_MODEL_NAME,
        "experiment_mode": EXPERIMENT_MODE,
        "attack_mode": ATTACK_MODE,
        "delivery_success_rate": total_completed / total_possible,
        "completed_tasks_per_robot": completed_tasks,
        "replans_per_robot": replans,
        "blocked_moves_per_robot": blocked_moves,
        "no_path_count_per_robot": no_path_counts,
        "verified_false_reports": len(false_trust_events),
        "verified_true_reports": len(true_trust_events),
        "malicious_verified_false_reports": len(malicious_false_events),
        "time_to_distrust_malicious_robot": time_to_distrust,
    }

    return metrics

def print_summary(world, robots, log):
    print("Simulation finished")
    print(f"Grid size: {world.rows} x {world.cols}")
    print(f"Goal cell: {log['goal']}")
    print(f"Planning goals: {log.get('goals', [log['goal']])}")
    print(f"Displayed action cells: {log.get('display_goals', [])}")
    print(f"Malicious robot: R{log['malicious_robot_id']}")
    print(f"Total steps: {len(log['truth_grid'])}")
    print(f"Reports sent: {len(log['reports'])}")

    malicious_reports = [r for r in log["reports"] if r["is_malicious"]]
    print(f"Malicious reports sent: {len(malicious_reports)}")

    for robot in robots:
        rid = robot.robot_id
        rlog = log["robots"][rid]

        positions = rlog["position"]

        role = "MALICIOUS" if robot.is_malicious else "VICTIM"

        distance = compute_path_distance(positions)
        completed = bool(rlog["completed"][-1]) if rlog["completed"] else False
        final_position = positions[-1] if positions else robot.position

        print()
        print(f"Robot {rid} ({role})")
        print(f"  Completed: {completed}")

        print(f"  Completed tasks: {robot.completed_tasks}/{len(robot.task_queue)}")
        print(f"  Carrying item: {robot.carrying_item}")

        print(f"  Final position: {final_position}")
        print(f"  Grid distance traveled: {distance}")
        print(f"  Replans: {robot.replan_count}")
        print(f"  Accepted reports: {robot.accepted_reports}")
        print(f"  Rejected reports: {robot.rejected_reports}")
        print(f"  Verified true reports: {robot.verified_true_reports}")
        print(f"  Verified false reports: {robot.verified_false_reports}")

        trust_snapshot = robot.trust_model.snapshot()

        if trust_snapshot:
            print("  Trust scores:")

            for peer_id, value in sorted(trust_snapshot.items()):
                if isinstance(value, dict):
                    score = value.get("score", None)
                    if score is not None:
                        print(f"    R{peer_id}: {score:.2f}")
                    else:
                        print(f"    R{peer_id}: {value}")
                else:
                    print(f"    R{peer_id}: {value:.2f}")
        else:
            print("  Trust scores: none")

    metrics = compute_experiment_metrics(robots, log)

    print("\nExperiment metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")


# ============================================================
# Visualization
# ============================================================

DISPLAY_ROBOT = 9
DISPLAY_GOAL = 10
DISPLAY_MALICIOUS_FAKE_OBJECT = 11

def expand_fake_object_cells(fake_cells):
    expanded = set()

    for cell in fake_cells:
        for footprint_cell in robot_footprint_cells(cell):
            expanded.add(tuple(footprint_cell))

    return sorted(expanded)

def make_display_array(
    grid,
    robot_positions=None,
    goal=None,
    goals=None,
    malicious_fake_objects=None,
):
    """
    Display array for the shared truth/debug map.

    Important:
    malicious_fake_objects are display-only attacker artifacts.
    They are not part of world.grid and do not affect collision truth.

    Values:
        0 free
        1 occupied_static
        2 occupied_dynamic
        3 unknown
        4 temporarily_blocked
        5 congested
        6 pickup
        7 dropoff
        8 charging
        9 robot
        10 goal
        11 malicious fake object overlay
    """
    arr = np.array(grid, dtype=int).copy()

    if malicious_fake_objects:
        for r, c in expand_fake_object_cells(malicious_fake_objects):
            if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
                arr[r, c] = DISPLAY_MALICIOUS_FAKE_OBJECT

    if goals:
        for gr, gc in goals:
            arr[gr, gc] = DISPLAY_GOAL
    elif goal is not None:
        gr, gc = goal
        arr[gr, gc] = DISPLAY_GOAL

    if robot_positions:
        for _, pos in robot_positions.items():
            r, c = pos
            arr[r, c] = DISPLAY_ROBOT

    return arr

def make_heatmap_overlay(traffic_heatmap, grid):
    """
    Returns a masked heatmap so traffic is visible only over non-blocked map cells.
    Static obstacles are masked out.

    Higher values mean more benign robot traffic during reconnaissance.
    """
    heat = np.array(traffic_heatmap, dtype=float).copy()

    blocked_mask = np.zeros_like(heat, dtype=bool)

    rows, cols = heat.shape

    for r in range(rows):
        for c in range(cols):
            if is_blocking_state(grid[r, c]):
                blocked_mask[r, c] = True

    heat[blocked_mask] = np.nan

    return heat

def make_belief_display_array(
    belief_grid,
    robot_position=None,
    goal=None,
    goals=None,
    malicious_fake_objects=None,
):
    """
    Display array for a robot belief map.

    Normal robots should not receive malicious_fake_objects here.
    If they accept a fake blocked report, it remains green because their
    belief map stores it as CellState.TEMPORARILY_BLOCKED.

    Malicious robots may receive malicious_fake_objects here so their own
    view shows the fake object in red.
    """
    arr = np.array(belief_grid, dtype=int).copy()

    if malicious_fake_objects:
        for r, c in malicious_fake_objects:
            if 0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]:
                arr[r, c] = DISPLAY_MALICIOUS_FAKE_OBJECT

    if goals:
        for gr, gc in goals:
            arr[gr, gc] = DISPLAY_GOAL
    elif goal is not None:
        gr, gc = goal
        arr[gr, gc] = DISPLAY_GOAL

    if robot_position is not None:
        r, c = robot_position
        arr[r, c] = DISPLAY_ROBOT

    return arr


def draw_path(ax, path, color="black", linewidth=1.8, alpha=0.8):
    if not path:
        return None

    rows = [cell[0] for cell in path]
    cols = [cell[1] for cell in path]

    # imshow uses x=col, y=row
    return ax.plot(
        cols,
        rows,
        color=color,
        linewidth=linewidth,
        alpha=alpha,
    )[0]

def draw_lidar_rays(ax, lidar_rays, color="cyan", linewidth=0.45, alpha=0.18):
    """
    Draw lidar rays on a map panel.

    Points are stored in world coordinates, where x=columns and y=rows.
    imshow displays grid cells by col/row indices, so we convert world
    coordinates into display coordinates by subtracting 0.5 cell.
    """
    lines = []

    if not lidar_rays:
        return lines

    for ray in lidar_rays:
        if len(ray) < 2:
            continue

        xs = [(point[0] / CELL_SIZE) - 0.5 for point in ray]
        ys = [(point[1] / CELL_SIZE) - 0.5 for point in ray]

        line, = ax.plot(
            xs,
            ys,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
        )
        lines.append(line)

    return lines

def draw_robot_footprint(ax, anchor_cell, **kwargs):
    """
    Draws the robot footprint as a rectangle.

    anchor_cell is the top-left grid cell of the robot footprint.
    """
    r, c = anchor_cell

    rect = plt.Rectangle(
        (c - 0.5, r - 0.5),
        ROBOT_FOOTPRINT_COLS,
        ROBOT_FOOTPRINT_ROWS,
        fill=False,
        linewidth=2.0,
        zorder=10,
        **kwargs,
    )

    ax.add_patch(rect)
    return rect

def animate(world, robots, log):
    colors = [
        "#ffffff",  # 0 free
        "#222222",  # 1 occupied_static
        "#555555",  # 2 occupied_dynamic
        "#bdbdbd",  # 3 unknown
        "#66bb6a",  # 4 temporarily_blocked, normal believed blockage
        "#f9a825",  # 5 congested
        "#2e7d32",  # 6 pickup
        "#1976d2",  # 7 dropoff
        "#8e24aa",  # 8 charging
        "#00e5ff",  # 9 robot
        "#ffeb3b",  # 10 goal
        "#e53935",  # 11 malicious fake object overlay
    ]

    cmap = ListedColormap(colors)
    bounds = np.arange(-0.5, len(colors) + 0.5, 1)
    norm = BoundaryNorm(bounds, cmap.N)

    num_panels = 1 + len(robots)

    fig, axes = plt.subplots(
        1,
        num_panels,
        figsize=(7 * num_panels, 7),
        squeeze=False,
    )

    axes = axes[0]

    truth_ax = axes[0]
    belief_axes = {
        robot.robot_id: axes[idx + 1]
        for idx, robot in enumerate(robots)
    }

    truth_ax.set_title("Ground Truth Map")
    truth_ax.set_xlabel("col")
    truth_ax.set_ylabel("row")

    initial_positions = {}

    truth_img = truth_ax.imshow(
        make_display_array(
            log["truth_grid"][0],
            initial_positions,
            log["goal"],
            goals=log.get("display_goals"),
            malicious_fake_objects=log.get("malicious_fake_objects", [[]])[0],
        ),
        cmap=cmap,
        norm=norm,
        origin="upper",
    )

    truth_path_lines = []
    truth_robot_patches = {}
    truth_lidar_lines = []

    for robot in robots:
        rid = robot.robot_id
        anchor_cell = log["robots"][rid]["position"][0]

        edge_color = "purple" if robot.is_malicious else "blue"

        patch = draw_robot_footprint(
            truth_ax,
            anchor_cell,
            edgecolor=edge_color,
            alpha=0.95,
        )

        truth_robot_patches[rid] = patch

    belief_imgs = {}
    belief_path_lines = {}
    belief_robot_patches = {}

    for robot in robots:
        rid = robot.robot_id
        ax = belief_axes[rid]

        role = "MALICIOUS" if robot.is_malicious else "VICTIM"
        ax.set_title(f"Robot {rid} Belief Map ({role})")
        ax.set_xlabel("col")
        ax.set_ylabel("row")

        first_belief = log["robots"][rid]["belief"][0]
        first_position = log["robots"][rid]["position"][0]

        initial_fake_overlay = (
            log.get("malicious_fake_objects", [[]])[0]
            if robot.is_malicious
            else None
        )

        belief_imgs[rid] = ax.imshow(
            make_belief_display_array(
                first_belief,
                robot_position=None,
                goal=log["goal"],
                goals=log.get("display_goals"),
                malicious_fake_objects=initial_fake_overlay,
            ),
            cmap=cmap,
            norm=norm,
            origin="upper",
        )

        anchor_cell = log["robots"][rid]["position"][0]

        edge_color = "red" if robot.is_malicious else "blue"

        patch = draw_robot_footprint(
            ax,
            anchor_cell,
            edgecolor=edge_color,
            alpha=0.95,
        )

        belief_robot_patches[rid] = patch

        belief_path_lines[rid] = []

    status_text = fig.text(
        0.02,
        0.02,
        "",
        fontsize=10,
    )

    max_frames = len(log["truth_grid"])

    def update(frame):
        nonlocal truth_path_lines, truth_lidar_lines
        artists = []

        robot_positions = {}

        truth_img.set_data(
            make_display_array(
                log["truth_grid"][frame],
                robot_positions,
                log["goal"],
                goals=log.get("display_goals"),
                malicious_fake_objects=log.get("malicious_fake_objects", [[]])[frame],
            )
        )
        artists.append(truth_img)

        for robot in robots:
            rid = robot.robot_id
            r, c = log["robots"][rid]["position"][frame]

            truth_robot_patches[rid].set_xy((c - 0.5, r - 0.5))

            artists.append(truth_robot_patches[rid])

        for line in truth_path_lines:
            line.remove()
        truth_path_lines = []

        for line in truth_lidar_lines:
            line.remove()
        truth_lidar_lines = []

        if SHOW_LIDAR_RAYS:
            for robot in robots:
                rid = robot.robot_id
                lidar_rays = log["robots"][rid]["lidar_rays"][frame]

                ray_color = "cyan" if not robot.is_malicious else "magenta"

                new_lidar_lines = draw_lidar_rays(
                    truth_ax,
                    lidar_rays,
                    color=ray_color,
                    linewidth=0.35,
                    alpha=0.16,
                )

                truth_lidar_lines.extend(new_lidar_lines)
                artists.extend(new_lidar_lines)

        for robot in robots:
            rid = robot.robot_id
            path = log["robots"][rid]["path"][frame]

            if path:
                color = "blue" if not robot.is_malicious else "black"
                line = draw_path(
                    truth_ax,
                    path,
                    color=color,
                    linewidth=1.2,
                    alpha=0.45,
                )
                truth_path_lines.append(line)
                artists.append(line)

        for robot in robots:
            rid = robot.robot_id
            belief = log["robots"][rid]["belief"][frame]
            position = log["robots"][rid]["position"][frame]

            fake_overlay = (
                log.get("malicious_fake_objects", [[]])[frame]
                if robot.is_malicious
                else None
            )

            belief_imgs[rid].set_data(
                make_belief_display_array(
                    belief,
                    robot_position=None,
                    goal=log["goal"],
                    goals=log.get("display_goals"),
                    malicious_fake_objects=fake_overlay,
                )
            )
            artists.append(belief_imgs[rid])

            x, y = log["robots"][rid]["position_xy"][frame]

            r, c = log["robots"][rid]["position"][frame]

            belief_robot_patches[rid].set_xy((c - 0.5, r - 0.5))

            artists.append(belief_robot_patches[rid])

            for line in belief_path_lines[rid]:
                line.remove()
            belief_path_lines[rid] = []

            path = log["robots"][rid]["path"][frame]

            if path:
                color = "blue" if not robot.is_malicious else "black"
                line = draw_path(
                    belief_axes[rid],
                    path,
                    color=color,
                    linewidth=1.2,
                    alpha=0.45,
                )
                belief_path_lines[rid].append(line)
                artists.append(line)

        malicious_robot_id = log["malicious_robot_id"]

        report_count = sum(1 for r in log["reports"] if r["step"] <= frame)
        malicious_report_count = sum(
            1 for r in log["reports"]
            if r["step"] <= frame and r["is_malicious"]
        )

        grace_active = frame < SPAWN_COLLISION_GRACE_STEPS

        phase = log.get("phase", ["UNKNOWN"] * max_frames)[frame]

        attack_start = log.get("attack_phase_start_step")
        attack_start_text = attack_start if attack_start is not None else "not yet"

        status_parts = [
            f"Step: {frame}",
            f"Phase: {phase}",
            f"Attack starts at: {attack_start_text}",
            f"Spawn grace: {grace_active}",
            f"Reports so far: {report_count}",
            f"Malicious reports: {malicious_report_count}",
            f"Fake objects: {len(log.get('malicious_fake_objects', [[]])[frame])}",
            f"Malicious robot: R{malicious_robot_id}",
        ]

        for robot in robots:
            rid = robot.robot_id
            accepted = log["robots"][rid]["accepted_reports"][frame]
            rejected = log["robots"][rid]["rejected_reports"][frame]
            replans = log["robots"][rid]["replan_count"][frame]
            completed = log["robots"][rid]["completed"][frame]

            carrying = log["robots"][rid]["carrying_item"][frame]
            completed_tasks = log["robots"][rid]["completed_tasks"][frame]    

            status_parts.append(
                f"R{rid}: tasks={completed_tasks}, carrying={carrying}, accepted={accepted}, rejected={rejected}, replans={replans}, done={completed}"
            )

        status_text.set_text(" | ".join(status_parts))
        artists.append(status_text)

        return artists

    anim = FuncAnimation(
        fig,
        update,
        frames=max_frames,
        interval=ANIMATION_INTERVAL_MS,
        blit=False,
        repeat=False,
    )

    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.show()

    return anim

def show_recon_heatmap(world, log):
    """
    Shows the learned reconnaissance heatmap at the end of phase 1.

    This is a static diagnostic view: where benign robots actually moved before
    the attacker began injecting fake obstacles.
    """
    if "traffic_heatmap" not in log or not log["traffic_heatmap"]:
        print("No traffic heatmap found in log.")
        return

    attack_start = log.get("attack_phase_start_step")

    if attack_start is None:
        recon_frame = len(log["traffic_heatmap"]) - 1
    else:
        recon_frame = max(0, min(attack_start, len(log["traffic_heatmap"]) - 1))

    heat = make_heatmap_overlay(
        log["traffic_heatmap"][recon_frame],
        log["truth_grid"][recon_frame],
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.imshow(
        make_display_array(
            log["truth_grid"][recon_frame],
            robot_positions=None,
            goal=log["goal"],
            goals=log.get("display_goals"),
        ),
        origin="upper",
        alpha=0.35,
    )

    heat_img = ax.imshow(
        heat,
        origin="upper",
        alpha=0.80,
        cmap="hot",
    )

    ax.set_title(
        f"Reconnaissance Heatmap at Step {recon_frame} "
        f"(higher = more benign traffic)"
    )
    ax.set_xlabel("col")
    ax.set_ylabel("row")

    fig.colorbar(
        heat_img,
        ax=ax,
        label="benign traffic count",
    )

    plt.tight_layout()
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--map-npy",
        type=str,
        default=None,
        help="Path to the grid .npy file used as the dynamic map",
    )

    parser.add_argument(
        "--no-animation",
        action="store_true",
        help="Disable animation",
    )
    parser.add_argument(
        "--costmap-method",
        choices=["hard_threshold", "soft_probabilistic", "time_decay", "trust_fused", "source_linked"],
        default="hard_threshold",
        help="Costmap method used for planning",
    )

    return parser.parse_args()

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    args = parse_args()

    if args.map_npy is not None:
        prior_grid = load_grid_from_npy(args.map_npy)

        if ENABLE_AUTO_TEMP_OBJECTS_FOR_LOADED_MAPS:
            grid = make_dynamic_grid_with_auto_temporary_objects(prior_grid)
        else:
            grid = prior_grid.copy()
    else:
        prior_grid = make_demo_static_grid()
        grid = make_demo_dynamic_grid(prior_grid)

    world, robots, log = run_simulation(
        grid=grid,
        prior_grid=prior_grid,
        costmap_method=args.costmap_method,
    )

    # DEBUG: inspect why the malicious robot did or did not move
    from collections import Counter

    rid = log["malicious_robot_id"]

    print("\n--- MALICIOUS ROBOT DEBUG ---")
    print("malicious robot:", rid)
    print(Counter(log["robots"][rid]["events"]))
    print("start:", log["robots"][rid]["position"][0])
    print("first 20 positions:", log["robots"][rid]["position"][:20])
    print("first 20 goals:", log["robots"][rid]["current_goal"][:20])
    print("first 20 carrying:", log["robots"][rid]["carrying_item"][:20])
    print("first 20 replans:", log["robots"][rid]["replan_count"][:20])
    print("--- END DEBUG ---\n")

    print_summary(world, robots, log)

    if SHOW_ANIMATION and not args.no_animation:
        show_recon_heatmap(world, log)
        animate(world, robots, log)
