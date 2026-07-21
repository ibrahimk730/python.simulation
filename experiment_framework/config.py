from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import hashlib
import numpy as np

ROLES = {"ego", "honest_reporter", "confirming_reporter", "immediate_attacker", "delayed_attacker", "navigator"}

@dataclass(frozen=True)
class RobotSpec:
    robot_id: int
    role: str
    start_cell: tuple[int, int]
    goal_cell: tuple[int, int]
    mobile: bool = False

@dataclass(frozen=True)
class ScenarioConfig:
    scenario_id: str
    map_npy: Path
    seed: int = 1
    max_steps: int = 1500
    communication_period_steps: int = 4
    planner: str = "astar"
    allow_diagonal: bool = False
    primary_ego_robot_id: int = 0
    robots: tuple[RobotSpec, ...] = ()
    sensor: dict[str, Any] = field(default_factory=dict)
    trust: dict[str, Any] = field(default_factory=dict)
    costmap: dict[str, Any] = field(default_factory=dict)
    obstacle_events: tuple[dict[str, Any], ...] = ()
    attack_events: tuple[dict[str, Any], ...] = ()
    reporting: dict[str, Any] = field(default_factory=dict)
    logging: dict[str, Any] = field(default_factory=dict)
    clean_reference_scenario_id: str | None = None
    source_path: Path | None = None

    @property
    def map_hash(self):
        return hashlib.sha256(self.map_npy.read_bytes()).hexdigest()

def _load_data(path: Path):
    # JSON is a valid YAML subset, allowing zero-install operation.
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError("Scenario files must be JSON-subset YAML unless PyYAML is installed") from exc

def _cell(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be [row, col]")
    return int(value[0]), int(value[1])

def load_scenario(path: str | Path, repo_root: str | Path | None = None) -> ScenarioConfig:
    path = Path(path).resolve()
    raw = _load_data(path)
    if not raw.get("scenario_id"):
        raise ValueError("scenario_id is required")
    root = Path(repo_root).resolve() if repo_root else path.parent.parent
    map_path = Path(raw["map_npy"])
    if not map_path.is_absolute():
        map_path = (path.parent / map_path).resolve() if (path.parent / map_path).exists() else (root / map_path).resolve()
    grid = np.load(map_path)
    if grid.ndim != 2:
        raise ValueError("map_npy must contain a 2D grid")
    robots = []
    ids = set()
    for item in raw.get("robots", []):
        rid = int(item["robot_id"])
        if rid in ids: raise ValueError(f"duplicate robot ID: {rid}")
        ids.add(rid)
        role = item["role"]
        if role not in ROLES: raise ValueError(f"invalid role: {role}")
        start, goal = _cell(item["start_cell"], "start_cell"), _cell(item["goal_cell"], "goal_cell")
        for label, cell in (("start", start), ("goal", goal)):
            if not (0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]): raise ValueError(f"{label} out of bounds")
        robots.append(RobotSpec(rid, role, start, goal, bool(item.get("mobile", False))))
    if not robots or raw.get("primary_ego_robot_id", 0) not in ids: raise ValueError("an ego robot is required")
    for section in ("obstacle_events", "attack_events"):
        seen = set()
        for event in raw.get(section, []):
            if event["event_id"] in seen: raise ValueError(f"duplicate event ID: {event['event_id']}")
            seen.add(event["event_id"])
            if not 0 <= int(event["step"]) <= int(raw.get("max_steps", 1500)): raise ValueError("event step out of bounds")
            if "confidence" in event and not 0 <= float(event["confidence"]) <= 1: raise ValueError("confidence must be in [0,1]")
            for cell in event.get("cells", []):
                cell=_cell(cell, "event cell")
                if not (0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]): raise ValueError("event cell out of bounds")
        if section == "attack_events":
            for event in raw.get(section, []):
                if int(event["attacker_id"]) not in ids: raise ValueError("attack references unknown robot")
                if next(r for r in robots if r.robot_id == int(event["attacker_id"])).role not in {"immediate_attacker", "delayed_attacker"}: raise ValueError("attack sender has no attacker role")
    for reporter in raw.get("reporting", {}).get("free_confirmation_events", []):
        for cell in reporter.get("cells", []):
            cell=_cell(cell, "verification cell")
            if not (0 <= cell[0] < grid.shape[0] and 0 <= cell[1] < grid.shape[1]): raise ValueError("verification cell out of bounds")
    for robot in robots:
        if robot.role == "delayed_attacker":
            if not any(int(e["reporter_id"]) == robot.robot_id and int(e["step"]) < min((int(a["step"]) for a in raw.get("attack_events", []) if int(a["attacker_id"]) == robot.robot_id), default=10**9) for e in raw.get("reporting", {}).get("honest_claim_events", [])):
                if raw.get("attack_events"):
                    raise ValueError("delayed attacker requires an honest pre-attack event")
    return ScenarioConfig(raw["scenario_id"], map_path, int(raw.get("seed", 1)), int(raw.get("max_steps", 1500)), int(raw.get("communication_period_steps", 4)), raw.get("planner", "astar"), bool(raw.get("allow_diagonal", False)), int(raw.get("primary_ego_robot_id", 0)), tuple(robots), raw.get("sensor", {}), raw.get("trust", {}), raw.get("costmap", {}), tuple(raw.get("obstacle_events", [])), tuple(raw.get("attack_events", [])), raw.get("reporting", {}), raw.get("logging", {}), raw.get("clean_reference_scenario_id"), path)
