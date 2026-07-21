# Costmap/trust core integration

The new public integration points are:

- `trust_costmap_core.make_costmap_method(name, initial_grid, config)`
- `trust_costmap_core.CostmapConfig`
- `trust_costmap_core.TrustConfig`
- `trust_costmap_core.OccupancyClaim`
- `GridRobot(..., costmap_method="hard_threshold", costmap_config=None)`

`hard_threshold` remains the default compatibility path. Selecting another
method on `GridRobot` stores peer claims in the selected costmap, updates it
from direct observations, and binds planning queries to the current timestamp
through `PlanningCostView`. `source_linked` retains claims by sender and reads
current trust during each occupancy/cost query, so trust changes revise route
costs without a new report. `diagnostics(now)` exposes the method name, claim
count, planning revision, and per-sender retained-claim counts.
