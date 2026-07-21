"""A timestamp-bound adapter for planners."""


class PlanningCostView:
    def __init__(self, costmap, now=0):
        self.costmap, self.now = costmap, int(now)

    def in_bounds(self, cell):
        return self.costmap.in_bounds(cell)

    def traversal_cost(self, cell):
        return self.costmap.traversal_cost(cell, self.now)

    def is_blocked_for_planning(self, cell):
        return self.costmap.is_blocked_for_planning(cell, self.now)
