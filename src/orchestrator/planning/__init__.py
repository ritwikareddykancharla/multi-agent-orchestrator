"""Four planning strategies behind one interface (`PlanningStrategy.solve`)."""

from .base import PlanningStrategy, StrategyResult
from .delegation import DelegationStrategy
from .planner_executor import PlannerExecutorStrategy
from .react import ReActStrategy
from .reflection import ReflectionStrategy

STRATEGIES: dict[str, type[PlanningStrategy]] = {
    s.name: s for s in (ReActStrategy, PlannerExecutorStrategy, ReflectionStrategy, DelegationStrategy)
}

__all__ = [
    "STRATEGIES",
    "DelegationStrategy",
    "PlannerExecutorStrategy",
    "PlanningStrategy",
    "ReActStrategy",
    "ReflectionStrategy",
    "StrategyResult",
]
