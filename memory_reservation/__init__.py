"""Reservation broker and query recovery planner for hash joins.

This package is a simulation/decision component.  It plans memory accounting,
spilling and cancellation actions; it does not execute SQL or actual joins.
The concurrent acceptance validator lives in ``memory_reservation.acceptance``.
"""

from .broker import ReservationBroker
from .models import (
    ActionType,
    BudgetExceededError,
    CancellationEvent,
    Decision,
    DuplicateReservation,
    Grant,
    GrantState,
    InvalidReservationError,
    KeyStatistics,
    MemoryBudget,
    MemorySample,
    OperatorKind,
    OperatorSpec,
    RecoveryAction,
    RecoveryPlan,
    RecoveryPolicy,
    ReservationRequest,
    ReservationResult,
    ReservationStatus,
    SafeBudget,
    SpillQuery,
    WorkerState,
    to_jsonable,
)
from .recoverer import QueryRecoverer, build_recovery_plan, estimate_hash_memory

__version__ = "1.0.0"

__all__ = [
    "ActionType",
    "BudgetExceededError",
    "CancellationEvent",
    "Decision",
    "DuplicateReservation",
    "Grant",
    "GrantState",
    "InvalidReservationError",
    "KeyStatistics",
    "MemoryBudget",
    "MemorySample",
    "OperatorKind",
    "OperatorSpec",
    "QueryRecoverer",
    "RecoveryAction",
    "RecoveryPlan",
    "RecoveryPolicy",
    "ReservationBroker",
    "ReservationRequest",
    "ReservationResult",
    "ReservationStatus",
    "SafeBudget",
    "SpillQuery",
    "WorkerState",
    "build_recovery_plan",
    "estimate_hash_memory",
    "recover_query",
    "to_jsonable",
]


def recover_query(*args, **kwargs):
    """Create a default broker and run/apply one recovery plan."""

    budget = kwargs.pop("budget", None)
    broker = ReservationBroker(budget if budget is not None else 512 * 1024 * 1024)
    recoverer = QueryRecoverer(broker=broker, policy=kwargs.pop("policy", None))
    return recoverer.recover(*args, **kwargs)
