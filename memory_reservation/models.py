"""Domain models and input coercion for memory reservation recovery.

The module is a decision/accounting model for optimizer-selected hash joins.
It never connects to a database or executes a semi-join/anti-join.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union


class ReservationError(Exception):
    """Base class for reservation accounting errors."""


class BudgetExceededError(ReservationError):
    """Raised when a reservation or adjustment does not fit the budget."""


class InvalidReservationError(ReservationError):
    """Raised when a reservation request is invalid."""


class OperatorKind(str, Enum):
    """Supported hash-join operator families."""

    SEMI_JOIN = "semi_join"
    ANTI_JOIN = "anti_join"
    HASH_SEMI_JOIN = "hash_semi_join"
    HASH_ANTI_JOIN = "hash_anti_join"


_OPERATOR_ALIASES = {
    "semi": OperatorKind.SEMI_JOIN,
    "semijoin": OperatorKind.SEMI_JOIN,
    "semi-join": OperatorKind.SEMI_JOIN,
    "hashsemi": OperatorKind.HASH_SEMI_JOIN,
    "hash_semi": OperatorKind.HASH_SEMI_JOIN,
    "hash-semi": OperatorKind.HASH_SEMI_JOIN,
    "hash_semi_join": OperatorKind.HASH_SEMI_JOIN,
    "anti": OperatorKind.ANTI_JOIN,
    "antijoin": OperatorKind.ANTI_JOIN,
    "anti-join": OperatorKind.ANTI_JOIN,
    "hashanti": OperatorKind.HASH_ANTI_JOIN,
    "hash_anti": OperatorKind.HASH_ANTI_JOIN,
    "hash-anti": OperatorKind.HASH_ANTI_JOIN,
    "hash_anti_join": OperatorKind.HASH_ANTI_JOIN,
}


class Decision(str, Enum):
    """Top-level recovery decision."""

    CANCEL = "cancel"
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    SPILL = "spill"
    HOLD = "hold"


class ActionType(str, Enum):
    """Individual idempotent recovery action."""

    GRANT = "grant"
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    SPILL = "spill"
    CANCEL_QUERY = "cancel_query"
    RELEASE_DUPLICATE = "release_duplicate"
    RELEASE_RESERVATION = "release_reservation"
    HOLD = "hold"


class ReservationStatus(str, Enum):
    """Result status from the reservation broker."""

    CREATED = "created"
    IDEMPOTENT_REPLAY = "idempotent_replay"
    REACTIVATED = "reactivated"
    DENIED_BUDGET = "denied_budget"


class GrantState(str, Enum):
    """Lifecycle state of one reservation grant."""

    ACTIVE = "active"
    RELEASED = "released"
    CANCELLED = "cancelled"


def non_negative_int(value: Any, name: str) -> int:
    """Convert a byte/count value to a validated non-negative integer."""

    if isinstance(value, bool):
        raise InvalidReservationError("%s must be an integer, not bool" % name)
    if isinstance(value, int):
        result = value
    elif isinstance(value, float) and value.is_integer():
        result = int(value)
    elif isinstance(value, str):
        try:
            result = int(value.strip())
        except ValueError as exc:
            raise InvalidReservationError("%s is not an integer: %r" % (name, value)) from exc
    else:
        raise InvalidReservationError("%s must be an integer" % name)
    if result < 0:
        raise InvalidReservationError("%s must be non-negative" % name)
    return result


def normalize_operator_kind(value: Any) -> OperatorKind:
    """Normalize common optimizer naming variants to an operator kind."""

    if isinstance(value, OperatorKind):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
        if normalized in _OPERATOR_ALIASES:
            return _OPERATOR_ALIASES[normalized]
        for kind in OperatorKind:
            if normalized == kind.value:
                return kind
    raise InvalidReservationError("unsupported join operator kind: %r" % (value,))


def _mapping_value(data: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return default


def _object_value(value: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(value, name):
            candidate = getattr(value, name)
            if candidate is not None:
                return candidate
    return default


@dataclass
class OperatorSpec:
    """Static hash-operator description used by the capacity model."""

    operator_id: str
    kind: Union[OperatorKind, str] = OperatorKind.HASH_SEMI_JOIN
    query_id: Optional[str] = None
    build_side_rows: int = 0
    probe_side_rows: int = 0
    key_size_bytes: int = 8
    hash_entry_overhead_bytes: int = 32
    payload_bytes_per_key: int = 0
    duplicate_chain_bytes: int = 16

    def __post_init__(self) -> None:
        if not self.operator_id or not isinstance(self.operator_id, str):
            raise InvalidReservationError("operator_id is required")
        self.kind = normalize_operator_kind(self.kind)
        self.build_side_rows = non_negative_int(self.build_side_rows, "build_side_rows")
        self.probe_side_rows = non_negative_int(self.probe_side_rows, "probe_side_rows")
        self.key_size_bytes = non_negative_int(self.key_size_bytes, "key_size_bytes")
        self.hash_entry_overhead_bytes = non_negative_int(
            self.hash_entry_overhead_bytes, "hash_entry_overhead_bytes"
        )
        self.payload_bytes_per_key = non_negative_int(
            self.payload_bytes_per_key, "payload_bytes_per_key"
        )
        self.duplicate_chain_bytes = non_negative_int(
            self.duplicate_chain_bytes, "duplicate_chain_bytes"
        )

    @property
    def is_semi_join(self) -> bool:
        return self.kind in (OperatorKind.SEMI_JOIN, OperatorKind.HASH_SEMI_JOIN)

    @property
    def is_anti_join(self) -> bool:
        return self.kind in (OperatorKind.ANTI_JOIN, OperatorKind.HASH_ANTI_JOIN)

    @property
    def hash_entry_bytes(self) -> int:
        return (
            self.key_size_bytes
            + self.hash_entry_overhead_bytes
            + self.payload_bytes_per_key
        )


@dataclass
class KeyStatistics:
    """Optimizer estimate plus observed key-cardinality/skew statistics."""

    estimated_distinct_keys: int = 0
    estimated_duplicate_keys: int = 0
    query_id: Optional[str] = None
    actual_distinct_keys: Optional[int] = None
    actual_duplicate_keys: Optional[int] = None
    max_key_frequency: Optional[int] = None
    estimated_max_key_frequency: Optional[int] = None

    def __post_init__(self) -> None:
        self.estimated_distinct_keys = non_negative_int(
            self.estimated_distinct_keys, "estimated_distinct_keys"
        )
        self.estimated_duplicate_keys = non_negative_int(
            self.estimated_duplicate_keys, "estimated_duplicate_keys"
        )
        if self.actual_distinct_keys is not None:
            self.actual_distinct_keys = non_negative_int(
                self.actual_distinct_keys, "actual_distinct_keys"
            )
        if self.actual_duplicate_keys is not None:
            self.actual_duplicate_keys = non_negative_int(
                self.actual_duplicate_keys, "actual_duplicate_keys"
            )
        if self.max_key_frequency is not None:
            self.max_key_frequency = non_negative_int(
                self.max_key_frequency, "max_key_frequency"
            )
        if self.estimated_max_key_frequency is not None:
            self.estimated_max_key_frequency = non_negative_int(
                self.estimated_max_key_frequency, "estimated_max_key_frequency"
            )

    @property
    def distinct_keys(self) -> int:
        if self.actual_distinct_keys is not None:
            return self.actual_distinct_keys
        return self.estimated_distinct_keys

    @property
    def duplicate_keys(self) -> int:
        if self.actual_duplicate_keys is not None:
            return self.actual_duplicate_keys
        return self.estimated_duplicate_keys

    @property
    def duplicate_growth_ratio(self) -> float:
        actual = self.duplicate_keys
        estimated = self.estimated_duplicate_keys
        if estimated <= 0:
            return float("inf") if actual > 0 else 1.0
        return actual / float(estimated)

    @property
    def max_frequency_growth_ratio(self) -> Optional[float]:
        if self.max_key_frequency is None:
            return None
        estimated = self.estimated_max_key_frequency or 0
        if estimated <= 0:
            return float("inf") if self.max_key_frequency > 0 else 1.0
        return self.max_key_frequency / float(estimated)


@dataclass(frozen=True)
class MemorySample:
    """Observed resident/accounted hash memory for a query or worker."""

    bytes: int
    measured_at: Optional[float] = None
    source: str = "actual_memory"

    def __post_init__(self) -> None:
        object.__setattr__(self, "bytes", non_negative_int(self.bytes, "memory bytes"))


@dataclass(frozen=True)
class CancellationEvent:
    """Normalized cancellation signal.

    A real ``threading.Event`` may also be passed to coercion helpers.
    """

    cancelled: bool = False
    event_id: Optional[str] = None
    reason: str = ""
    generation: int = 0


@dataclass
class MemoryBudget:
    """Global memory ceiling and current broker-accounted usage."""

    total_bytes: int
    reserved_bytes: int = 0
    query_limit_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        self.total_bytes = non_negative_int(self.total_bytes, "total_bytes")
        self.reserved_bytes = non_negative_int(self.reserved_bytes, "reserved_bytes")
        if self.query_limit_bytes is not None:
            self.query_limit_bytes = non_negative_int(
                self.query_limit_bytes, "query_limit_bytes"
            )
        if self.reserved_bytes > self.total_bytes:
            raise InvalidReservationError("reserved_bytes cannot exceed total_bytes")

    @property
    def available_bytes(self) -> int:
        return self.total_bytes - self.reserved_bytes

    def reserve(self, bytes_to_reserve: int) -> None:
        amount = non_negative_int(bytes_to_reserve, "reservation bytes")
        if self.reserved_bytes + amount > self.total_bytes:
            raise BudgetExceededError(
                "budget exceeded: reserved=%d requested=%d total=%d"
                % (self.reserved_bytes, amount, self.total_bytes)
            )
        self.reserved_bytes += amount

    def release(self, bytes_to_release: int) -> None:
        amount = non_negative_int(bytes_to_release, "release bytes")
        self.reserved_bytes = max(0, self.reserved_bytes - amount)


@dataclass
class Grant:
    """One active or historical reservation grant."""

    grant_id: str
    query_id: str
    operator_id: str
    granted_bytes: int
    state: Union[GrantState, str] = GrantState.ACTIVE
    worker_id: Optional[str] = None
    idempotency_key: Optional[str] = None
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.grant_id or not self.query_id or not self.operator_id:
            raise InvalidReservationError("grant identity fields are required")
        self.granted_bytes = non_negative_int(self.granted_bytes, "granted_bytes")
        self.state = GrantState(self.state)

    @property
    def active(self) -> bool:
        return self.state == GrantState.ACTIVE


@dataclass
class ReservationRequest:
    """A broker reservation request with a stable retry identity."""

    query_id: str
    operator_id: str
    worker_id: str
    requested_bytes: int
    idempotency_key: Optional[str] = None
    attempt: int = 1
    request_id: Optional[str] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.query_id or not self.operator_id or not self.worker_id:
            raise InvalidReservationError("reservation identity fields are required")
        self.requested_bytes = non_negative_int(self.requested_bytes, "requested_bytes")
        self.attempt = non_negative_int(self.attempt, "attempt")

    def stable_idempotency_key(self) -> str:
        if self.idempotency_key:
            return self.idempotency_key
        return "\x1f".join((self.query_id, self.operator_id, self.worker_id))


@dataclass
class WorkerState:
    """Reported state of one parallel hash-worker or retry attempt."""

    worker_id: str
    query_id: str
    operator_id: str
    reserved_bytes: int = 0
    actual_bytes: int = 0
    attempt: int = 1
    status: str = "running"
    reservation_key: Optional[str] = None
    idempotency_key: Optional[str] = None
    grant_id: Optional[str] = None
    updated_at: Optional[float] = None
    metadata: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.worker_id or not self.query_id or not self.operator_id:
            raise InvalidReservationError("worker identity fields are required")
        self.reserved_bytes = non_negative_int(self.reserved_bytes, "reserved_bytes")
        self.actual_bytes = non_negative_int(self.actual_bytes, "actual_bytes")
        self.attempt = non_negative_int(self.attempt, "attempt")

    def stable_key(self) -> str:
        if self.idempotency_key:
            return self.idempotency_key
        if self.reservation_key:
            return self.reservation_key
        return "\x1f".join((self.query_id, self.operator_id, self.worker_id))

    @property
    def is_retry(self) -> bool:
        return self.attempt > 1 or self.status.strip().lower() in {
            "retry",
            "retrying",
            "failed",
        }


@dataclass
class ReservationResult:
    """Result of a broker reservation call."""

    grant: Optional[Grant]
    status: ReservationStatus
    available_bytes: int
    query_reserved_bytes: int
    message: str = ""

    @property
    def accepted(self) -> bool:
        return self.grant is not None and self.status != ReservationStatus.DENIED_BUDGET


@dataclass
class RecoveryPolicy:
    """Tunable thresholds for scale, spill, skew and partition decisions."""

    safety_headroom_percent: int = 10
    scale_up_growth_percent: int = 5
    scale_down_usage_percent: float = 0.55
    duplicate_skew_ratio: float = 2.0
    hot_key_frequency: int = 8
    min_scale_delta_bytes: int = 8 * 1024 * 1024
    spill_target_partition_bytes: int = 32 * 1024 * 1024
    max_spill_partitions: int = 4096

    def __post_init__(self) -> None:
        self.safety_headroom_percent = non_negative_int(
            self.safety_headroom_percent, "safety_headroom_percent"
        )
        self.scale_up_growth_percent = non_negative_int(
            self.scale_up_growth_percent, "scale_up_growth_percent"
        )
        self.min_scale_delta_bytes = non_negative_int(
            self.min_scale_delta_bytes, "min_scale_delta_bytes"
        )
        self.spill_target_partition_bytes = non_negative_int(
            self.spill_target_partition_bytes, "spill_target_partition_bytes"
        )
        if self.spill_target_partition_bytes == 0:
            raise InvalidReservationError("spill_target_partition_bytes must be positive")
        if not 0.0 <= self.scale_down_usage_percent <= 1.0:
            raise InvalidReservationError("scale_down_usage_percent must be in [0, 1]")


@dataclass
class SafeBudget:
    """Budget and recommended grant for the recovered query."""

    query_id: str
    total_budget_bytes: int
    global_reserved_before_bytes: int
    other_query_reserved_bytes: int
    duplicate_reclaimable_bytes: int
    effective_current_grant_bytes: int
    available_after_cleanup_bytes: int
    query_safe_limit_bytes: int
    estimated_required_bytes: int
    projected_required_bytes: int
    recommended_grant_bytes: int
    pressure_ratio: float
    skew_detected: bool
    spill_needed: bool


@dataclass
class DuplicateReservation:
    """A repeated worker retry/lease group found during recovery."""

    key: str
    query_id: str
    operator_id: str
    worker_id: str
    occurrences: int
    retained_grant_id: Optional[str]
    duplicate_grant_ids: List[str] = field(default_factory=list)
    duplicate_bytes: int = 0
    reason: str = ""


@dataclass
class SpillQuery:
    """A query/operator that must spill part of its hash state."""

    query_id: str
    operator_id: str
    operator_kind: OperatorKind
    required_bytes: int
    safe_budget_bytes: int
    spill_bytes: int
    spill_partitions: int
    reason: str


@dataclass
class RecoveryAction:
    """One ordered, idempotent recovery action."""

    action: ActionType
    query_id: str
    operator_id: str
    reason: str
    idempotency_key: str
    target_id: Optional[str] = None
    worker_id: Optional[str] = None
    bytes_before: int = 0
    bytes_after: int = 0
    delta_bytes: int = 0
    priority: int = 100
    spill_partitions: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RecoveryPlan:
    """Complete decision, safe budget, spill list and ordered actions."""

    query_id: str
    decision: Decision
    safe_budget: SafeBudget
    actions: List[RecoveryAction] = field(default_factory=list)
    spill_queries: List[SpillQuery] = field(default_factory=list)
    duplicate_reservations: List[DuplicateReservation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    generated_at: float = field(default_factory=time.time)

    def action_types(self) -> List[ActionType]:
        return [action.action for action in self.actions]

    def actions_of_type(self, action_type: ActionType) -> List[RecoveryAction]:
        return [action for action in self.actions if action.action == action_type]


def coerce_operator(value: Any, default_query_id: Optional[str] = None) -> OperatorSpec:
    if isinstance(value, OperatorSpec):
        return value
    if isinstance(value, Mapping):
        operator_id = _mapping_value(value, ("operator_id", "id", "operatorId"))
        if operator_id is None:
            raise InvalidReservationError("operator_id is required")
        return OperatorSpec(
            operator_id=str(operator_id),
            kind=_mapping_value(value, ("kind", "operator_kind", "operatorType", "type"),
                                OperatorKind.HASH_SEMI_JOIN),
            query_id=_mapping_value(value, ("query_id", "queryId"), default_query_id),
            build_side_rows=_mapping_value(value, ("build_side_rows", "buildRows"), 0),
            probe_side_rows=_mapping_value(value, ("probe_side_rows", "probeRows"), 0),
            key_size_bytes=_mapping_value(value, ("key_size_bytes", "keySizeBytes"), 8),
            hash_entry_overhead_bytes=_mapping_value(
                value, ("hash_entry_overhead_bytes", "hashEntryOverheadBytes"), 32
            ),
            payload_bytes_per_key=_mapping_value(
                value, ("payload_bytes_per_key", "payloadBytesPerKey"), 0
            ),
            duplicate_chain_bytes=_mapping_value(
                value, ("duplicate_chain_bytes", "duplicateChainBytes"), 16
            ),
        )
    if value is None:
        raise InvalidReservationError("operator is required")
    operator_id = _object_value(value, ("operator_id", "id"))
    if operator_id is None:
        raise InvalidReservationError("operator_id is required")
    return OperatorSpec(
        operator_id=str(operator_id),
        kind=_object_value(value, ("kind", "operator_kind", "operatorType"),
                           OperatorKind.HASH_SEMI_JOIN),
        query_id=_object_value(value, ("query_id", "queryId"), default_query_id),
        build_side_rows=_object_value(value, ("build_side_rows", "buildRows"), 0),
        probe_side_rows=_object_value(value, ("probe_side_rows", "probeRows"), 0),
        key_size_bytes=_object_value(value, ("key_size_bytes", "keySizeBytes"), 8),
        hash_entry_overhead_bytes=_object_value(
            value, ("hash_entry_overhead_bytes", "hashEntryOverheadBytes"), 32
        ),
        payload_bytes_per_key=_object_value(
            value, ("payload_bytes_per_key", "payloadBytesPerKey"), 0
        ),
        duplicate_chain_bytes=_object_value(
            value, ("duplicate_chain_bytes", "duplicateChainBytes"), 16
        ),
    )


def coerce_key_statistics(value: Any, query_id: Optional[str] = None) -> KeyStatistics:
    if value is None:
        return KeyStatistics(query_id=query_id)
    if isinstance(value, KeyStatistics):
        return value
    if isinstance(value, Mapping):
        return KeyStatistics(
            query_id=_mapping_value(value, ("query_id", "queryId"), query_id),
            estimated_distinct_keys=_mapping_value(
                value,
                ("estimated_distinct_keys", "estimatedDistinctKeys", "estimated_unique_keys",
                 "distinct_keys_estimate"),
                0,
            ),
            estimated_duplicate_keys=_mapping_value(
                value,
                ("estimated_duplicate_keys", "estimatedDuplicateKeys",
                 "estimated_duplicate_rows", "duplicate_keys_estimate"),
                0,
            ),
            actual_distinct_keys=_mapping_value(
                value,
                ("actual_distinct_keys", "actualDistinctKeys", "actual_unique_keys",
                 "distinct_keys_actual"),
            ),
            actual_duplicate_keys=_mapping_value(
                value,
                ("actual_duplicate_keys", "actualDuplicateKeys", "actual_duplicate_rows",
                 "duplicate_keys_actual"),
            ),
            max_key_frequency=_mapping_value(
                value, ("max_key_frequency", "maxKeyFrequency", "max_duplicate_frequency")
            ),
            estimated_max_key_frequency=_mapping_value(
                value,
                ("estimated_max_key_frequency", "estimatedMaxKeyFrequency",
                 "estimated_max_frequency"),
            ),
        )
    return KeyStatistics(
        query_id=query_id,
        estimated_distinct_keys=_object_value(value, ("estimated_distinct_keys",), 0),
        estimated_duplicate_keys=_object_value(value, ("estimated_duplicate_keys",), 0),
        actual_distinct_keys=_object_value(value, ("actual_distinct_keys",)),
        actual_duplicate_keys=_object_value(value, ("actual_duplicate_keys",)),
        max_key_frequency=_object_value(value, ("max_key_frequency",)),
        estimated_max_key_frequency=_object_value(value, ("estimated_max_key_frequency",)),
    )


def coerce_memory_sample(value: Any) -> MemorySample:
    if value is None:
        return MemorySample(bytes=0)
    if isinstance(value, MemorySample):
        return value
    if isinstance(value, bool):
        raise InvalidReservationError("actual_memory cannot be a boolean")
    if isinstance(value, int):
        return MemorySample(bytes=value)
    if isinstance(value, float):
        return MemorySample(bytes=int(value))
    if isinstance(value, Mapping):
        amount = _mapping_value(
            value, ("bytes", "memory_bytes", "actual_bytes", "used_bytes", "resident_bytes",
                    "memoryUsedBytes"),
        )
        if amount is None:
            raise InvalidReservationError("memory sample mapping needs a byte value")
        return MemorySample(
            bytes=amount,
            measured_at=_mapping_value(value, ("measured_at", "measuredAt", "timestamp")),
            source=str(_mapping_value(value, ("source",), "actual_memory")),
        )
    amount = _object_value(value, ("bytes", "memory_bytes", "actual_bytes", "used_bytes"))
    if amount is None:
        raise InvalidReservationError("cannot coerce actual memory sample")
    return MemorySample(bytes=amount)


def coerce_cancellation_event(value: Any) -> CancellationEvent:
    if value is None:
        return CancellationEvent(cancelled=False)
    if isinstance(value, CancellationEvent):
        return value
    if isinstance(value, bool):
        return CancellationEvent(cancelled=value, reason="boolean cancellation flag")
    if isinstance(value, threading.Event):
        return CancellationEvent(
            cancelled=value.is_set(),
            event_id=id(value),
            reason="threading.Event",
        )
    if hasattr(value, "is_set") and callable(value.is_set):
        return CancellationEvent(
            cancelled=bool(value.is_set()),
            reason=getattr(value, "reason", "cancellation object"),
            event_id=getattr(value, "event_id", None),
        )
    if isinstance(value, Mapping):
        cancelled = _mapping_value(
            value, ("cancelled", "canceled", "is_cancelled", "is_set", "set"), False
        )
        return CancellationEvent(
            cancelled=bool(cancelled),
            event_id=_mapping_value(value, ("event_id", "eventId")),
            reason=str(_mapping_value(value, ("reason", "message"), "") or ""),
            generation=int(_mapping_value(value, ("generation", "sequence"), 0) or 0),
        )
    return CancellationEvent(cancelled=bool(getattr(value, "cancelled", False)))


def coerce_budget(value: Any) -> MemoryBudget:
    if value is None:
        return MemoryBudget(total_bytes=512 * 1024 * 1024)
    if isinstance(value, MemoryBudget):
        return value
    if isinstance(value, int):
        return MemoryBudget(total_bytes=value)
    if isinstance(value, Mapping):
        total = _mapping_value(
            value, ("total_bytes", "totalBytes", "total", "budget_bytes", "budgetBytes")
        )
        if total is None:
            raise InvalidReservationError("budget mapping needs total_bytes")
        return MemoryBudget(
            total_bytes=total,
            reserved_bytes=_mapping_value(
                value, ("reserved_bytes", "reservedBytes", "reserved"), 0
            ),
            query_limit_bytes=_mapping_value(
                value, ("query_limit_bytes", "queryLimitBytes", "query_budget_bytes")
            ),
        )
    total = getattr(value, "total_bytes", None)
    if total is not None:
        return MemoryBudget(
            total_bytes=total,
            reserved_bytes=getattr(value, "reserved_bytes", 0),
            query_limit_bytes=getattr(value, "query_limit_bytes", None),
        )
    raise InvalidReservationError("cannot coerce memory budget")


def coerce_grant(value: Any, query_id: Optional[str] = None,
                 operator_id: Optional[str] = None) -> Optional[Grant]:
    if value is None:
        return None
    if isinstance(value, Grant):
        return value
    if isinstance(value, int):
        return Grant(
            grant_id="current-grant",
            query_id=query_id or "unknown-query",
            operator_id=operator_id or "unknown-operator",
            granted_bytes=value,
            idempotency_key="current-grant",
        )
    if isinstance(value, Mapping):
        grant_id = _mapping_value(value, ("grant_id", "grantId", "id"), "current-grant")
        return Grant(
            grant_id=str(grant_id),
            query_id=str(_mapping_value(value, ("query_id", "queryId"), query_id or "unknown-query")),
            operator_id=str(_mapping_value(
                value, ("operator_id", "operatorId"), operator_id or "unknown-operator"
            )),
            granted_bytes=_mapping_value(
                value, ("granted_bytes", "grantedBytes", "bytes", "memory_bytes"), 0
            ),
            state=_mapping_value(value, ("state",), GrantState.ACTIVE),
            worker_id=_mapping_value(value, ("worker_id", "workerId")),
            idempotency_key=_mapping_value(value, ("idempotency_key", "idempotencyKey")),
            reason=str(_mapping_value(value, ("reason",), "") or ""),
        )
    return Grant(
        grant_id=str(getattr(value, "grant_id", "current-grant")),
        query_id=str(getattr(value, "query_id", query_id or "unknown-query")),
        operator_id=str(getattr(value, "operator_id", operator_id or "unknown-operator")),
        granted_bytes=getattr(value, "granted_bytes", getattr(value, "bytes", 0)),
        state=getattr(value, "state", GrantState.ACTIVE),
        worker_id=getattr(value, "worker_id", None),
        idempotency_key=getattr(value, "idempotency_key", None),
        reason=getattr(value, "reason", ""),
    )


def coerce_worker(value: Any, default_query_id: str,
                  default_operator_id: str) -> WorkerState:
    if isinstance(value, WorkerState):
        return value
    if isinstance(value, Mapping):
        worker_id = _mapping_value(value, ("worker_id", "workerId", "id"))
        if worker_id is None:
            raise InvalidReservationError("worker_id is required")
        return WorkerState(
            worker_id=str(worker_id),
            query_id=str(_mapping_value(value, ("query_id", "queryId"), default_query_id)),
            operator_id=str(_mapping_value(
                value, ("operator_id", "operatorId"), default_operator_id
            )),
            reserved_bytes=_mapping_value(
                value, ("reserved_bytes", "reservedBytes", "reserved", "memory_reserved"), 0
            ),
            actual_bytes=_mapping_value(
                value, ("actual_bytes", "actualBytes", "actual_memory", "memory_used"), 0
            ),
            attempt=_mapping_value(value, ("attempt", "retry_attempt"), 1),
            status=str(_mapping_value(value, ("status",), "running")),
            reservation_key=_mapping_value(value, ("reservation_key", "reservationKey")),
            idempotency_key=_mapping_value(value, ("idempotency_key", "idempotencyKey")),
            grant_id=_mapping_value(value, ("grant_id", "grantId")),
            updated_at=_mapping_value(value, ("updated_at", "updatedAt")),
        )
    worker_id = getattr(value, "worker_id", getattr(value, "id", None))
    if worker_id is None:
        raise InvalidReservationError("worker_id is required")
    return WorkerState(
        worker_id=str(worker_id),
        query_id=str(getattr(value, "query_id", default_query_id)),
        operator_id=str(getattr(value, "operator_id", default_operator_id)),
        reserved_bytes=getattr(value, "reserved_bytes", 0),
        actual_bytes=getattr(value, "actual_bytes", 0),
        attempt=getattr(value, "attempt", 1),
        status=getattr(value, "status", "running"),
        reservation_key=getattr(value, "reservation_key", None),
        idempotency_key=getattr(value, "idempotency_key", None),
        grant_id=getattr(value, "grant_id", None),
        updated_at=getattr(value, "updated_at", None),
    )


def to_jsonable(value: Any) -> Any:
    """Convert dataclasses/enums/mappings to JSON-friendly Python values."""

    if hasattr(value, "__dataclass_fields__"):
        return {
            field_name: to_jsonable(getattr(value, field_name))
            for field_name in value.__dataclass_fields__
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(item) for item in value]
    return value
