"""Query recovery planner and applier for skewed hash joins.

The planner is a deterministic, stdlib-only decision model.  It consumes the
same operational facts described by the task (operator, key statistics,
workers, current grant, observed memory and cancellation) and returns a
structured :class:`RecoveryPlan`.  Applying a plan only updates reservation
accounting and spill records; it never runs a query.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .broker import ReservationBroker
from .models import (
    ActionType,
    Decision,
    DuplicateReservation,
    Grant,
    KeyStatistics,
    MemoryBudget,
    OperatorSpec,
    RecoveryAction,
    RecoveryPlan,
    RecoveryPolicy,
    SafeBudget,
    SpillQuery,
    WorkerState,
    coerce_budget,
    coerce_cancellation_event,
    coerce_grant,
    coerce_key_statistics,
    coerce_memory_sample,
    coerce_operator,
    coerce_worker,
)

DEFAULT_BUDGET_BYTES = 512 * 1024 * 1024


def estimate_hash_memory(operator: OperatorSpec, statistics: KeyStatistics) -> int:
    """Estimate conservative hash-state bytes from key statistics.

    Distinct keys pay for a hash entry.  Repeated keys are conservatively
    charged for duplicate chain/pointer state; actual observed memory is still
    used as the stronger signal during recovery.
    """

    distinct_bytes = statistics.distinct_keys * operator.hash_entry_bytes
    duplicate_bytes = statistics.duplicate_keys * operator.duplicate_chain_bytes
    return distinct_bytes + duplicate_bytes


def group_worker_retries(
    workers: Sequence[WorkerState],
) -> List[Tuple[str, WorkerState, List[WorkerState]]]:
    """Group retry reports by stable query/operator/worker identity.

    Attempt-specific request idempotency keys may differ after a retry; the
    worker identity remains the correct grouping key for duplicate occupancy.
    """

    groups: Dict[Tuple[str, str, str], List[WorkerState]] = {}
    for worker in workers:
        identity = (worker.query_id, worker.operator_id, worker.worker_id)
        groups.setdefault(identity, []).append(worker)

    grouped = []
    for identity, group in groups.items():
        key = "\x1f".join(identity)
        ordered = sorted(
            group,
            key=lambda item: (
                item.attempt,
                item.updated_at is not None,
                item.updated_at or 0.0,
                item.grant_id or item.worker_id,
            ),
            reverse=True,
        )
        grouped.append((key, ordered[0], ordered[1:]))
    return grouped


def _round_up_partitions(spill_bytes: int, target_partition_bytes: int) -> int:
    if spill_bytes <= 0:
        return 0
    return max(1, int(math.ceil(spill_bytes / float(target_partition_bytes))))


def build_recovery_plan(
    operator: Any,
    key_statistics: Any = None,
    workers: Iterable[Any] = (),
    current_grant: Any = None,
    actual_memory: Any = None,
    cancellation: Any = None,
    budget: Any = None,
    policy: Optional[RecoveryPolicy] = None,
    broker: Optional[ReservationBroker] = None,
    query_id: Optional[str] = None,
) -> RecoveryPlan:
    """Build a recovery plan from raw or dataclass inputs."""

    policy = policy or RecoveryPolicy()
    op = coerce_operator(operator, default_query_id=query_id)
    statistics = coerce_key_statistics(key_statistics, query_id=op.query_id or query_id)
    worker_list = [
        coerce_worker(
            worker,
            default_query_id=op.query_id or query_id or "unknown-query",
            default_operator_id=op.operator_id,
        )
        for worker in workers
    ]

    resolved_query_id = (
        query_id
        or op.query_id
        or statistics.query_id
        or (worker_list[0].query_id if worker_list else None)
        or (current_grant.query_id if isinstance(current_grant, Grant) else None)
        or "unknown-query"
    )
    current = coerce_grant(current_grant, resolved_query_id, op.operator_id)
    sample = coerce_memory_sample(actual_memory)
    cancel_event = coerce_cancellation_event(cancellation)
    planning_budget = coerce_budget(
        budget if budget is not None else (broker.budget if broker is not None else None)
    )

    if op.query_id is None:
        op.query_id = resolved_query_id
    if statistics.query_id is None:
        statistics.query_id = resolved_query_id

    grouped_workers = group_worker_retries(worker_list)
    duplicate_records: List[DuplicateReservation] = []
    duplicate_actions: List[RecoveryAction] = []
    duplicate_reclaimable = 0

    for group_key, retained, duplicates in grouped_workers:
        if not duplicates:
            continue
        duplicate_bytes = sum(item.reserved_bytes for item in duplicates)
        duplicate_reclaimable += duplicate_bytes
        record = DuplicateReservation(
            key=group_key,
            query_id=resolved_query_id,
            operator_id=op.operator_id,
            worker_id=retained.worker_id,
            occurrences=len(duplicates) + 1,
            retained_grant_id=retained.grant_id,
            duplicate_grant_ids=[item.grant_id for item in duplicates if item.grant_id],
            duplicate_bytes=duplicate_bytes,
            reason=(
                "worker %s has %d repeated report(s) under stable key %s"
                % (retained.worker_id, len(duplicates), group_key)
            ),
        )
        duplicate_records.append(record)
        for duplicate in duplicates:
            action_key = "release-duplicate:%s:%s:%s" % (
                group_key,
                duplicate.grant_id or duplicate.worker_id,
                duplicate.attempt,
            )
            duplicate_actions.append(
                RecoveryAction(
                    action=ActionType.RELEASE_DUPLICATE,
                    query_id=resolved_query_id,
                    operator_id=op.operator_id,
                    reason=(
                        "release repeated reservation for worker %s attempt %d"
                        % (duplicate.worker_id, duplicate.attempt)
                    ),
                    idempotency_key=action_key,
                    target_id=duplicate.grant_id,
                    worker_id=duplicate.worker_id,
                    bytes_before=duplicate.reserved_bytes,
                    bytes_after=0,
                    delta_bytes=-duplicate.reserved_bytes,
                    priority=10,
                    metadata={
                        "stable_key": group_key,
                        "attempt": duplicate.attempt,
                        "retained_grant_id": retained.grant_id,
                    },
                )
            )

    current_grant_bytes = current.granted_bytes if current is not None else 0
    deduplicated_worker_bytes = sum(
        retained.reserved_bytes for _, retained, _ in grouped_workers
    )
    baseline_grant_bytes = (
        current_grant_bytes if current_grant_bytes > 0 else deduplicated_worker_bytes
    )

    if broker is not None:
        global_reserved_before = broker.total_reserved_bytes
        target_ledger_reserved = broker.query_reserved_bytes(resolved_query_id, op.operator_id)
    else:
        global_reserved_before = planning_budget.reserved_bytes
        target_ledger_reserved = current_grant_bytes

    other_query_reserved = max(0, global_reserved_before - target_ledger_reserved)
    query_limit = planning_budget.query_limit_bytes
    query_safe_limit = min(
        query_limit if query_limit is not None else planning_budget.total_bytes,
        planning_budget.total_bytes - other_query_reserved,
    )
    query_safe_limit = max(0, query_safe_limit)

    ledger_duplicate_reclaimable = 0
    if broker is not None:
        for action in duplicate_actions:
            if action.target_id and action.target_id in broker._grants:
                grant = broker._grants[action.target_id]
                if grant.active:
                    ledger_duplicate_reclaimable += grant.granted_bytes
    cleanup_reserved = max(0, global_reserved_before - ledger_duplicate_reclaimable)
    available_after_cleanup = planning_budget.total_bytes - cleanup_reserved

    estimated_required = estimate_hash_memory(op, statistics)
    estimated_required = max(estimated_required, sample.bytes)
    headroom = (
        estimated_required * policy.safety_headroom_percent // 100
    )
    projected_required = estimated_required + headroom
    pressure_ratio = projected_required / float(max(1, baseline_grant_bytes))

    skew_reasons: List[str] = []
    duplicate_ratio = statistics.duplicate_growth_ratio
    if duplicate_ratio >= policy.duplicate_skew_ratio:
        if math.isinf(duplicate_ratio):
            skew_reasons.append(
                "actual duplicate keys are present although the estimate was zero"
            )
        else:
            skew_reasons.append(
                "duplicate keys grew %.1fx over estimate" % duplicate_ratio
            )
    if (
        statistics.max_key_frequency is not None
        and statistics.max_key_frequency >= policy.hot_key_frequency
    ):
        skew_reasons.append(
            "hot key frequency %d reaches skew threshold %d"
            % (statistics.max_key_frequency, policy.hot_key_frequency)
        )
    skew_detected = bool(skew_reasons)

    warnings: List[str] = []
    if skew_detected:
        warnings.extend("skew: %s" % reason for reason in skew_reasons)
    if duplicate_records:
        warnings.append(
            "detected %d duplicate worker retry group(s), reclaimable %d bytes"
            % (len(duplicate_records), duplicate_reclaimable)
        )
    if sample.bytes > baseline_grant_bytes and baseline_grant_bytes > 0:
        warnings.append(
            "observed memory %d bytes exceeds current grant %d bytes"
            % (sample.bytes, baseline_grant_bytes)
        )

    safe_budget = SafeBudget(
        query_id=resolved_query_id,
        total_budget_bytes=planning_budget.total_bytes,
        global_reserved_before_bytes=global_reserved_before,
        other_query_reserved_bytes=other_query_reserved,
        duplicate_reclaimable_bytes=duplicate_reclaimable,
        effective_current_grant_bytes=baseline_grant_bytes,
        available_after_cleanup_bytes=available_after_cleanup,
        query_safe_limit_bytes=query_safe_limit,
        estimated_required_bytes=estimated_required,
        projected_required_bytes=projected_required,
        recommended_grant_bytes=baseline_grant_bytes,
        pressure_ratio=pressure_ratio,
        skew_detected=skew_detected,
        spill_needed=False,
    )

    if cancel_event.cancelled:
        before_bytes = max(baseline_grant_bytes, target_ledger_reserved)
        cancel_action = RecoveryAction(
            action=ActionType.CANCEL_QUERY,
            query_id=resolved_query_id,
            operator_id=op.operator_id,
            reason=cancel_event.reason or "cancellation event is set",
            idempotency_key="cancel-query:%s:%s"
            % (resolved_query_id, cancel_event.event_id or cancel_event.generation or "current"),
            target_id=current.grant_id if current is not None else None,
            bytes_before=before_bytes,
            bytes_after=0,
            delta_bytes=-before_bytes,
            priority=0,
            metadata={"cancellation_reason": cancel_event.reason},
        )
        safe_budget.recommended_grant_bytes = 0
        safe_budget.available_after_cleanup_bytes = max(
            0, planning_budget.total_bytes - other_query_reserved
        )
        warnings.append("query cancelled; all active grants are eligible for release")
        return RecoveryPlan(
            query_id=resolved_query_id,
            decision=Decision.CANCEL,
            safe_budget=safe_budget,
            actions=[cancel_action],
            spill_queries=[],
            duplicate_reservations=duplicate_records,
            warnings=warnings,
        )

    actions = list(duplicate_actions)
    spill_needed = projected_required > query_safe_limit
    safe_budget.spill_needed = spill_needed

    if spill_needed:
        spill_bytes = projected_required - query_safe_limit
        partitions = min(
            policy.max_spill_partitions,
            _round_up_partitions(spill_bytes, policy.spill_target_partition_bytes),
        )
        recommended = query_safe_limit
        safe_budget.recommended_grant_bytes = recommended
        spill_query = SpillQuery(
            query_id=resolved_query_id,
            operator_id=op.operator_id,
            operator_kind=op.kind,
            required_bytes=projected_required,
            safe_budget_bytes=query_safe_limit,
            spill_bytes=spill_bytes,
            spill_partitions=partitions,
            reason=(
                "projected hash memory %d exceeds safe query budget %d by %d bytes"
                % (projected_required, query_safe_limit, spill_bytes)
            ),
        )
        spill_action = RecoveryAction(
            action=ActionType.SPILL,
            query_id=resolved_query_id,
            operator_id=op.operator_id,
            reason=spill_query.reason,
            idempotency_key="spill:%s:%s:%d"
            % (resolved_query_id, op.operator_id, partitions),
            target_id=current.grant_id if current is not None else None,
            bytes_before=baseline_grant_bytes,
            bytes_after=recommended,
            delta_bytes=recommended - baseline_grant_bytes,
            priority=20,
            spill_partitions=partitions,
            metadata={
                "spill_bytes": spill_bytes,
                "projected_required_bytes": projected_required,
                "target_partition_bytes": policy.spill_target_partition_bytes,
                "skew_detected": skew_detected,
            },
        )
        actions.append(spill_action)
        warnings.append(
            "spill %d bytes across %d partition(s)" % (spill_bytes, partitions)
        )
        return RecoveryPlan(
            query_id=resolved_query_id,
            decision=Decision.SPILL,
            safe_budget=safe_budget,
            actions=actions,
            spill_queries=[spill_query],
            duplicate_reservations=duplicate_records,
            warnings=warnings,
        )

    desired_grant = projected_required
    scale_up_threshold = max(
        policy.min_scale_delta_bytes,
        baseline_grant_bytes * policy.scale_up_growth_percent // 100,
    )
    should_scale_up = desired_grant > baseline_grant_bytes + scale_up_threshold
    observed_is_low = sample.bytes <= baseline_grant_bytes * policy.scale_down_usage_percent
    should_scale_down = (
        desired_grant < baseline_grant_bytes - policy.min_scale_delta_bytes
        and observed_is_low
        and not skew_detected
    )

    if should_scale_up:
        recommended = desired_grant
        action_type = ActionType.SCALE_UP if current is not None or baseline_grant_bytes else ActionType.GRANT
        action = RecoveryAction(
            action=action_type,
            query_id=resolved_query_id,
            operator_id=op.operator_id,
            reason=(
                "skew/observed memory requires %d bytes; current grant is %d bytes"
                % (desired_grant, baseline_grant_bytes)
            ),
            idempotency_key="scale-up:%s:%s:%d"
            % (resolved_query_id, op.operator_id, recommended),
            target_id=current.grant_id if current is not None else None,
            bytes_before=baseline_grant_bytes,
            bytes_after=recommended,
            delta_bytes=recommended - baseline_grant_bytes,
            priority=30,
            metadata={"skew_detected": skew_detected, "pressure_ratio": pressure_ratio},
        )
        decision = Decision.SCALE_UP
    elif should_scale_down:
        recommended = desired_grant
        action = RecoveryAction(
            action=ActionType.SCALE_DOWN,
            query_id=resolved_query_id,
            operator_id=op.operator_id,
            reason=(
                "observed usage is below shrink watermark and corrected requirement is %d bytes"
                % recommended
            ),
            idempotency_key="scale-down:%s:%s:%d"
            % (resolved_query_id, op.operator_id, recommended),
            target_id=current.grant_id if current is not None else None,
            bytes_before=baseline_grant_bytes,
            bytes_after=recommended,
            delta_bytes=recommended - baseline_grant_bytes,
            priority=30,
            metadata={"observed_bytes": sample.bytes, "skew_detected": skew_detected},
        )
        decision = Decision.SCALE_DOWN
    else:
        recommended = baseline_grant_bytes
        action = RecoveryAction(
            action=ActionType.HOLD,
            query_id=resolved_query_id,
            operator_id=op.operator_id,
            reason="current grant remains within hysteresis and budget",
            idempotency_key="hold:%s:%s:%d"
            % (resolved_query_id, op.operator_id, recommended),
            target_id=current.grant_id if current is not None else None,
            bytes_before=baseline_grant_bytes,
            bytes_after=recommended,
            delta_bytes=0,
            priority=100,
            metadata={"projected_required_bytes": projected_required},
        )
        decision = Decision.HOLD

    safe_budget.recommended_grant_bytes = recommended
    actions.append(action)
    return RecoveryPlan(
        query_id=resolved_query_id,
        decision=decision,
        safe_budget=safe_budget,
        actions=actions,
        spill_queries=[],
        duplicate_reservations=duplicate_records,
        warnings=warnings,
    )


class QueryRecoverer:
    """Stateful recovery facade combining a broker with the planner."""

    def __init__(
        self,
        broker: Optional[ReservationBroker] = None,
        policy: Optional[RecoveryPolicy] = None,
    ) -> None:
        self.policy = policy or RecoveryPolicy()
        self.broker = broker or ReservationBroker(MemoryBudget(DEFAULT_BUDGET_BYTES))

    def plan(self, *args: Any, **kwargs: Any) -> RecoveryPlan:
        kwargs.setdefault("policy", self.policy)
        kwargs.setdefault("broker", self.broker)
        return build_recovery_plan(*args, **kwargs)

    def apply_plan(self, plan: RecoveryPlan) -> RecoveryPlan:
        """Apply accounting actions to the broker.

        No SQL or query execution is performed.  Scaling/spill actions update
        grant bytes and spill records; duplicate/cancel actions release leases.
        """

        for action in plan.actions:
            self._apply_action(action, plan)
        return plan

    def recover(self, *args: Any, apply_actions: bool = True, **kwargs: Any) -> RecoveryPlan:
        plan = self.plan(*args, **kwargs)
        if apply_actions:
            self.apply_plan(plan)
        return plan

    def _apply_action(self, action: RecoveryAction, plan: RecoveryPlan) -> None:
        broker = self.broker
        if action.action == ActionType.CANCEL_QUERY:
            broker.cancel_query(plan.query_id, reason=action.reason)
            return

        if action.action in (ActionType.RELEASE_DUPLICATE, ActionType.RELEASE_RESERVATION):
            if action.target_id and action.target_id in broker._grants:
                broker.release(action.target_id, reason=action.reason)
            return

        if action.action == ActionType.SPILL:
            spill = next(
                (item for item in plan.spill_queries if item.operator_id == action.operator_id),
                None,
            )
            if spill is not None:
                broker.record_spill(
                    plan.query_id,
                    action.operator_id,
                    spill.spill_bytes,
                    spill.spill_partitions,
                    spill.reason,
                )
            self._resize_target(action)
            return

        if action.action in (ActionType.SCALE_UP, ActionType.SCALE_DOWN, ActionType.GRANT):
            self._resize_target(action)
            return

        if action.action == ActionType.HOLD:
            return

    def _resize_target(self, action: RecoveryAction) -> None:
        broker = self.broker
        target_id = action.target_id
        if not target_id:
            return
        if target_id not in broker._grants:
            broker.import_grant(
                Grant(
                    grant_id=target_id,
                    query_id=action.query_id,
                    operator_id=action.operator_id,
                    granted_bytes=max(0, action.bytes_after),
                    state="active",
                    worker_id=action.worker_id,
                    idempotency_key=action.idempotency_key,
                    reason=action.reason,
                )
            )
        broker.adjust_grant(target_id, action.bytes_after, reason=action.reason)
