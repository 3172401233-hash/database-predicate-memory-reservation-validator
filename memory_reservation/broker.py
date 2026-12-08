"""Idempotent in-memory reservation broker.

The broker accounts for hash-memory grants only.  Worker retries that reuse
the same stable idempotency key replay the original grant instead of creating
another reservation for the same query/operator/worker scope.
"""

from __future__ import annotations

import itertools
import functools
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from .models import (
    BudgetExceededError,
    Grant,
    GrantState,
    MemoryBudget,
    ReservationRequest,
    ReservationResult,
    ReservationStatus,
    WorkerState,
    coerce_budget,
)


def _locked(method):
    """Serialize broker ledger mutations for parallel workers."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class ReservationBroker:
    """Stateful reservation ledger with global and optional query limits."""

    def __init__(
        self,
        budget: Union[int, MemoryBudget] = 512 * 1024 * 1024,
        query_limit_bytes: Optional[int] = None,
        clock: Any = time.monotonic,
    ) -> None:
        if isinstance(budget, MemoryBudget) and query_limit_bytes is not None:
            budget.query_limit_bytes = query_limit_bytes
        self.budget = coerce_budget(budget)
        if query_limit_bytes is not None:
            self.budget.query_limit_bytes = query_limit_bytes
        self._clock = clock
        self._grant_sequence = itertools.count(1)
        self._grants: Dict[str, Grant] = {}
        self._idempotency_index: Dict[str, str] = {}
        self._spill_records: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    @property
    def total_reserved_bytes(self) -> int:
        return self.budget.reserved_bytes

    @property
    def available_bytes(self) -> int:
        return self.budget.available_bytes

    def grant(self, grant_id: str) -> Grant:
        try:
            return self._grants[grant_id]
        except KeyError as exc:
            raise KeyError("unknown grant: %s" % grant_id) from exc

    def active_grants(
        self, query_id: Optional[str] = None, operator_id: Optional[str] = None
    ) -> List[Grant]:
        result = []
        for grant in self._grants.values():
            if not grant.active:
                continue
            if query_id is not None and grant.query_id != query_id:
                continue
            if operator_id is not None and grant.operator_id != operator_id:
                continue
            result.append(grant)
        return result

    def query_reserved_bytes(self, query_id: str, operator_id: Optional[str] = None) -> int:
        return sum(
            grant.granted_bytes
            for grant in self.active_grants(query_id, operator_id)
        )

    @_locked
    def import_grant(self, grant: Grant) -> Grant:
        """Import an externally reported grant into the accounting ledger."""

        existing = self._grants.get(grant.grant_id)
        if existing is not None:
            return existing
        self._grants[grant.grant_id] = grant
        if grant.active:
            self.budget.reserve(grant.granted_bytes)
            if grant.idempotency_key:
                self._idempotency_index.setdefault(grant.idempotency_key, grant.grant_id)
        return grant

    @_locked
    def reserve(
        self,
        request: Optional[ReservationRequest] = None,
        *,
        query_id: Optional[str] = None,
        operator_id: Optional[str] = None,
        worker_id: Optional[str] = None,
        requested_bytes: Optional[int] = None,
        idempotency_key: Optional[str] = None,
        attempt: int = 1,
    ) -> ReservationResult:
        """Create a grant or replay/reactivate a stable retry request."""

        if request is None:
            if None in (query_id, operator_id, worker_id, requested_bytes):
                raise ValueError(
                    "reserve requires a ReservationRequest or all identity/bytes kwargs"
                )
            request = ReservationRequest(
                query_id=query_id,  # type: ignore[arg-type]
                operator_id=operator_id,  # type: ignore[arg-type]
                worker_id=worker_id,  # type: ignore[arg-type]
                requested_bytes=requested_bytes,  # type: ignore[arg-type]
                idempotency_key=idempotency_key,
                attempt=attempt,
            )

        key = request.stable_idempotency_key()
        existing_grant_id = self._idempotency_index.get(key)
        if existing_grant_id is not None:
            existing = self._grants.get(existing_grant_id)
            if existing is not None and existing.active:
                return ReservationResult(
                    grant=existing,
                    status=ReservationStatus.IDEMPOTENT_REPLAY,
                    available_bytes=self.available_bytes,
                    query_reserved_bytes=self.query_reserved_bytes(existing.query_id),
                    message="replayed active reservation %s" % existing.grant_id,
                )
            if existing is not None:
                try:
                    self._activate_grant(existing, request.requested_bytes)
                except BudgetExceededError as exc:
                    return ReservationResult(
                        grant=None,
                        status=ReservationStatus.DENIED_BUDGET,
                        available_bytes=self.available_bytes,
                        query_reserved_bytes=self.query_reserved_bytes(request.query_id),
                        message=str(exc),
                    )
                return ReservationResult(
                    grant=existing,
                    status=ReservationStatus.REACTIVATED,
                    available_bytes=self.available_bytes,
                    query_reserved_bytes=self.query_reserved_bytes(existing.query_id),
                    message="reactivated released reservation %s" % existing.grant_id,
                )

        query_used = self.query_reserved_bytes(request.query_id)
        query_limit = self.budget.query_limit_bytes
        if query_limit is not None and query_used + request.requested_bytes > query_limit:
            return ReservationResult(
                grant=None,
                status=ReservationStatus.DENIED_BUDGET,
                available_bytes=self.available_bytes,
                query_reserved_bytes=query_used,
                message=(
                    "query limit exceeded: query=%s used=%d requested=%d limit=%d"
                    % (request.query_id, query_used, request.requested_bytes, query_limit)
                ),
            )
        if self.budget.available_bytes < request.requested_bytes:
            return ReservationResult(
                grant=None,
                status=ReservationStatus.DENIED_BUDGET,
                available_bytes=self.available_bytes,
                query_reserved_bytes=query_used,
                message=(
                    "global budget exceeded: available=%d requested=%d"
                    % (self.available_bytes, request.requested_bytes)
                ),
            )

        grant_id = "grant-%06d" % next(self._grant_sequence)
        now = self._clock()
        grant = Grant(
            grant_id=grant_id,
            query_id=request.query_id,
            operator_id=request.operator_id,
            granted_bytes=request.requested_bytes,
            state=GrantState.ACTIVE,
            worker_id=request.worker_id,
            idempotency_key=key,
            created_at=now,
            updated_at=now,
            reason="created by reservation broker",
        )
        self._grants[grant_id] = grant
        self._idempotency_index[key] = grant_id
        self.budget.reserve(request.requested_bytes)
        return ReservationResult(
            grant=grant,
            status=ReservationStatus.CREATED,
            available_bytes=self.available_bytes,
            query_reserved_bytes=self.query_reserved_bytes(request.query_id),
            message="created %s" % grant_id,
        )

    def _activate_grant(self, grant: Grant, requested_bytes: int) -> None:
        query_used = self.query_reserved_bytes(grant.query_id)
        query_limit = self.budget.query_limit_bytes
        if query_limit is not None and query_used + requested_bytes > query_limit:
            raise BudgetExceededError(
                "query limit prevents reactivating %s" % grant.grant_id
            )
        if self.budget.available_bytes < requested_bytes:
            raise BudgetExceededError("global budget prevents reactivating %s" % grant.grant_id)
        grant.granted_bytes = requested_bytes
        self.budget.reserve(requested_bytes)
        grant.state = GrantState.ACTIVE
        grant.updated_at = self._clock()

    @_locked
    def release(self, grant_id: str, reason: str = "released") -> Grant:
        grant = self.grant(grant_id)
        if grant.active:
            self.budget.release(grant.granted_bytes)
            grant.state = GrantState.RELEASED
            grant.updated_at = self._clock()
            grant.reason = reason
        return grant

    @_locked
    def cancel_query(self, query_id: str, reason: str = "cancellation requested") -> List[Grant]:
        cancelled = []
        for grant in self.active_grants(query_id):
            self.budget.release(grant.granted_bytes)
            grant.state = GrantState.CANCELLED
            grant.updated_at = self._clock()
            grant.reason = reason
            cancelled.append(grant)
        self._spill_records.pop(query_id, None)
        return cancelled

    @_locked
    def release_query(self, query_id: str, reason: str = "query recovery released") -> List[Grant]:
        return [self.release(grant.grant_id, reason=reason) for grant in self.active_grants(query_id)]

    @_locked
    def adjust_grant(self, grant_id: str, new_bytes: int, reason: str = "recovery adjustment") -> Grant:
        grant = self.grant(grant_id)
        if not grant.active:
            raise BudgetExceededError("cannot adjust inactive grant %s" % grant_id)
        new_bytes = max(0, int(new_bytes))
        delta = new_bytes - grant.granted_bytes
        if delta > 0:
            query_used = self.query_reserved_bytes(grant.query_id)
            query_limit = self.budget.query_limit_bytes
            if query_limit is not None and query_used + delta > query_limit:
                raise BudgetExceededError("query limit prevents scaling %s" % grant_id)
            if self.budget.available_bytes < delta:
                raise BudgetExceededError("global budget prevents scaling %s" % grant_id)
            self.budget.reserve(delta)
        elif delta < 0:
            self.budget.release(-delta)
        grant.granted_bytes = new_bytes
        grant.updated_at = self._clock()
        grant.reason = reason
        return grant

    @_locked
    def record_spill(
        self,
        query_id: str,
        operator_id: str,
        spill_bytes: int,
        partitions: int,
        reason: str,
    ) -> Dict[str, Any]:
        record = {
            "query_id": query_id,
            "operator_id": operator_id,
            "spill_bytes": int(spill_bytes),
            "spill_partitions": int(partitions),
            "reason": reason,
            "recorded_at": self._clock(),
        }
        self._spill_records[query_id] = record
        return record

    def spill_records(self, query_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if query_id is None:
            return list(self._spill_records.values())
        record = self._spill_records.get(query_id)
        return [record] if record is not None else []

    def detect_duplicate_workers(self, workers: List[WorkerState]) -> List[Dict[str, Any]]:
        """Group worker reports by stable retry identity.

        This is a reporting-side check.  Correct broker usage with stable keys
        makes the broker idempotent; this method catches duplicate leases that
        reached the ledger under different attempt-specific keys.
        """

        groups: Dict[Tuple[str, str, str], List[WorkerState]] = {}
        for worker in workers:
            identity = (worker.query_id, worker.operator_id, worker.worker_id)
            groups.setdefault(identity, []).append(worker)
        findings = []
        for identity, group in groups.items():
            key = "\x1f".join(identity)
            if len(group) <= 1:
                continue
            ordered = sorted(
                group,
                key=lambda item: (item.attempt, item.updated_at or 0.0, item.grant_id or ""),
                reverse=True,
            )
            retained = ordered[0]
            duplicates = ordered[1:]
            findings.append(
                {
                    "key": key,
                    "query_id": retained.query_id,
                    "operator_id": retained.operator_id,
                    "worker_id": retained.worker_id,
                    "occurrences": len(group),
                    "retained": retained,
                    "duplicates": duplicates,
                    "duplicate_bytes": sum(item.reserved_bytes for item in duplicates),
                }
            )
        return findings
