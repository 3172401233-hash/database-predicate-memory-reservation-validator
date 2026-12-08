"""Fair blocking admission and lease recovery for parallel hash workers.

The broker keeps the authoritative byte ledger.  This coordinator adds a
condition-variable wait queue, round-robin fairness between query queues,
blocking grant expansion, cancellation and worker-lease reaping.
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Set

from .broker import ReservationBroker
from .models import Grant, ReservationRequest, ReservationStatus


class AdmissionError(RuntimeError):
    """A reservation could not be admitted."""


class AdmissionTimeout(AdmissionError):
    """The wait queue deadline expired."""


class QueryCancelledError(AdmissionError):
    """The target query was cancelled while waiting or executing."""


class WorkerCrashedError(RuntimeError):
    """A simulated worker crashed while holding a partition lease."""


class WaitStats:
    """Thread-safe latency samples and nearest-rank percentiles."""

    def __init__(self) -> None:
        self._values: List[float] = []
        self._lock = threading.Lock()

    def record(self, value_ms: float) -> None:
        with self._lock:
            self._values.append(float(value_ms))

    @staticmethod
    def percentile(values: List[float], percent: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        if len(ordered) == 1:
            return float(ordered[0])
        rank = int(math.ceil(percent / 100.0 * len(ordered)))
        index = min(len(ordered) - 1, max(0, rank - 1))
        return float(ordered[index])

    def summary(self) -> Dict[str, float]:
        with self._lock:
            values = list(self._values)
        if not values:
            return {
                "count": 0,
                "min_ms": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "max_ms": 0.0,
                "mean_ms": 0.0,
            }
        return {
            "count": len(values),
            "min_ms": round(min(values), 6),
            "p50_ms": round(self.percentile(values, 50), 6),
            "p95_ms": round(self.percentile(values, 95), 6),
            "p99_ms": round(self.percentile(values, 99), 6),
            "max_ms": round(max(values), 6),
            "mean_ms": round(sum(values) / len(values), 6),
        }


class _Waiter:
    __slots__ = ("seq", "request", "enqueued_at", "grant", "error", "done")

    def __init__(self, seq: int, request: ReservationRequest, now: float) -> None:
        self.seq = seq
        self.request = request
        self.enqueued_at = now
        self.grant: Optional[Grant] = None
        self.error: Optional[BaseException] = None
        self.done = False


class FairMemoryCoordinator:
    """Serialize admission while preserving per-query round-robin fairness."""

    def __init__(
        self,
        broker: ReservationBroker,
        clock=time.monotonic,
        wait_stats: Optional[WaitStats] = None,
    ) -> None:
        self.broker = broker
        self._clock = clock
        self._condition = threading.Condition()
        self._sequence = itertools.count(1)
        self._waiters: List[_Waiter] = []
        self._by_query: Dict[str, deque] = {}
        self._round_robin: deque = deque()
        self._round_robin_set: Set[str] = set()
        self.cancelled_queries: Set[str] = set()
        self.wait_stats = wait_stats or WaitStats()
        self.max_queue_depth = 0

    def is_cancelled(self, query_id: str) -> bool:
        return query_id in self.cancelled_queries

    def queue_snapshot(self) -> Dict[str, object]:
        with self._condition:
            return {
                "active_waiters": len(self._waiters),
                "max_queue_depth": self.max_queue_depth,
                "by_query": {
                    query_id: len(waiters)
                    for query_id, waiters in self._by_query.items()
                },
                "cancelled_queries": sorted(self.cancelled_queries),
            }

    def wait_summary(self) -> Dict[str, float]:
        return self.wait_stats.summary()

    def _enqueue_locked(self, request: ReservationRequest) -> _Waiter:
        query_id = request.query_id
        if query_id in self.cancelled_queries:
            raise QueryCancelledError("query %s is cancelled" % query_id)
        waiter = _Waiter(next(self._sequence), request, self._clock())
        self._waiters.append(waiter)
        query_queue = self._by_query.setdefault(query_id, deque())
        query_queue.append(waiter)
        if query_id not in self._round_robin_set:
            self._round_robin.append(query_id)
            self._round_robin_set.add(query_id)
        self.max_queue_depth = max(self.max_queue_depth, len(self._waiters))
        return waiter

    def _remove_waiter_locked(self, waiter: _Waiter) -> None:
        try:
            self._waiters.remove(waiter)
        except ValueError:
            pass
        query_id = waiter.request.query_id
        query_queue = self._by_query.get(query_id)
        if query_queue is not None:
            try:
                query_queue.remove(waiter)
            except ValueError:
                pass
            if not query_queue:
                del self._by_query[query_id]
                if query_id in self._round_robin_set:
                    try:
                        self._round_robin.remove(query_id)
                    except ValueError:
                        pass
                    self._round_robin_set.discard(query_id)

    def _fail_waiter_locked(self, waiter: _Waiter, error: BaseException) -> None:
        waiter.error = error
        waiter.done = True
        self._remove_waiter_locked(waiter)

    def _admit_locked(self, waiter: _Waiter) -> bool:
        request = waiter.request
        query_id = request.query_id
        if query_id in self.cancelled_queries:
            self._fail_waiter_locked(
                waiter, QueryCancelledError("query %s is cancelled" % query_id)
            )
            return True

        query_used = self.broker.query_reserved_bytes(query_id)
        query_limit = self.broker.budget.query_limit_bytes
        if query_limit is not None and query_used + request.requested_bytes > query_limit:
            if request.requested_bytes > query_limit:
                self._fail_waiter_locked(
                    waiter,
                    AdmissionError(
                        "request %d bytes exceeds query limit %d"
                        % (request.requested_bytes, query_limit)
                    ),
                )
                return True
            return False

        if self.broker.budget.available_bytes < request.requested_bytes:
            return False

        result = self.broker.reserve(request)
        if result.accepted and result.grant is not None:
            waiter.grant = result.grant
            waiter.done = True
            self._remove_waiter_locked(waiter)
            return True

        if result.status == ReservationStatus.DENIED_BUDGET:
            return False

        self._fail_waiter_locked(waiter, AdmissionError(result.message))
        return True

    def _pump_locked(self) -> int:
        admitted = 0
        while True:
            progressed = False
            for _ in range(len(self._round_robin)):
                if not self._round_robin:
                    break
                query_id = self._round_robin[0]
                query_queue = self._by_query.get(query_id)
                if query_queue is None:
                    self._round_robin.popleft()
                    self._round_robin_set.discard(query_id)
                    continue
                waiter = query_queue[0]
                was_done = waiter.done
                if self._admit_locked(waiter):
                    progressed = True
                    if not was_done and waiter.grant is not None:
                        admitted += 1
                    if query_id in self._round_robin_set:
                        self._round_robin.rotate(-1)
                    break
                self._round_robin.rotate(-1)
            if not progressed:
                break
        return admitted

    def acquire(
        self,
        request: ReservationRequest,
        timeout: Optional[float] = 5.0,
    ) -> Grant:
        started = self._clock()
        deadline = None if timeout is None else started + float(timeout)
        with self._condition:
            waiter = self._enqueue_locked(request)
            self._pump_locked()
            self._condition.notify_all()
            while not waiter.done:
                if deadline is None:
                    wait_timeout = 0.05
                else:
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        self._remove_waiter_locked(waiter)
                        self._pump_locked()
                        self._condition.notify_all()
                        raise AdmissionTimeout(
                            "timed out waiting for %s" % request.stable_idempotency_key()
                        )
                    wait_timeout = max(0.001, min(0.05, remaining))
                self._condition.wait(wait_timeout)
                self._pump_locked()
                self._condition.notify_all()
            if waiter.error is not None:
                raise waiter.error
            grant = waiter.grant
            if grant is None:
                raise AdmissionError("admission completed without a grant")
        self.wait_stats.record((self._clock() - started) * 1000.0)
        return grant

    def expand_grant(
        self,
        grant_id: str,
        new_bytes: int,
        timeout: float = 2.0,
    ) -> Optional[int]:
        deadline = self._clock() + float(timeout)
        with self._condition:
            while True:
                grant = self.broker.grant(grant_id)
                if not grant.active:
                    return None
                target_bytes = max(grant.granted_bytes, int(new_bytes))
                if target_bytes == grant.granted_bytes:
                    return grant.granted_bytes
                try:
                    self.broker.adjust_grant(
                        grant_id, target_bytes, reason="bounded hash table growth"
                    )
                    return self.broker.grant(grant_id).granted_bytes
                except Exception:
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        return None
                    self._condition.wait(max(0.001, min(0.02, remaining)))

    def release(self, grant_id: str, reason: str = "partition complete") -> Grant:
        with self._condition:
            grant = self.broker.grant(grant_id)
            if grant.active:
                self.broker.release(grant_id, reason=reason)
            self._pump_locked()
            self._condition.notify_all()
            return grant

    def reap_worker(self, worker_id: str, reason: str) -> Dict[str, object]:
        with self._condition:
            grants = [
                grant
                for grant in self.broker.active_grants()
                if grant.worker_id == worker_id
            ]
            reclaimed_bytes = sum(grant.granted_bytes for grant in grants)
            for grant in grants:
                self.broker.release(
                    grant.grant_id, reason="worker lease reclaimed: %s" % reason
                )
            for waiter in list(self._waiters):
                if waiter.request.worker_id == worker_id:
                    self._fail_waiter_locked(
                        waiter, WorkerCrashedError("worker %s crashed" % worker_id)
                    )
            self._pump_locked()
            self._condition.notify_all()
            return {
                "worker_id": worker_id,
                "grant_ids": [grant.grant_id for grant in grants],
                "reclaimed_bytes": reclaimed_bytes,
            }

    def cancel_query(self, query_id: str, reason: str) -> List[Grant]:
        with self._condition:
            self.cancelled_queries.add(query_id)
            for waiter in list(self._waiters):
                if waiter.request.query_id == query_id:
                    self._fail_waiter_locked(
                        waiter,
                        QueryCancelledError("query %s cancelled: %s" % (query_id, reason)),
                    )
            cancelled = self.broker.cancel_query(query_id, reason=reason)
            self._pump_locked()
            self._condition.notify_all()
            return cancelled
