"""Executable acceptance harness for shared memory reservation.

Running ``python -m memory_reservation.acceptance --strict`` starts real worker
threads against the stdlib broker/coordinator, exercises semi/anti joins with
skewed keys, duplicate reservations, cancellation and worker crashes, then
checks the zero-error, zero-overcommit, queue-latency and spill-throughput
contracts.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .broker import ReservationBroker
from .coordinator import (
    FairMemoryCoordinator,
    QueryCancelledError,
    WaitStats,
    WorkerCrashedError,
)
from .join_engine import (
    CostModel,
    ExecutionStats,
    JoinWorkload,
    MIB,
    execute_partition,
    generate_workload,
    throughput_benchmark,
)
from .models import ReservationRequest


@dataclass
class AcceptanceConfig:
    profile: str = "quick"
    global_budget_bytes: int = 8 * MIB
    query_limit_bytes: int = 768 * 1024
    initial_grant_bytes: int = 16 * 1024
    max_partition_grant_bytes: int = 128 * 1024
    duplicate_callers: int = 8
    duplicate_request_bytes: int = 64 * 1024
    queue_budget_bytes: int = 256 * 1024
    queue_query_limit_bytes: int = 96 * 1024
    queue_request_bytes: int = 48 * 1024
    queue_hot_requests: int = 16
    queue_other_requests: int = 4
    queue_hold_seconds: float = 0.004
    queue_timeout_seconds: float = 5.0
    p99_limit_ms: float = 1000.0
    throughput_limit_percent: float = 15.0
    main_rows: int = 6000
    main_right_rows: int = 6000
    main_distinct_keys: int = 1200
    cancel_rows: int = 10000
    cancel_distinct_keys: int = 1600
    benchmark_rows: int = 12000
    benchmark_distinct_keys: int = 1200
    cancel_delay_seconds: float = 0.01
    partition_delay_seconds: float = 0.002
    query_join_timeout_seconds: float = 60.0

    @classmethod
    def from_profile(cls, profile: str) -> "AcceptanceConfig":
        selected = str(profile or "quick").lower()
        if selected == "test":
            return cls(
                profile="test",
                queue_hot_requests=8,
                queue_other_requests=2,
                queue_hold_seconds=0.001,
                main_rows=900,
                main_right_rows=900,
                main_distinct_keys=220,
                cancel_rows=1400,
                cancel_distinct_keys=300,
                benchmark_rows=1600,
                benchmark_distinct_keys=250,
                cancel_delay_seconds=0.002,
                partition_delay_seconds=0.0,
                query_join_timeout_seconds=20.0,
            )
        if selected == "full":
            return cls(
                profile="full",
                queue_hot_requests=32,
                queue_other_requests=8,
                queue_hold_seconds=0.002,
                main_rows=18000,
                main_right_rows=18000,
                main_distinct_keys=2400,
                cancel_rows=24000,
                cancel_distinct_keys=3200,
                benchmark_rows=30000,
                benchmark_distinct_keys=2400,
                cancel_delay_seconds=0.01,
                partition_delay_seconds=0.001,
                query_join_timeout_seconds=120.0,
            )
        return cls(profile="quick")


class AcceptanceCounters:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.values: Dict[str, int] = {
            "result_errors": 0,
            "budget_violations": 0,
            "crashes": 0,
            "restarts": 0,
            "lease_reuse": 0,
            "reclaimed_bytes": 0,
            "completed_queries": 0,
            "cancelled_queries": 0,
            "failed_queries": 0,
        }

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self.values[name] = self.values.get(name, 0) + amount

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self.values)


def run_queue_fairness_check(config: AcceptanceConfig) -> Dict[str, Any]:
    broker = ReservationBroker(
        config.queue_budget_bytes,
        query_limit_bytes=config.queue_query_limit_bytes,
    )
    coordinator = FairMemoryCoordinator(broker)
    query_counts = [("hot-query", config.queue_hot_requests)]
    query_counts.extend(("fair-query-%d" % index, config.queue_other_requests)
                        for index in range(3))
    total_requests = sum(count for _query_id, count in query_counts)
    barrier = threading.Barrier(total_requests)
    waits: Dict[str, List[float]] = {query_id: [] for query_id, _ in query_counts}
    errors: List[str] = []
    grant_ids: List[str] = []
    state_lock = threading.Lock()

    def caller(query_id: str, index: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            request = ReservationRequest(
                query_id=query_id,
                operator_id="queue-fair-operator",
                worker_id="queue-worker-%s-%d" % (query_id, index),
                requested_bytes=config.queue_request_bytes,
                idempotency_key="queue-%s-%d" % (query_id, index),
            )
            started = time.perf_counter()
            grant = coordinator.acquire(request, timeout=config.queue_timeout_seconds)
            wait_ms = (time.perf_counter() - started) * 1000.0
            with state_lock:
                waits[query_id].append(wait_ms)
                grant_ids.append(grant.grant_id)
            time.sleep(config.queue_hold_seconds)
            coordinator.release(grant.grant_id, reason="queue fairness hold finished")
        except BaseException as exc:  # pragma: no cover - recorded by harness
            with state_lock:
                errors.append("%s-%d: %s: %r" % (query_id, index, type(exc).__name__, exc))

    threads = []
    for query_id, count in query_counts:
        for index in range(count):
            thread = threading.Thread(
                target=caller, args=(query_id, index), daemon=True
            )
            thread.start()
            threads.append(thread)
    for thread in threads:
        thread.join(timeout=20.0)
    alive = [index for index, thread in enumerate(threads) if thread.is_alive()]

    all_waits = [value for values in waits.values() for value in values]
    global_p99 = WaitStats.percentile(all_waits, 99)
    hot_p99 = WaitStats.percentile(waits["hot-query"], 99)
    final_reserved = broker.total_reserved_bytes
    passed = (
        not errors
        and not alive
        and len(grant_ids) == total_requests
        and final_reserved == 0
        and global_p99 <= config.p99_limit_ms
        and hot_p99 <= config.p99_limit_ms
    )
    return {
        "passed": passed,
        "requests": total_requests,
        "grants": len(grant_ids),
        "errors": errors,
        "alive_threads": len(alive),
        "global_wait_summary_ms": coordinator.wait_summary(),
        "global_p99_ms": round(global_p99, 3),
        "hot_query_p99_ms": round(hot_p99, 3),
        "hot_query_wait_count": len(waits["hot-query"]),
        "max_queue_depth": coordinator.max_queue_depth,
        "queue_snapshot": coordinator.queue_snapshot(),
        "final_reserved_bytes": final_reserved,
        "p99_limit_ms": config.p99_limit_ms,
    }


def run_duplicate_reservation_check(
    coordinator: FairMemoryCoordinator, config: AcceptanceConfig
) -> Dict[str, Any]:
    caller_count = config.duplicate_callers
    barrier = threading.Barrier(caller_count)
    grant_ids: List[str] = []
    errors: List[str] = []
    state_lock = threading.Lock()
    request = ReservationRequest(
        query_id="duplicate-probe-query",
        operator_id="idempotent-hash-operator",
        worker_id="shared-retry-worker",
        requested_bytes=config.duplicate_request_bytes,
        idempotency_key="duplicate-probe-stable-reservation-key",
    )

    def caller() -> None:
        try:
            barrier.wait(timeout=5.0)
            grant = coordinator.acquire(request, timeout=5.0)
            with state_lock:
                grant_ids.append(grant.grant_id)
        except BaseException as exc:  # pragma: no cover - recorded by harness
            with state_lock:
                errors.append("%s: %r" % (type(exc).__name__, exc))

    threads = [threading.Thread(target=caller, daemon=True) for _ in range(caller_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)

    unique_grants = sorted(set(grant_ids))
    reserved_during = coordinator.broker.query_reserved_bytes(request.query_id)
    if unique_grants:
        coordinator.release(unique_grants[0], reason="duplicate probe cleanup")
    passed = (
        not errors
        and len(grant_ids) == caller_count
        and len(unique_grants) == 1
        and reserved_during == config.duplicate_request_bytes
    )
    return {
        "passed": passed,
        "callers": caller_count,
        "grant_ids": unique_grants,
        "unique_grant_count": len(unique_grants),
        "reserved_bytes_during_burst": reserved_during,
        "expected_reserved_bytes": config.duplicate_request_bytes,
        "errors": errors,
    }


@dataclass
class QueryScenario:
    workload: JoinWorkload
    workers: int
    crash_worker_id: Optional[str] = None
    crash_partition_id: Optional[int] = None
    cancel_after_grant: bool = False
    cancel_delay_seconds: float = 0.0
    partition_delay_seconds: float = 0.0


def build_scenarios(config: AcceptanceConfig) -> List[QueryScenario]:
    hot_semi = generate_workload(
        "hot-semi-query",
        "semi_join",
        config.main_rows,
        config.main_right_rows,
        distinct_keys=config.main_distinct_keys,
        hot_left_fraction=0.32,
        hot_right_fraction=0.42,
        partitions=8,
        seed=7242211,
    )
    hot_anti = generate_workload(
        "hot-anti-query",
        "anti_join",
        config.main_rows,
        config.main_right_rows,
        distinct_keys=config.main_distinct_keys,
        hot_left_fraction=0.30,
        hot_right_fraction=0.40,
        partitions=8,
        seed=7242212,
    )
    normal_semi = generate_workload(
        "normal-semi-query",
        "semi_join",
        config.main_rows,
        config.main_right_rows,
        distinct_keys=config.main_distinct_keys * 2,
        hot_left_fraction=0.02,
        hot_right_fraction=0.03,
        partitions=8,
        seed=7242213,
    )
    normal_anti = generate_workload(
        "normal-anti-query",
        "anti_join",
        config.main_rows,
        config.main_right_rows,
        distinct_keys=config.main_distinct_keys * 2,
        hot_left_fraction=0.02,
        hot_right_fraction=0.03,
        partitions=8,
        seed=7242214,
    )
    cancelled = generate_workload(
        "cancelled-query",
        "anti_join",
        config.cancel_rows,
        config.cancel_rows,
        distinct_keys=config.cancel_distinct_keys,
        hot_left_fraction=0.12,
        hot_right_fraction=0.18,
        partitions=8,
        seed=7242215,
    )
    return [
        QueryScenario(
            hot_semi,
            workers=4,
            crash_worker_id="hot-semi-query-worker-0",
            crash_partition_id=0,
        ),
        QueryScenario(hot_anti, workers=3),
        QueryScenario(normal_semi, workers=3),
        QueryScenario(normal_anti, workers=2),
        QueryScenario(
            cancelled,
            workers=2,
            cancel_after_grant=True,
            cancel_delay_seconds=config.cancel_delay_seconds,
            partition_delay_seconds=config.partition_delay_seconds,
        ),
    ]


def run_query_scenario(
    scenario: QueryScenario,
    coordinator: FairMemoryCoordinator,
    counters: AcceptanceCounters,
    spill_directory: str,
    config: AcceptanceConfig,
) -> Dict[str, Any]:
    workload = scenario.workload
    query_id = workload.query_id
    operator_id = "hash-%s-operator" % workload.kind
    partition_count = workload.partitions
    left_buckets = workload.partition_rows(workload.left)
    right_buckets = workload.partition_rows(workload.right)
    assignments = {
        worker_index: [
            partition_id
            for partition_id in range(partition_count)
            if partition_id % scenario.workers == worker_index
        ]
        for worker_index in range(scenario.workers)
    }
    first_grant = threading.Event()
    worker_outcomes: List[Dict[str, Any]] = []
    outcome_lock = threading.Lock()

    def run_worker_slot(worker_index: int) -> None:
        worker_id = "%s-worker-%d" % (query_id, worker_index)
        assigned = assignments[worker_index]
        attempt = 1
        current_grant_id: Optional[str] = None
        crashed_grant_id: Optional[str] = None
        lease_reused = False
        partition_executions: List[Any] = []

        while True:
            try:
                for partition_id in assigned:
                    if coordinator.is_cancelled(query_id):
                        raise QueryCancelledError("query cancelled before partition")
                    if scenario.partition_delay_seconds:
                        time.sleep(scenario.partition_delay_seconds)

                    request = ReservationRequest(
                        query_id=query_id,
                        operator_id=operator_id,
                        worker_id=worker_id,
                        requested_bytes=config.initial_grant_bytes,
                        idempotency_key="\x1f".join(
                            [
                                query_id,
                                operator_id,
                                worker_id,
                                "partition",
                                str(partition_id),
                            ]
                        ),
                        attempt=attempt,
                    )
                    grant = coordinator.acquire(
                        request, timeout=config.query_join_timeout_seconds
                    )
                    current_grant_id = grant.grant_id
                    if crashed_grant_id is not None and grant.grant_id == crashed_grant_id:
                        lease_reused = True
                        counters.increment("lease_reuse")
                    first_grant.set()

                    stats = ExecutionStats()

                    def grow_callback(
                        desired_bytes: int, grant_id: str = grant.grant_id
                    ) -> Optional[int]:
                        return coordinator.expand_grant(
                            grant_id,
                            min(desired_bytes, config.max_partition_grant_bytes),
                            timeout=5.0,
                        )

                    inject_crash = (
                        scenario.crash_worker_id == worker_id
                        and scenario.crash_partition_id == partition_id
                        and attempt == 1
                    )
                    try:
                        partition = execute_partition(
                            workload,
                            partition_id,
                            left_buckets[partition_id],
                            right_buckets[partition_id],
                            grant.granted_bytes,
                            cost_model=CostModel(),
                            stats=stats,
                            spill_directory=spill_directory,
                            use_spill=True,
                            grow_callback=grow_callback,
                            inject_crash=inject_crash,
                            cancel_check=lambda: coordinator.is_cancelled(query_id),
                        )
                    except WorkerCrashedError:
                        raise
                    except Exception:
                        coordinator.release(
                            grant.grant_id, reason="partition execution error cleanup"
                        )
                        raise
                    else:
                        coordinator.release(
                            grant.grant_id, reason="partition complete"
                        )
                    partition_executions.append(partition)

                with outcome_lock:
                    worker_outcomes.append(
                        {
                            "worker_id": worker_id,
                            "ok": True,
                            "cancelled": False,
                            "attempts": attempt,
                            "lease_reused": lease_reused,
                            "partitions": partition_executions,
                            "error": None,
                        }
                    )
                return
            except WorkerCrashedError:
                counters.increment("crashes")
                reaped = coordinator.reap_worker(
                    worker_id, reason="injected acceptance worker crash"
                )
                counters.increment("restarts")
                counters.increment("reclaimed_bytes", int(reaped["reclaimed_bytes"]))
                crashed_grant_id = current_grant_id
                if attempt >= 2:
                    with outcome_lock:
                        worker_outcomes.append(
                            {
                                "worker_id": worker_id,
                                "ok": False,
                                "cancelled": False,
                                "attempts": attempt,
                                "lease_reused": lease_reused,
                                "partitions": partition_executions,
                                "error": "worker crashed repeatedly",
                            }
                        )
                    return
                attempt += 1
                continue
            except QueryCancelledError as exc:
                with outcome_lock:
                    worker_outcomes.append(
                        {
                            "worker_id": worker_id,
                            "ok": True,
                            "cancelled": True,
                            "attempts": attempt,
                            "lease_reused": lease_reused,
                            "partitions": partition_executions,
                            "error": str(exc),
                        }
                    )
                return
            except Exception as exc:
                with outcome_lock:
                    worker_outcomes.append(
                        {
                            "worker_id": worker_id,
                            "ok": False,
                            "cancelled": False,
                            "attempts": attempt,
                            "lease_reused": lease_reused,
                            "partitions": partition_executions,
                            "error": "%s: %r" % (type(exc).__name__, exc),
                        }
                    )
                return

    threads = [
        threading.Thread(
            target=run_worker_slot, args=(worker_index,), daemon=True
        )
        for worker_index in range(scenario.workers)
    ]
    for thread in threads:
        thread.start()

    cancellation_requested = False
    if scenario.cancel_after_grant:
        if first_grant.wait(timeout=config.query_join_timeout_seconds):
            time.sleep(scenario.cancel_delay_seconds)
            coordinator.cancel_query(query_id, reason="acceptance cancellation")
            cancellation_requested = True
        else:
            cancellation_requested = True
            coordinator.cancel_query(query_id, reason="cancel timeout fallback")

    for thread in threads:
        thread.join(timeout=config.query_join_timeout_seconds)
    alive_workers = sum(1 for thread in threads if thread.is_alive())

    outputs: Dict[int, List[int]] = {}
    aggregate = ExecutionStats()
    worker_errors: List[str] = []
    lease_reused = False
    worker_restarts = 0
    for outcome in worker_outcomes:
        lease_reused = lease_reused or bool(outcome.get("lease_reused"))
        worker_restarts += max(0, int(outcome.get("attempts", 1)) - 1)
        if outcome.get("error") and not outcome.get("cancelled"):
            worker_errors.append("%s: %s" % (outcome["worker_id"], outcome["error"]))
        for partition in outcome.get("partitions", []):
            outputs[partition.partition_id] = list(partition.output_row_ids)
            aggregate.merge(partition.stats)

    actual_row_ids = sorted(
        row_id for output in outputs.values() for row_id in output
    )
    expected_row_ids = sorted(workload.expected_left_row_ids())
    result_matches = actual_row_ids == expected_row_ids
    cancelled = coordinator.is_cancelled(query_id)
    active_grants_after = coordinator.broker.active_grants(query_id)

    if cancelled:
        status = "cancelled"
        counters.increment("cancelled_queries")
    elif alive_workers or worker_errors or not result_matches:
        status = "failed"
        counters.increment("failed_queries")
        if not result_matches:
            counters.increment(
                "result_errors",
                len(set(expected_row_ids) ^ set(actual_row_ids)),
            )
    else:
        status = "completed"
        counters.increment("completed_queries")

    return {
        "query_id": query_id,
        "kind": workload.kind,
        "status": status,
        "workers": scenario.workers,
        "partitions": partition_count,
        "cancellation_requested": cancellation_requested,
        "cancelled": cancelled,
        "alive_workers_after_join": alive_workers,
        "result_rows": len(actual_row_ids),
        "expected_rows": len(expected_row_ids),
        "result_matches": result_matches,
        "worker_errors": worker_errors,
        "crash_worker": scenario.crash_worker_id,
        "crash_partition": scenario.crash_partition_id,
        "worker_restarts_reported": worker_restarts,
        "lease_reused": lease_reused,
        "active_grants_after": len(active_grants_after),
        "spill_rows": aggregate.spill_rows,
        "spill_bytes": aggregate.spill_bytes,
        "hash_growth_events": aggregate.growth_count,
        "execution_wall_seconds": round(aggregate.wall_seconds, 6),
    }


def run_acceptance(config: Optional[AcceptanceConfig] = None) -> Dict[str, Any]:
    selected_config = config or AcceptanceConfig.from_profile("quick")
    started_at = time.perf_counter()
    counters = AcceptanceCounters()

    with tempfile.TemporaryDirectory(prefix="mr-acceptance-") as temporary_directory:
        spill_directory = os.path.join(temporary_directory, "spill")
        os.makedirs(spill_directory, exist_ok=True)

        broker = ReservationBroker(
            selected_config.global_budget_bytes,
            query_limit_bytes=selected_config.query_limit_bytes,
        )
        coordinator = FairMemoryCoordinator(broker)

        duplicate_check = run_duplicate_reservation_check(coordinator, selected_config)
        queue_check = run_queue_fairness_check(selected_config)
        scenarios = build_scenarios(selected_config)

        query_results: List[Dict[str, Any]] = []
        query_threads: List[threading.Thread] = []
        results_lock = threading.Lock()

        def run_driver(scenario: QueryScenario) -> None:
            result = run_query_scenario(
                scenario,
                coordinator,
                counters,
                spill_directory,
                selected_config,
            )
            with results_lock:
                query_results.append(result)

        for scenario in scenarios:
            thread = threading.Thread(
                target=run_driver, args=(scenario,), daemon=True
            )
            thread.start()
            query_threads.append(thread)
        for thread in query_threads:
            thread.join(timeout=selected_config.query_join_timeout_seconds + 30)
        driver_alive = sum(1 for thread in query_threads if thread.is_alive())

        benchmark = throughput_benchmark(
            rows_per_side=selected_config.benchmark_rows,
            distinct_keys=selected_config.benchmark_distinct_keys,
            spill_directory=spill_directory,
        )

        active_grants = broker.active_grants()
        active_reserved_sum = sum(grant.granted_bytes for grant in active_grants)
        ledger_consistent = (
            broker.total_reserved_bytes == active_reserved_sum
            and broker.total_reserved_bytes <= broker.budget.total_bytes
        )
        all_leases_released = broker.total_reserved_bytes == 0 and not active_grants
        if not ledger_consistent:
            counters.increment("budget_violations")

        counters_snapshot = counters.snapshot()
        completed_queries = [
            result for result in query_results if result["status"] == "completed"
        ]
        cancelled_queries = [
            result for result in query_results if result["status"] == "cancelled"
        ]
        crash_query = next(
            (
                result
                for result in query_results
                if result["query_id"] == "hot-semi-query"
            ),
            None,
        )
        cancel_query = next(
            (
                result
                for result in query_results
                if result["query_id"] == "cancelled-query"
            ),
            None,
        )

        crash_recovery_ok = bool(
            counters_snapshot["crashes"] >= 1
            and counters_snapshot["restarts"] >= 1
            and counters_snapshot["reclaimed_bytes"] > 0
            and counters_snapshot["lease_reuse"] >= 1
            and crash_query is not None
            and crash_query["status"] == "completed"
            and crash_query["result_matches"]
        )
        cancellation_ok = bool(
            cancel_query is not None
            and cancel_query["status"] == "cancelled"
            and cancel_query["active_grants_after"] == 0
            and broker.active_grants("cancelled-query") == []
            and len(cancelled_queries) == 1
        )
        completion_ok = (
            driver_alive == 0
            and len(completed_queries) == len(scenarios) - 1
            and all(result["result_matches"] for result in completed_queries)
            and all(not result["worker_errors"] for result in completed_queries)
        )
        overcommit_ok = (
            counters_snapshot["budget_violations"] == 0
            and ledger_consistent
            and all_leases_released
        )
        result_correctness_ok = counters_snapshot["result_errors"] == 0 and all(
            result["result_matches"]
            for result in query_results
            if result["status"] == "completed"
        )

        checks = [
            {
                "name": "zero_query_result_errors",
                "ok": result_correctness_ok,
                "detail": "result_errors=%d; completed=%d"
                % (counters_snapshot["result_errors"], len(completed_queries)),
            },
            {
                "name": "zero_over_budget_allocation",
                "ok": overcommit_ok,
                "detail": "reserved=%d active_grants=%d ledger_consistent=%s"
                % (
                    broker.total_reserved_bytes,
                    len(active_grants),
                    ledger_consistent,
                ),
            },
            {
                "name": "multi_query_completion",
                "ok": completion_ok,
                "detail": "completed=%d cancelled=%d driver_alive=%d"
                % (len(completed_queries), len(cancelled_queries), driver_alive),
            },
            {
                "name": "cancellation_isolation",
                "ok": cancellation_ok,
                "detail": "cancelled-query active grants after cleanup=%s"
                % (
                    cancel_query["active_grants_after"]
                    if cancel_query
                    else "missing",
                ),
            },
            {
                "name": "worker_crash_lease_recovery",
                "ok": crash_recovery_ok,
                "detail": "crashes=%d restarts=%d reclaimed_bytes=%d lease_reuse=%d"
                % (
                    counters_snapshot["crashes"],
                    counters_snapshot["restarts"],
                    counters_snapshot["reclaimed_bytes"],
                    counters_snapshot["lease_reuse"],
                ),
            },
            {
                "name": "duplicate_reservation_idempotency",
                "ok": bool(duplicate_check["passed"]),
                "detail": "unique_grants=%d during_burst=%d"
                % (
                    duplicate_check["unique_grant_count"],
                    duplicate_check["reserved_bytes_during_burst"],
                ),
            },
            {
                "name": "queue_p99_bounded_fair",
                "ok": bool(queue_check["passed"]),
                "detail": "global_p99=%.3fms hot_p99=%.3fms limit=%.1fms"
                % (
                    queue_check["global_p99_ms"],
                    queue_check["hot_query_p99_ms"],
                    selected_config.p99_limit_ms,
                ),
            },
            {
                "name": "skew_spill_throughput_within_15_percent",
                "ok": bool(benchmark["passed"]),
                "detail": "modeled_drop=%.3f%% observed_wall_drop=%.3f%% limit=%.1f%%"
                % (
                    benchmark["modeled_throughput_drop_percent"],
                    benchmark["observed_wall_drop_percent"],
                    selected_config.throughput_limit_percent,
                ),
            },
        ]
        passed = all(check["ok"] for check in checks)

        report: Dict[str, Any] = {
            "schema_version": 1,
            "profile": selected_config.profile,
            "passed": passed,
            "wall_seconds": round(time.perf_counter() - started_at, 6),
            "thresholds": {
                "result_errors": 0,
                "over_budget_allocations": 0,
                "queue_p99_ms_max": selected_config.p99_limit_ms,
                "skew_spill_throughput_drop_percent_max": selected_config.throughput_limit_percent,
            },
            "counters": counters_snapshot,
            "checks": checks,
            "duplicate_reservation_check": duplicate_check,
            "queue_fairness_check": queue_check,
            "main_coordinator_wait_ms": coordinator.wait_summary(),
            "queries": sorted(query_results, key=lambda item: item["query_id"]),
            "throughput_benchmark": benchmark,
            "ledger": {
                "total_budget_bytes": broker.budget.total_bytes,
                "reserved_bytes": broker.total_reserved_bytes,
                "active_grants": len(active_grants),
                "active_reserved_sum_bytes": active_reserved_sum,
                "consistent": ledger_consistent,
            },
        }
        return report


def format_summary(report: Dict[str, Any]) -> str:
    lines = [
        "Memory reservation acceptance: %s"
        % ("PASS" if report.get("passed") else "FAIL"),
        "profile=%s wall_seconds=%s" % (report.get("profile"), report.get("wall_seconds")),
    ]
    for check in report.get("checks", []):
        marker = "OK" if check.get("ok") else "FAIL"
        lines.append("[%s] %s | %s" % (marker, check["name"], check["detail"]))
    queue = report.get("queue_fairness_check", {})
    benchmark = report.get("throughput_benchmark", {})
    lines.append(
        "Queue P99 global=%s ms hot=%s ms; max depth=%s"
        % (
            queue.get("global_p99_ms"),
            queue.get("hot_query_p99_ms"),
            queue.get("max_queue_depth"),
        )
    )
    lines.append(
        "Skew spill modeled throughput drop=%s%%; observed wall drop=%s%%; spill_rows=%s"
        % (
            benchmark.get("modeled_throughput_drop_percent"),
            benchmark.get("observed_wall_drop_percent"),
            benchmark.get("spill_rows"),
        )
    )
    lines.append(
        "Counters: %s" % json.dumps(report.get("counters", {}), ensure_ascii=False, sort_keys=True)
    )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m memory_reservation.acceptance",
        description="Run the concurrent memory-reservation acceptance harness.",
    )
    parser.add_argument(
        "--profile", choices=("test", "quick", "full"), default="quick"
    )
    parser.add_argument("--json", dest="json_path", default="")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="return a non-zero exit code when any acceptance check fails.",
    )
    args = parser.parse_args(argv)

    report = run_acceptance(AcceptanceConfig.from_profile(args.profile))
    print(format_summary(report))
    if args.json_path:
        with open(args.json_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        print("JSON report written to %s" % args.json_path)
    if args.strict and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
