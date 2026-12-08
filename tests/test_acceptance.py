"""Tests for the concurrent memory-reservation acceptance harness."""

import json
import os
import tempfile
import threading
import unittest

from memory_reservation.acceptance import (
    AcceptanceConfig,
    main as acceptance_main,
    run_acceptance,
    run_queue_fairness_check,
)
from memory_reservation.broker import ReservationBroker
from memory_reservation.coordinator import (
    FairMemoryCoordinator,
    QueryCancelledError,
)
from memory_reservation.join_engine import (
    generate_workload,
    run_sequential_join,
    throughput_benchmark,
)
from memory_reservation.models import ReservationRequest


MIB = 1024 * 1024


class JoinEngineCorrectnessTests(unittest.TestCase):
    def test_semi_and_anti_results_match_reference_with_spill(self):
        with tempfile.TemporaryDirectory(prefix="mr-test-spill-") as directory:
            for kind, seed in (("semi_join", 724301), ("anti_join", 724302)):
                workload = generate_workload(
                    "correctness-%s" % kind,
                    kind,
                    900,
                    900,
                    distinct_keys=90,
                    hot_left_fraction=0.40,
                    hot_right_fraction=0.50,
                    partitions=8,
                    seed=seed,
                )
                expected = sorted(workload.expected_left_row_ids())
                baseline = run_sequential_join(
                    workload, optimized=False, spill_directory=directory
                )
                optimized = run_sequential_join(
                    workload, optimized=True, spill_directory=directory
                )
                self.assertEqual(baseline.row_ids, expected)
                self.assertEqual(optimized.row_ids, expected)
                self.assertGreater(optimized.stats.spill_rows, 0)

    def test_modeled_skew_spill_overhead_is_within_contract(self):
        with tempfile.TemporaryDirectory(prefix="mr-test-bench-") as directory:
            report = throughput_benchmark(
                rows_per_side=1400,
                distinct_keys=140,
                spill_directory=directory,
            )
            self.assertTrue(report["result_matches"])
            self.assertTrue(report["passed"])
            self.assertLessEqual(
                report["modeled_throughput_drop_percent"], 15.0
            )


class CoordinatorConcurrencyTests(unittest.TestCase):
    def test_concurrent_same_stable_key_creates_one_ledger_grant(self):
        broker = ReservationBroker(1 * MIB)
        coordinator = FairMemoryCoordinator(broker)
        request = ReservationRequest(
            query_id="dup-query",
            operator_id="hash-join",
            worker_id="shared-worker",
            requested_bytes=1024,
            idempotency_key="same-stable-reservation",
        )
        callers = 8
        barrier = threading.Barrier(callers)
        grant_ids = []
        errors = []
        lock = threading.Lock()

        def call() -> None:
            try:
                barrier.wait(timeout=5)
                grant = coordinator.acquire(request, timeout=5)
                with lock:
                    grant_ids.append(grant.grant_id)
            except Exception as exc:  # pragma: no cover - test failure path
                with lock:
                    errors.append(repr(exc))

        threads = [threading.Thread(target=call) for _ in range(callers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertEqual(errors, [])
        self.assertEqual(len(grant_ids), callers)
        self.assertEqual(set(grant_ids), {grant_ids[0]})
        self.assertEqual(broker.total_reserved_bytes, 1024)
        coordinator.release(grant_ids[0])
        self.assertEqual(broker.total_reserved_bytes, 0)

    def test_crash_reaps_lease_and_restart_reuses_stable_grant(self):
        broker = ReservationBroker(1 * MIB)
        coordinator = FairMemoryCoordinator(broker)
        request = ReservationRequest(
            query_id="crash-query",
            operator_id="hash-join",
            worker_id="crash-worker",
            requested_bytes=2048,
            idempotency_key="crash-worker-partition-0",
        )
        first = coordinator.acquire(request)
        reaped = coordinator.reap_worker("crash-worker", "simulated crash")

        self.assertEqual(reaped["reclaimed_bytes"], 2048)
        self.assertEqual(broker.total_reserved_bytes, 0)
        self.assertFalse(first.active)

        restarted = coordinator.acquire(request)
        self.assertEqual(restarted.grant_id, first.grant_id)
        self.assertTrue(restarted.active)
        self.assertEqual(broker.total_reserved_bytes, 2048)
        coordinator.release(restarted.grant_id)
        self.assertEqual(broker.total_reserved_bytes, 0)

    def test_cancel_query_releases_only_target_and_blocks_new_waiters(self):
        broker = ReservationBroker(1 * MIB)
        coordinator = FairMemoryCoordinator(broker)
        target = coordinator.acquire(
            ReservationRequest(
                "cancel-q",
                "hash-join",
                "worker-1",
                1024,
                idempotency_key="cancel-q-key",
            )
        )
        other = coordinator.acquire(
            ReservationRequest(
                "other-q",
                "hash-join",
                "worker-1",
                1024,
                idempotency_key="other-q-key",
            )
        )

        cancelled = coordinator.cancel_query("cancel-q", reason="test cancel")
        self.assertEqual(len(cancelled), 1)
        self.assertFalse(target.active)
        self.assertTrue(other.active)
        self.assertEqual(broker.active_grants("other-q"), [other])

        with self.assertRaises(QueryCancelledError):
            coordinator.acquire(
                ReservationRequest(
                    "cancel-q",
                    "hash-join",
                    "worker-2",
                    512,
                    idempotency_key="cancel-q-new-key",
                ),
                timeout=0.1,
            )

        coordinator.release(other.grant_id)
        self.assertEqual(broker.total_reserved_bytes, 0)


class AcceptanceHarnessTests(unittest.TestCase):
    def test_queue_fairness_check_passes_under_hot_query(self):
        report = run_queue_fairness_check(AcceptanceConfig.from_profile("test"))
        self.assertTrue(report["passed"], msg=json.dumps(report["errors"], ensure_ascii=False))
        self.assertEqual(report["final_reserved_bytes"], 0)
        self.assertLessEqual(report["hot_query_p99_ms"], 1000.0)

    def test_full_test_profile_report_satisfies_all_contracts(self):
        report = run_acceptance(AcceptanceConfig.from_profile("test"))
        if not report["passed"]:
            self.fail(json.dumps(report["checks"], ensure_ascii=False, indent=2))

        counters = report["counters"]
        self.assertEqual(counters["result_errors"], 0)
        self.assertEqual(counters["budget_violations"], 0)
        self.assertEqual(counters["completed_queries"], 4)
        self.assertEqual(counters["cancelled_queries"], 1)
        self.assertGreaterEqual(counters["crashes"], 1)
        self.assertGreaterEqual(counters["restarts"], 1)
        self.assertGreaterEqual(counters["lease_reuse"], 1)
        self.assertEqual(report["ledger"]["reserved_bytes"], 0)
        self.assertEqual(report["ledger"]["active_grants"], 0)
        self.assertLessEqual(
            report["queue_fairness_check"]["hot_query_p99_ms"], 1000.0
        )
        self.assertLessEqual(
            report["throughput_benchmark"]["modeled_throughput_drop_percent"], 15.0
        )
        for query in report["queries"]:
            if query["status"] == "completed":
                self.assertTrue(query["result_matches"], msg=query["query_id"])
                self.assertEqual(query["active_grants_after"], 0)

    def test_cli_json_and_strict_exit_code(self):
        with tempfile.TemporaryDirectory(prefix="mr-cli-test-") as directory:
            report_path = os.path.join(directory, "acceptance.json")
            exit_code = acceptance_main(
                ["--profile", "test", "--json", report_path, "--strict"]
            )
            self.assertEqual(exit_code, 0)
            with open(report_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()
