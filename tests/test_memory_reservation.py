import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import memory_reservation as mr
from memory_reservation import (
    ActionType,
    CancellationEvent,
    Decision,
    KeyStatistics,
    MemorySample,
    OperatorSpec,
    RecoveryPolicy,
    ReservationRequest,
    ReservationStatus,
    WorkerState,
)
from memory_reservation.recoverer import build_recovery_plan


MIB = 1024 * 1024
QUERY_ID = "query-semi-72422"
OPERATOR_ID = "hash-semi-join-1"


def skew_statistics():
    return KeyStatistics(
        estimated_distinct_keys=100_000,
        estimated_duplicate_keys=10_000,
        actual_distinct_keys=100_000,
        actual_duplicate_keys=5_000_000,
        max_key_frequency=1_000_000,
        estimated_max_key_frequency=1_000,
    )


def low_statistics():
    return KeyStatistics(
        estimated_distinct_keys=10_000,
        estimated_duplicate_keys=100,
        actual_distinct_keys=9_000,
        actual_duplicate_keys=80,
    )


def operator(kind="semi_join", operator_id=OPERATOR_ID):
    return OperatorSpec(
        operator_id=operator_id,
        kind=kind,
        query_id=QUERY_ID,
        key_size_bytes=8,
        hash_entry_overhead_bytes=32,
        payload_bytes_per_key=0,
        duplicate_chain_bytes=16,
    )


def worker(worker_id, reserved_mib=16, attempt=1, grant_id=None, updated_at=None,
           idempotency_key=None):
    return WorkerState(
        worker_id=worker_id,
        query_id=QUERY_ID,
        operator_id=OPERATOR_ID,
        reserved_bytes=reserved_mib * MIB,
        actual_bytes=reserved_mib * MIB,
        attempt=attempt,
        status="running",
        grant_id=grant_id,
        updated_at=updated_at,
        idempotency_key=idempotency_key,
    )


class ReservationBrokerTests(unittest.TestCase):
    def test_same_worker_retry_replays_one_grant(self):
        broker = mr.ReservationBroker(100 * MIB)
        request = ReservationRequest(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="worker-1",
            requested_bytes=20 * MIB,
        )

        first = broker.reserve(request)
        retry = broker.reserve(request)
        parallel_worker = broker.reserve(
            ReservationRequest(
                query_id=QUERY_ID,
                operator_id=OPERATOR_ID,
                worker_id="worker-2",
                requested_bytes=20 * MIB,
            )
        )

        self.assertEqual(first.status, ReservationStatus.CREATED)
        self.assertEqual(retry.status, ReservationStatus.IDEMPOTENT_REPLAY)
        self.assertEqual(retry.grant.grant_id, first.grant.grant_id)
        self.assertEqual(parallel_worker.status, ReservationStatus.CREATED)
        self.assertEqual(broker.total_reserved_bytes, 40 * MIB)
        self.assertEqual(len(broker.active_grants(QUERY_ID)), 2)

        broker.release(first.grant.grant_id)
        replayed_after_release = broker.reserve(request)

        self.assertEqual(replayed_after_release.status, ReservationStatus.REACTIVATED)
        self.assertEqual(replayed_after_release.grant.grant_id, first.grant.grant_id)
        self.assertEqual(broker.total_reserved_bytes, 40 * MIB)
        self.assertEqual(len(broker.active_grants(QUERY_ID)), 2)

    def test_concurrent_retries_share_one_grant(self):
        broker = mr.ReservationBroker(100 * MIB)
        request = ReservationRequest(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="worker-retry",
            requested_bytes=20 * MIB,
            idempotency_key="stable-retry-key",
        )

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: broker.reserve(request), range(24)))

        created = [result for result in results if result.status == ReservationStatus.CREATED]
        grant_ids = {result.grant.grant_id for result in results if result.grant is not None}

        self.assertEqual(len(created), 1)
        self.assertEqual(grant_ids, {"grant-000001"})
        self.assertEqual(broker.total_reserved_bytes, 20 * MIB)
        self.assertEqual(len(broker.active_grants(QUERY_ID)), 1)

    def test_budget_and_query_limits_deny_without_reserving(self):
        broker = mr.ReservationBroker(10 * MIB)
        accepted = broker.reserve(
            ReservationRequest(QUERY_ID, OPERATOR_ID, "w1", 8 * MIB)
        )
        denied_global = broker.reserve(
            ReservationRequest(QUERY_ID, OPERATOR_ID, "w2", 3 * MIB)
        )

        self.assertTrue(accepted.accepted)
        self.assertEqual(denied_global.status, ReservationStatus.DENIED_BUDGET)
        self.assertIsNone(denied_global.grant)
        self.assertEqual(broker.total_reserved_bytes, 8 * MIB)
        self.assertEqual(broker.available_bytes, 2 * MIB)

        query_limited = mr.ReservationBroker(
            budget=100 * MIB, query_limit_bytes=25 * MIB
        )
        query_limited.reserve(ReservationRequest(QUERY_ID, OPERATOR_ID, "w1", 20 * MIB))
        denied_query = query_limited.reserve(
            ReservationRequest(QUERY_ID, OPERATOR_ID, "w2", 10 * MIB)
        )
        self.assertEqual(denied_query.status, ReservationStatus.DENIED_BUDGET)
        self.assertEqual(query_limited.query_reserved_bytes(QUERY_ID), 20 * MIB)


class SkewRecoveryTests(unittest.TestCase):
    def test_severe_skew_scales_up_when_budget_allows(self):
        broker = mr.ReservationBroker(1024 * MIB)
        grant_result = broker.reserve(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="coordinator",
            requested_bytes=128 * MIB,
            idempotency_key="current-grant",
        )
        recoverer = mr.QueryRecoverer(broker=broker)

        plan = recoverer.plan(
            operator("semi_join"),
            skew_statistics(),
            [worker("w1"), worker("w2"), worker("w3"), worker("w4")],
            grant_result.grant,
            MemorySample(180 * MIB),
        )

        self.assertEqual(plan.decision, Decision.SCALE_UP)
        self.assertTrue(plan.safe_budget.skew_detected)
        self.assertEqual(plan.safe_budget.projected_required_bytes, 198 * MIB)
        self.assertEqual(plan.safe_budget.recommended_grant_bytes, 198 * MIB)
        scale_actions = plan.actions_of_type(ActionType.SCALE_UP)
        self.assertEqual(len(scale_actions), 1)
        self.assertEqual(scale_actions[0].bytes_after, 198 * MIB)
        self.assertEqual(scale_actions[0].target_id, grant_result.grant.grant_id)
        self.assertTrue(any("duplicate keys grew" in warning for warning in plan.warnings))

        recoverer.apply_plan(plan)
        self.assertEqual(broker.grant(grant_result.grant.grant_id).granted_bytes, 198 * MIB)
        self.assertEqual(broker.total_reserved_bytes, 198 * MIB)

    def test_severe_skew_spills_when_safe_budget_is_insufficient(self):
        broker = mr.ReservationBroker(256 * MIB)
        other = broker.reserve(
            query_id="other-query",
            operator_id="other-operator",
            worker_id="other-worker",
            requested_bytes=128 * MIB,
            idempotency_key="other-grant",
        )
        target = broker.reserve(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="coordinator",
            requested_bytes=64 * MIB,
            idempotency_key="target-grant",
        )
        policy = RecoveryPolicy(spill_target_partition_bytes=32 * MIB)
        recoverer = mr.QueryRecoverer(broker=broker, policy=policy)

        plan = recoverer.plan(
            operator("anti_join"),
            skew_statistics(),
            [worker("w1"), worker("w2"), worker("w3"), worker("w4")],
            target.grant,
            MemorySample(200 * MIB),
        )

        self.assertEqual(plan.decision, Decision.SPILL)
        self.assertEqual(len(plan.spill_queries), 1)
        spill = plan.spill_queries[0]
        self.assertEqual(spill.operator_kind, mr.OperatorKind.ANTI_JOIN)
        self.assertEqual(spill.safe_budget_bytes, 128 * MIB)
        self.assertEqual(spill.spill_bytes, 92 * MIB)
        self.assertEqual(spill.spill_partitions, 3)
        self.assertEqual(plan.safe_budget.recommended_grant_bytes, 128 * MIB)
        self.assertEqual(plan.action_types()[-1], ActionType.SPILL)

        recoverer.apply_plan(plan)
        self.assertEqual(broker.total_reserved_bytes, 256 * MIB)
        self.assertEqual(broker.available_bytes, 0)
        self.assertEqual(broker.grant(target.grant.grant_id).granted_bytes, 128 * MIB)
        self.assertEqual(broker.grant(other.grant.grant_id).granted_bytes, 128 * MIB)
        records = broker.spill_records(QUERY_ID)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["spill_bytes"], 92 * MIB)
        self.assertEqual(records[0]["spill_partitions"], 3)

    def test_duplicate_statistics_contribute_conservative_hash_requirement(self):
        statistics = KeyStatistics(
            estimated_distinct_keys=1,
            estimated_duplicate_keys=10,
            actual_distinct_keys=1,
            actual_duplicate_keys=10_000_000,
            max_key_frequency=10_000_000,
        )
        required = mr.estimate_hash_memory(operator(), statistics)
        self.assertGreater(required, 150 * MIB)
        self.assertGreater(statistics.duplicate_growth_ratio, 2.0)


class CancellationRecoveryTests(unittest.TestCase):
    def test_cancellation_releases_query_and_duplicate_reports(self):
        broker = mr.ReservationBroker(256 * MIB)
        first = broker.reserve(
            ReservationRequest(QUERY_ID, OPERATOR_ID, "w1", 40 * MIB)
        )
        second = broker.reserve(
            ReservationRequest(QUERY_ID, OPERATOR_ID, "w2", 40 * MIB)
        )
        workers = [
            worker("w1", reserved_mib=40, attempt=1, grant_id=first.grant.grant_id,
                   updated_at=1.0),
            worker("w1", reserved_mib=40, attempt=2, grant_id="missing-retry-grant",
                   updated_at=2.0),
            worker("w2", reserved_mib=40, attempt=1, grant_id=second.grant.grant_id,
                   updated_at=1.0),
        ]
        cancellation = CancellationEvent(
            cancelled=True, event_id="cancel-event-1", reason="user cancelled query"
        )
        recoverer = mr.QueryRecoverer(broker=broker)

        plan = recoverer.plan(
            operator(),
            low_statistics(),
            workers,
            first.grant,
            MemorySample(10 * MIB),
            cancellation,
        )

        self.assertEqual(plan.decision, Decision.CANCEL)
        self.assertEqual(plan.action_types(), [ActionType.CANCEL_QUERY])
        self.assertEqual(plan.actions[0].idempotency_key, "cancel-query:%s:cancel-event-1" % QUERY_ID)
        self.assertEqual(len(plan.duplicate_reservations), 1)
        self.assertEqual(plan.duplicate_reservations[0].duplicate_bytes, 40 * MIB)

        recoverer.apply_plan(plan)
        self.assertEqual(broker.query_reserved_bytes(QUERY_ID), 0)
        self.assertEqual(broker.total_reserved_bytes, 0)
        self.assertEqual(first.grant.state, mr.GrantState.CANCELLED)
        self.assertEqual(second.grant.state, mr.GrantState.CANCELLED)

        recoverer.apply_plan(plan)
        self.assertEqual(broker.total_reserved_bytes, 0)

    def test_threading_event_is_supported(self):
        broker = mr.ReservationBroker(128 * MIB)
        grant = broker.reserve(
            ReservationRequest(QUERY_ID, OPERATOR_ID, "w1", 32 * MIB)
        )
        cancelled_event = threading.Event()
        cancelled_event.set()

        cancelled_plan = build_recovery_plan(
            operator(),
            low_statistics(),
            [worker("w1", reserved_mib=32, grant_id=grant.grant.grant_id)],
            grant.grant,
            MemorySample(5 * MIB),
            cancelled_event,
            broker=broker,
        )
        self.assertEqual(cancelled_plan.decision, Decision.CANCEL)

        active_event = threading.Event()
        active_plan = build_recovery_plan(
            operator(),
            low_statistics(),
            [worker("w1", reserved_mib=32, grant_id=grant.grant.grant_id)],
            grant.grant,
            MemorySample(5 * MIB),
            active_event,
            broker=broker,
        )
        self.assertNotEqual(active_plan.decision, Decision.CANCEL)

    def test_cancellation_only_releases_target_query(self):
        broker = mr.ReservationBroker(256 * MIB)
        other = broker.reserve(
            query_id="other-query",
            operator_id="other-operator",
            worker_id="other-worker",
            requested_bytes=128 * MIB,
            idempotency_key="other-grant",
        )
        target = broker.reserve(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="target-worker",
            requested_bytes=64 * MIB,
            idempotency_key="target-grant",
        )
        recoverer = mr.QueryRecoverer(broker=broker)

        plan = recoverer.plan(
            operator(),
            low_statistics(),
            [worker("target-worker", reserved_mib=64, grant_id=target.grant.grant_id)],
            target.grant,
            MemorySample(10 * MIB),
            CancellationEvent(cancelled=True, reason="stop target"),
        )

        self.assertEqual(plan.decision, Decision.CANCEL)
        self.assertEqual(plan.safe_budget.other_query_reserved_bytes, 128 * MIB)
        self.assertEqual(plan.safe_budget.available_after_cleanup_bytes, 128 * MIB)

        recoverer.apply_plan(plan)
        self.assertEqual(broker.total_reserved_bytes, 128 * MIB)
        self.assertEqual(target.grant.state, mr.GrantState.CANCELLED)
        self.assertEqual(other.grant.state, mr.GrantState.ACTIVE)


class DuplicateRecoveryTests(unittest.TestCase):
    def test_recovered_duplicate_worker_lease_is_released_once(self):
        broker = mr.ReservationBroker(256 * MIB)
        first_attempt = broker.reserve(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="w1",
            requested_bytes=20 * MIB,
            idempotency_key="w1-attempt-1",
        )
        retry_attempt = broker.reserve(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="w1",
            requested_bytes=20 * MIB,
            idempotency_key="w1-attempt-2",
        )
        other_worker = broker.reserve(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="w2",
            requested_bytes=20 * MIB,
            idempotency_key="w2-stable",
        )
        workers = [
            worker("w1", 20, attempt=1, grant_id=first_attempt.grant.grant_id,
                   updated_at=1.0, idempotency_key="w1-attempt-1"),
            worker("w1", 20, attempt=2, grant_id=retry_attempt.grant.grant_id,
                   updated_at=2.0, idempotency_key="w1-attempt-2"),
            worker("w2", 20, attempt=1, grant_id=other_worker.grant.grant_id,
                   updated_at=1.0, idempotency_key="w2-stable"),
        ]
        recoverer = mr.QueryRecoverer(broker=broker)

        plan = recoverer.plan(
            operator(),
            low_statistics(),
            workers,
            retry_attempt.grant,
            MemorySample(10 * MIB),
        )

        self.assertEqual(plan.decision, Decision.SCALE_DOWN)
        self.assertEqual(len(plan.duplicate_reservations), 1)
        duplicate = plan.duplicate_reservations[0]
        self.assertEqual(duplicate.occurrences, 2)
        self.assertEqual(duplicate.retained_grant_id, retry_attempt.grant.grant_id)
        self.assertEqual(duplicate.duplicate_grant_ids, [first_attempt.grant.grant_id])
        self.assertEqual(duplicate.duplicate_bytes, 20 * MIB)

        duplicate_actions = plan.actions_of_type(ActionType.RELEASE_DUPLICATE)
        self.assertEqual(len(duplicate_actions), 1)
        self.assertEqual(duplicate_actions[0].target_id, first_attempt.grant.grant_id)

        recoverer.apply_plan(plan)
        self.assertEqual(broker.grant(first_attempt.grant.grant_id).state, mr.GrantState.RELEASED)
        self.assertEqual(broker.grant(retry_attempt.grant.grant_id).granted_bytes, 11 * MIB)
        self.assertEqual(broker.grant(other_worker.grant.grant_id).granted_bytes, 20 * MIB)
        self.assertEqual(broker.total_reserved_bytes, 31 * MIB)

        recoverer.apply_plan(plan)
        self.assertEqual(broker.total_reserved_bytes, 31 * MIB)

    def test_duplicate_request_contract_is_explicit_and_serializable(self):
        request = ReservationRequest(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="w1",
            requested_bytes=1,
            idempotency_key="fixed-key",
        )
        self.assertEqual(request.stable_idempotency_key(), "fixed-key")

        plan = build_recovery_plan(
            operator={
                "operator_id": "op-map",
                "kind": "anti-join",
            },
            key_statistics={
                "estimated_distinct_keys": 10,
                "estimated_duplicate_keys": 1,
                "actual_duplicate_keys": 100_000,
                "max_key_frequency": 100_000,
            },
            workers=[
                {"worker_id": "w1", "reserved_bytes": 100, "attempt": 1},
                {"worker_id": "w1", "reserved_bytes": 100, "attempt": 2},
            ],
            current_grant={"grant_id": "g-map", "granted_bytes": 1000},
            actual_memory={"bytes": 500},
            cancellation={"cancelled": False},
            budget={"total_bytes": 10_000},
            policy=RecoveryPolicy(spill_target_partition_bytes=1000),
        )

        payload = mr.to_jsonable(plan)
        encoded = json.dumps(payload)
        self.assertIn("spill", encoded)
        self.assertEqual(plan.decision, Decision.SPILL)
        self.assertEqual(len(plan.duplicate_reservations), 1)
        self.assertGreater(plan.spill_queries[0].spill_bytes, 0)


class ScaleDownRecoveryTests(unittest.TestCase):
    def test_low_usage_shrinks_grant(self):
        broker = mr.ReservationBroker(512 * MIB)
        grant_result = broker.reserve(
            query_id=QUERY_ID,
            operator_id=OPERATOR_ID,
            worker_id="coordinator",
            requested_bytes=128 * MIB,
            idempotency_key="large-grant",
        )
        recoverer = mr.QueryRecoverer(broker=broker)

        plan = recoverer.plan(
            operator(),
            low_statistics(),
            [worker("w1")],
            grant_result.grant,
            MemorySample(20 * MIB),
        )

        self.assertEqual(plan.decision, Decision.SCALE_DOWN)
        self.assertEqual(plan.safe_budget.recommended_grant_bytes, 22 * MIB)
        action = plan.actions_of_type(ActionType.SCALE_DOWN)[0]
        self.assertEqual(action.bytes_after, 22 * MIB)

        recoverer.apply_plan(plan)
        self.assertEqual(broker.grant(grant_result.grant.grant_id).granted_bytes, 22 * MIB)
        self.assertEqual(broker.total_reserved_bytes, 22 * MIB)


if __name__ == "__main__":
    unittest.main(verbosity=2)
