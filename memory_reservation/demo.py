"""Deterministic dry-run demonstration.

This scenario only exercises the reservation broker and recovery planner.
It does not connect to a database, execute SQL, run a join, or spill files.
"""

from __future__ import annotations

import json

from .models import (
    KeyStatistics,
    MemorySample,
    OperatorSpec,
    RecoveryPolicy,
    WorkerState,
    to_jsonable,
)
from .broker import ReservationBroker
from .recoverer import QueryRecoverer


MIB = 1024 * 1024


def build_demo_result():
    broker = ReservationBroker(256 * MIB)
    broker.reserve(
        query_id="other-query",
        operator_id="other-operator",
        worker_id="other-worker",
        requested_bytes=128 * MIB,
        idempotency_key="other-grant",
    )
    target = broker.reserve(
        query_id="skew-anti-query",
        operator_id="hash-anti-join-1",
        worker_id="coordinator",
        requested_bytes=64 * MIB,
        idempotency_key="target-grant",
    )

    recoverer = QueryRecoverer(
        broker=broker,
        policy=RecoveryPolicy(spill_target_partition_bytes=32 * MIB),
    )
    operator = OperatorSpec(
        operator_id="hash-anti-join-1",
        kind="hash_anti_join",
        query_id="skew-anti-query",
        key_size_bytes=8,
        hash_entry_overhead_bytes=32,
        duplicate_chain_bytes=16,
    )
    statistics = KeyStatistics(
        estimated_distinct_keys=100_000,
        estimated_duplicate_keys=10_000,
        actual_distinct_keys=100_000,
        actual_duplicate_keys=5_000_000,
        max_key_frequency=1_000_000,
        estimated_max_key_frequency=1_000,
    )
    workers = [
        WorkerState(
            worker_id="hash-worker-%d" % index,
            query_id="skew-anti-query",
            operator_id="hash-anti-join-1",
            reserved_bytes=16 * MIB,
            actual_bytes=45 * MIB,
            attempt=1,
        )
        for index in range(4)
    ]

    plan = recoverer.recover(
        operator,
        statistics,
        workers,
        target.grant,
        MemorySample(bytes=200 * MIB),
    )
    return {
        "notice": "Dry-run accounting decision only; no query or spill file is executed.",
        "plan": to_jsonable(plan),
        "broker": {
            "total_reserved_bytes": broker.total_reserved_bytes,
            "available_bytes": broker.available_bytes,
            "spill_records": broker.spill_records("skew-anti-query"),
        },
    }


def main() -> None:
    print(json.dumps(build_demo_result(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
