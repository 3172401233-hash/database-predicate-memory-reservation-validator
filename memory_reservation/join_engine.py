"""Deterministic semi/anti-join execution and memory/spill cost model.

This module is a local validator engine rather than a SQL database.  It builds
small deterministic row sets, computes the exact reference answer, accounts for
hash-state bytes, enforces a per-partition grant, and writes overflow records
to temporary spill files.
"""

from __future__ import annotations

import os
import random
import struct
import tempfile
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .coordinator import QueryCancelledError, WorkerCrashedError


MIB = 1024 * 1024
Row = Tuple[int, int]


def is_anti_join(kind: str) -> bool:
    return "anti" in str(kind).lower()


@dataclass(frozen=True)
class CostModel:
    distinct_entry_bytes: int = 128
    duplicate_chain_bytes: int = 48
    max_chain_per_key: int = 32
    base_cost_units: float = 1.0
    spill_extra_cost_units: float = 0.6
    spill_record_bytes: int = 16


@dataclass
class ExecutionStats:
    rows_processed: int = 0
    cost_units: float = 0.0
    distinct_keys: int = 0
    retained_duplicates: int = 0
    spill_rows: int = 0
    spill_bytes: int = 0
    spill_replayed_rows: int = 0
    growth_count: int = 0
    wall_seconds: float = 0.0

    def merge(self, other: "ExecutionStats") -> None:
        self.rows_processed += other.rows_processed
        self.cost_units += other.cost_units
        self.distinct_keys += other.distinct_keys
        self.retained_duplicates += other.retained_duplicates
        self.spill_rows += other.spill_rows
        self.spill_bytes += other.spill_bytes
        self.spill_replayed_rows += other.spill_replayed_rows
        self.growth_count += other.growth_count
        self.wall_seconds += other.wall_seconds


@dataclass
class JoinWorkload:
    query_id: str
    kind: str
    left: List[Row]
    right: List[Row]
    partitions: int = 8
    hot_key: int = 0
    seed: int = 0

    def expected_left_row_ids(self) -> List[int]:
        right_keys = {key for key, _ in self.right}
        if is_anti_join(self.kind):
            return [row_id for key, row_id in self.left if key not in right_keys]
        return [row_id for key, row_id in self.left if key in right_keys]

    def partition_rows(self, rows: Sequence[Row]) -> List[List[Row]]:
        buckets: List[List[Row]] = [[] for _ in range(self.partitions)]
        for row in rows:
            buckets[row[0] % self.partitions].append(row)
        return buckets


def generate_workload(
    query_id: str,
    kind: str,
    left_rows: int,
    right_rows: int,
    *,
    distinct_keys: int = 1200,
    hot_left_fraction: float = 0.30,
    hot_right_fraction: float = 0.40,
    partitions: int = 8,
    hot_key: int = 0,
    seed: int = 72422,
) -> JoinWorkload:
    rng = random.Random(seed)
    distinct_keys = max(1, int(distinct_keys))

    def generate(count: int, hot_fraction: float, side_seed: int) -> List[Row]:
        side_rng = random.Random(seed * 1000003 + side_seed)
        rows: List[Row] = []
        for row_id in range(count):
            if side_rng.random() < hot_fraction:
                key = hot_key
            else:
                key = side_rng.randint(1, distinct_keys)
            rows.append((key, row_id))
        return rows

    return JoinWorkload(
        query_id=query_id,
        kind=kind,
        left=generate(left_rows, hot_left_fraction, 1),
        right=generate(right_rows, hot_right_fraction, 2),
        partitions=partitions,
        hot_key=hot_key,
        seed=seed,
    )


class SpillStore:
    """Small length-fixed temporary spill file used by one partition attempt."""

    def __init__(self, directory: str) -> None:
        fd, path = tempfile.mkstemp(prefix="mr-spill-", suffix=".bin", dir=directory)
        os.close(fd)
        self.path = path
        self._handle = open(path, "wb")
        self.records = 0
        self.bytes_written = 0
        self._closed = False

    def write(self, key: int, row_id: int) -> None:
        record = struct.pack("<qq", int(key), int(row_id))
        self._handle.write(record)
        self.records += 1
        self.bytes_written += len(record)

    def close(self) -> None:
        if self._closed:
            return
        self._handle.flush()
        self._handle.close()
        self._closed = True

    def read_records(self) -> List[Tuple[int, int]]:
        self.close()
        records: List[Tuple[int, int]] = []
        with open(self.path, "rb") as handle:
            data = handle.read()
        for offset in range(0, len(data) - len(data) % 16, 16):
            key, row_id = struct.unpack_from("<qq", data, offset)
            records.append((key, row_id))
        return records

    def delete(self) -> None:
        self.close()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    def abort(self) -> None:
        self.delete()


class BoundedHashTable:
    """Hash membership table with accounting enforced against a grant."""

    def __init__(
        self,
        capacity_bytes: int,
        cost_model: CostModel,
        stats: ExecutionStats,
        *,
        max_capacity_bytes: Optional[int] = None,
        grow_callback: Optional[Callable[[int], Optional[int]]] = None,
    ) -> None:
        self.capacity_bytes = max(0, int(capacity_bytes))
        self.used_bytes = 0
        self.keys = set()
        self.chain_counts: Dict[int, int] = {}
        self.cost_model = cost_model
        self.stats = stats
        self.max_capacity_bytes = (
            None if max_capacity_bytes is None else int(max_capacity_bytes)
        )
        self.grow_callback = grow_callback

    def _grow(self, required_bytes: int) -> bool:
        desired = max(self.capacity_bytes * 2, required_bytes)
        if self.max_capacity_bytes is not None:
            desired = min(desired, self.max_capacity_bytes)
        if desired <= self.capacity_bytes:
            return False
        if self.grow_callback is not None:
            new_capacity = self.grow_callback(desired)
            if new_capacity:
                self.capacity_bytes = int(new_capacity)
                self.stats.growth_count += 1
                return True
            return False
        self.capacity_bytes = desired
        self.stats.growth_count += 1
        return True

    def add_build_row(self, row: Row, spill: Optional[SpillStore]) -> str:
        key, _row_id = row
        cost = self.cost_model
        self.stats.rows_processed += 1
        self.stats.cost_units += cost.base_cost_units

        if key not in self.keys:
            charge = cost.distinct_entry_bytes
            if self.used_bytes + charge > self.capacity_bytes:
                self._grow(self.used_bytes + charge)
            if self.used_bytes + charge <= self.capacity_bytes:
                self.keys.add(key)
                self.used_bytes += charge
                self.stats.distinct_keys += 1
                return "distinct"
            raise RuntimeError("compact hash entry exceeded bounded memory grant")

        chain_count = self.chain_counts.get(key, 0)
        if chain_count < cost.max_chain_per_key:
            self.chain_counts[key] = chain_count + 1
            self.stats.retained_duplicates += 1
            return "retained-duplicate"

        if spill is None:
            self.chain_counts[key] = chain_count + 1
            self.stats.retained_duplicates += 1
            return "retained-duplicate"

        spill.write(key, row[1])
        self.stats.spill_rows += 1
        self.stats.spill_bytes += cost.spill_record_bytes
        self.stats.cost_units += cost.spill_extra_cost_units
        return "spilled-duplicate"


@dataclass
class PartitionExecution:
    partition_id: int
    output_row_ids: List[int]
    stats: ExecutionStats
    used_bytes: int
    capacity_bytes: int
    spill_records: int


def execute_partition(
    workload: JoinWorkload,
    partition_id: int,
    left_bucket: Sequence[Row],
    right_bucket: Sequence[Row],
    grant_bytes: int,
    *,
    cost_model: Optional[CostModel] = None,
    stats: Optional[ExecutionStats] = None,
    spill_directory: Optional[str] = None,
    use_spill: bool = True,
    max_table_bytes: Optional[int] = None,
    grow_callback: Optional[Callable[[int], Optional[int]]] = None,
    inject_crash: bool = False,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> PartitionExecution:
    cost = cost_model or CostModel()
    part_stats = stats or ExecutionStats()
    started = time.perf_counter()
    spill: Optional[SpillStore] = None
    table = BoundedHashTable(
        grant_bytes,
        cost,
        part_stats,
        max_capacity_bytes=max_table_bytes,
        grow_callback=grow_callback,
    )

    def get_spill() -> Optional[SpillStore]:
        nonlocal spill
        if spill is None and use_spill and spill_directory:
            spill = SpillStore(spill_directory)
        return spill

    try:
        for row in right_bucket:
            if cancel_check is not None and cancel_check():
                raise QueryCancelledError("query cancelled during hash build")
            table.add_build_row(row, get_spill())

        if inject_crash:
            if spill is not None:
                spill.abort()
                spill = None
            raise WorkerCrashedError(
                "injected worker crash on partition %d" % partition_id
            )

        spill_records = 0
        if spill is not None and spill.records:
            records = spill.read_records()
            spill_records = len(records)
            for key, _row_id in records:
                part_stats.spill_replayed_rows += 1
                if key not in table.keys:
                    raise RuntimeError("spilled key is missing from compact hash table")

        output_row_ids: List[int] = []
        anti_join = is_anti_join(workload.kind)
        for row in left_bucket:
            if cancel_check is not None and cancel_check():
                raise QueryCancelledError("query cancelled during probe")
            key, row_id = row
            exists = key in table.keys
            if (not anti_join and exists) or (anti_join and not exists):
                output_row_ids.append(row_id)
            part_stats.rows_processed += 1
            part_stats.cost_units += cost.base_cost_units

        if spill is not None:
            spill.delete()
            spill = None
        part_stats.wall_seconds += time.perf_counter() - started
        return PartitionExecution(
            partition_id=partition_id,
            output_row_ids=output_row_ids,
            stats=part_stats,
            used_bytes=table.used_bytes,
            capacity_bytes=table.capacity_bytes,
            spill_records=spill_records,
        )
    except BaseException:
        if spill is not None:
            spill.abort()
        part_stats.wall_seconds += time.perf_counter() - started
        raise


@dataclass
class SequentialJoinResult:
    row_ids: List[int]
    stats: ExecutionStats


def run_sequential_join(
    workload: JoinWorkload,
    *,
    optimized: bool,
    spill_directory: str,
    cost_model: Optional[CostModel] = None,
) -> SequentialJoinResult:
    left_buckets = workload.partition_rows(workload.left)
    right_buckets = workload.partition_rows(workload.right)
    stats = ExecutionStats()
    outputs: List[List[int]] = []

    if optimized:
        model = cost_model or CostModel()
        grant_bytes = 32 * 1024
        max_table_bytes = 128 * 1024
        use_spill = True
    else:
        model = CostModel(max_chain_per_key=10**9)
        grant_bytes = 256 * MIB
        max_table_bytes = None
        use_spill = False

    for partition_id in range(workload.partitions):
        partition = execute_partition(
            workload,
            partition_id,
            left_buckets[partition_id],
            right_buckets[partition_id],
            grant_bytes,
            cost_model=model,
            stats=stats,
            spill_directory=spill_directory,
            use_spill=use_spill,
            max_table_bytes=max_table_bytes,
        )
        outputs.append(partition.output_row_ids)

    return SequentialJoinResult(
        row_ids=sorted(row_id for bucket in outputs for row_id in bucket),
        stats=stats,
    )


def throughput_benchmark(
    *,
    rows_per_side: int = 12000,
    distinct_keys: int = 1200,
    spill_directory: str,
) -> Dict[str, object]:
    workload = generate_workload(
        "throughput-skew",
        "semi_join",
        rows_per_side,
        rows_per_side,
        distinct_keys=distinct_keys,
        hot_left_fraction=0.30,
        hot_right_fraction=0.40,
        partitions=8,
        seed=7242201,
    )
    expected = sorted(workload.expected_left_row_ids())
    baseline = run_sequential_join(
        workload, optimized=False, spill_directory=spill_directory
    )
    optimized = run_sequential_join(
        workload, optimized=True, spill_directory=spill_directory
    )

    baseline_rows = len(workload.left) + len(workload.right)
    baseline_throughput = baseline_rows / max(baseline.stats.cost_units, 1e-9)
    optimized_throughput = baseline_rows / max(optimized.stats.cost_units, 1e-9)
    modeled_drop = max(
        0.0, (1.0 - optimized_throughput / max(baseline_throughput, 1e-9)) * 100.0
    )
    wall_drop = 0.0
    if optimized.stats.wall_seconds > baseline.stats.wall_seconds > 0:
        wall_drop = (
            1.0 - baseline.stats.wall_seconds / optimized.stats.wall_seconds
        ) * 100.0

    return {
        "rows_per_side": rows_per_side,
        "total_input_rows": baseline_rows,
        "expected_result_rows": len(expected),
        "baseline_result_rows": len(baseline.row_ids),
        "optimized_result_rows": len(optimized.row_ids),
        "result_matches": baseline.row_ids == expected and optimized.row_ids == expected,
        "baseline_cost_units": round(baseline.stats.cost_units, 3),
        "optimized_cost_units": round(optimized.stats.cost_units, 3),
        "baseline_wall_seconds": round(baseline.stats.wall_seconds, 6),
        "optimized_wall_seconds": round(optimized.stats.wall_seconds, 6),
        "modeled_throughput_drop_percent": round(modeled_drop, 3),
        "observed_wall_drop_percent": round(max(0.0, wall_drop), 3),
        "spill_rows": optimized.stats.spill_rows,
        "spill_bytes": optimized.stats.spill_bytes,
        "spill_partitions": workload.partitions,
        "threshold_percent": 15.0,
        "passed": bool(
            baseline.row_ids == expected
            and optimized.row_ids == expected
            and modeled_drop <= 15.0
        ),
    }
