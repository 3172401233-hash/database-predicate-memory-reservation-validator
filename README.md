# Memory Reservation Broker & Query Recoverer

面向哈希 `semi-join` / `anti-join` 的 Python 3.8.2 内存预留与恢复决策库。它处理优化器低估重复键、并行 worker 重复预留、worker 重试重复占额、预算超支和取消事件，并输出安全预算、溢出查询和有序恢复动作。

## 重要边界

`memory_reservation/models.py`、`broker.py` 和 `recoverer.py` 是**纯标准库的决策/记账模型**：

- 不连接数据库，不解析或执行 SQL。
- 恢复规划器不构建生产哈希表，`SPILL` 只生成 `spill_bytes`、`spill_partitions`、原因和 broker 中的 spill 记录。
- `QueryRecoverer.apply_plan()` 只修改进程内 reservation ledger、grant 状态和 spill 记账。

`memory_reservation/join_engine.py` 与 `memory_reservation/acceptance.py` 是可执行的本地验收模拟器：它生成确定性合成键和行号，用 Python 集合计算 semi-join / anti-join 的精确答案，按字节成本模型限制哈希状态，并把溢出记录写入系统临时目录中的文件。它验证调度、记账、并发和恢复逻辑，不是生产数据库执行引擎；报告里的吞吐下降是确定性成本模型结果，同时附真实 Python 运行的墙钟观测值。

## 目录结构

- `memory_reservation/models.py`：operator、key statistics、worker、grant、memory sample、cancellation、budget、policy、plan/action 等数据模型及输入兼容转换。
- `memory_reservation/broker.py`：`ReservationBroker`，提供全局预算、查询限额、幂等申请、重放/重激活、释放、取消、扩容调整、spill 记录和并发锁。
- `memory_reservation/recoverer.py`：`QueryRecoverer` 与 `build_recovery_plan()`，实现偏斜检测、重复 worker 分组、安全预算、扩容/缩容/spill/取消裁决和计划应用。
- `memory_reservation/coordinator.py`：`FairMemoryCoordinator`，在 broker 之上提供条件变量等待队列、按查询轮询的公平调度、阻塞扩容、取消唤醒、worker 崩溃租约回收和等待 P99 统计。
- `memory_reservation/join_engine.py`：确定性数据生成、参考 join、分区执行、有界哈希表、临时 spill 文件和偏斜溢出吞吐成本基准。
- `memory_reservation/acceptance.py`：多查询并发验收运行器，输出 JSON 报告；`run_acceptance()` 可直接被测试调用，`python -m memory_reservation.acceptance` 提供 CLI。
- `memory_reservation/demo.py` / `memory_reservation/__main__.py`：确定性 dry-run 示例。
- `run_acceptance.py`：验收 CLI 的仓库根入口。
- `scripts/verify.sh`：编译、完整 unittest 和 quick 验收的一键检查。
- `tests/test_memory_reservation.py`：覆盖偏斜扩容与溢出、取消、`threading.Event`、重复申请、并发重试、重复 worker 恢复、缩容、预算拒绝和字典输入序列化。
- `tests/test_acceptance.py`：覆盖 join 结果正确性、并发同键 grant、崩溃租约复用、取消隔离、公平队列和验收 CLI 严格退出码。

## 运行测试

无需安装第三方依赖。在仓库根目录执行：

```bash
python3.8 -m unittest discover -s tests -v
```

当前环境若只有 `python3`，也可以运行：

```bash
python3 -m unittest discover -s tests -v
```

一键执行编译、全部单元测试和端到端验收：

```bash
bash scripts/verify.sh
```

运行并发验收并生成 JSON 报告：

```bash
python3 -m memory_reservation.acceptance --profile quick --strict --json /tmp/memory-reservation-acceptance.json
```

`--profile test` 用于快速测试，`quick` 是默认验收档，`full` 会放大数据和队列压力。`--strict` 会在任一硬性检查失败时返回非零退出码。

验收运行器会同时启动 4 个应完成查询和 1 个取消查询：热点 `semi_join` 注入一次 worker 崩溃，崩溃 worker 的租约被回收后用同一稳定分区键重启并复用 grant；热点 `anti_join`、普通 `semi_join` 和普通 `anti_join` 并行执行。另有 8 个线程并发申请同一稳定键，以及 28 个跨 4 个查询的队列请求。报告逐项检查：

- 完成查询的结果与独立参考集合完全一致，`result_errors=0`。
- broker 账本始终不超过全局预算，结束时所有 grant 和预留字节归零，`budget_violations=0`。
- 同一稳定幂等键的并发申请只产生一个 grant，账本只计一次。
- 取消查询只释放自身 grant 和等待者，不影响其他查询。
- 崩溃 worker 的活跃租约被回收，重启后热点查询仍得到正确结果。
- 公平队列记录全局和热点查询等待 P99；默认阈值为 1000 ms，实际本机通常为几十毫秒。
- 偏斜键溢出策略的确定性吞吐下降必须不超过 15%；`test`/`quick` 配置下约为 10%–11%，并同时报告墙钟观测值供参考。

验收报告中的关键路径位于 `memory_reservation/acceptance.py:run_acceptance`，队列调度位于 `memory_reservation/coordinator.py:FairMemoryCoordinator`，有界哈希和 spill 位于 `memory_reservation/join_engine.py:BoundedHashTable`。

查看 dry-run 决策 JSON：

```bash
python3 -m memory_reservation
```

## 快速使用

```python
from memory_reservation import (
    KeyStatistics,
    MemorySample,
    OperatorSpec,
    QueryRecoverer,
    ReservationBroker,
    ReservationRequest,
    WorkerState,
)

MIB = 1024 * 1024
QUERY_ID = "query-1"
OPERATOR_ID = "hash-semi-join-1"

broker = ReservationBroker(512 * MIB)

request = ReservationRequest(
    query_id=QUERY_ID,
    operator_id=OPERATOR_ID,
    worker_id="worker-1",
    requested_bytes=64 * MIB,
)

first = broker.reserve(request)
# Worker retry uses the same stable key; this replays the original grant.
retry = broker.reserve(request)
assert retry.grant.grant_id == first.grant.grant_id

recoverer = QueryRecoverer(broker=broker)
plan = recoverer.plan(
    operator=OperatorSpec(
        operator_id=OPERATOR_ID,
        kind="semi_join",
        query_id=QUERY_ID,
    ),
    key_statistics=KeyStatistics(
        estimated_distinct_keys=100_000,
        estimated_duplicate_keys=10_000,
        actual_duplicate_keys=5_000_000,
        max_key_frequency=1_000_000,
    ),
    workers=[
        WorkerState(
            "worker-1",
            QUERY_ID,
            OPERATOR_ID,
            reserved_bytes=64 * MIB,
            attempt=1,
            grant_id=first.grant.grant_id,
        ),
    ],
    current_grant=first.grant,
    actual_memory=MemorySample(180 * MIB),
    cancellation=None,
)

print(plan.decision)
print(plan.safe_budget)
print(plan.spill_queries)
print([action.action for action in plan.actions])

# Applies only reservation accounting actions; no query is executed.
recoverer.apply_plan(plan)
```

所有主要输入也接受字典或普通对象，字段名同时兼容 camelCase/snake_case，例如 `operator_id`/`operatorId`、`actual_duplicate_keys`/`actualDuplicateKeys`。取消信号可以是 `CancellationEvent`、布尔值、字典或已设置的 `threading.Event`。

## 决策规则

1. **取消优先**：取消事件已设置时，计划为 `CANCEL`，生成幂等 `CANCEL_QUERY` 动作；应用后释放该 query 的全部 active grants。
2. **重试去重**：worker 的稳定键优先使用 `idempotency_key`，否则使用 `reservation_key`，再回退到 `query_id + operator_id + worker_id`。同一稳定键的重复报告被分组，保留最高 attempt/最新记录，其余生成 `RELEASE_DUPLICATE`。
3. **Broker 幂等**：同一幂等键的活跃申请返回原 grant；已释放申请可安全重激活。Broker 内部使用 `RLock`，并发重试也只会创建一个 grant。
4. **需求估算**：`required = max(key statistics hash estimate, actual memory)`，再按 `RecoveryPolicy.safety_headroom_percent` 增加安全余量。重复键按 `duplicate_chain_bytes` 保守计费。
5. **安全预算**：查询上限为 `min(query_limit, total_budget - other_query_reserved)`；其中 broker ledger 按 query/operator 汇总，其他查询占用不会被重复计入目标查询。
6. **溢出**：投影需求超过安全上限时裁决为 `SPILL`，计算 `spill_bytes` 和 `ceil(spill_bytes / spill_target_partition_bytes)` 个分区，并记录 spill。
7. **扩容/缩容/保持**：预算足够时按滞后阈值决定 `SCALE_UP`、`SCALE_DOWN` 或 `HOLD`；检测到偏斜时不会因当前用量暂时较低而缩容。

## 输出契约

- `RecoveryPlan.decision`：`cancel`、`scale_up`、`scale_down`、`spill` 或 `hold`。
- `RecoveryPlan.safe_budget`：总预算、全局已预留、其他查询占用、可回收重复额、清理后可用量、查询安全上限、估计/投影需求和推荐 grant。
- `RecoveryPlan.spill_queries`：需要溢出的查询、算子类型、溢出字节和分区数。
- `RecoveryPlan.actions`：有序且带稳定 `idempotency_key` 的恢复动作，可交给 `QueryRecoverer.apply_plan()` 做记账应用。
- `RecoveryPlan.duplicate_reservations` 与 `warnings`：重复分组、偏斜和内存超 grant 的诊断信息。
- `memory_reservation.to_jsonable(plan)`：转换为可 `json.dumps()` 的普通字典/列表。

## Python 版本

代码仅使用 Python 标准库，并避免 Python 3.9+ 语法或 API，目标运行版本为 Python 3.8.2。
