# MiniCodeAgent 架构

[运行示例](README.md#demo) · [评测方法和结果](docs/BENCHMARK.md) · [安全和评测边界](#安全和评测边界)

一次编辑要回答三个问题。模型申请了什么操作，用户批准的内容是否真的执行，最后一次测试是否覆盖当前文件版本。沿着下面这条路径可以分别找到证据。

```mermaid
sequenceDiagram
    participant M as 模型
    participant A as AgentLoop
    participant S as Session
    participant T as ToolRegistry
    participant U as 用户
    A->>S: 登记请求 ID
    A->>M: 当前历史和可用工具
    M-->>A: 编辑请求与调用 ID
    A->>S: 保存回复和待执行调用
    A->>T: 校验参数、路径与文件前像
    T->>U: 展示差异并申请批准
    U-->>T: 本次决定
    T->>S: 记录审批
    alt 已批准且前像未变
        T-->>A: 写入完成和新指纹
    else 拒绝或文件变化
        T-->>A: 未执行及原因
    end
    A->>S: 按调用 ID 保存结果
    A->>M: 下一次请求携带工具回执
    Note over A,T: 运行测试需要独立审批，编辑成功不会自动通过完成检查
```

图中为持久会话里的正常往返。预算不足、审批失败或进程中断时，以已经保存的事件为准。普通内存会话进程退出后无法恢复。

## 源码导读

**一次工具回传**　从 [LLMClient.request_payload](src/minicodeagent/llm.py) 跟到 [AgentLoop._save_reply](src/minicodeagent/agent.py)。High 模式按请求 ID 在内存中关联服务商返回的推理字段。[ContextBuilder](src/minicodeagent/context/builder.py) 投影历史时保留关联，估算下一次输入时包含实发字段。Fork 会改写事件 ID，原请求 ID 保持不变。

工具层按原始字符串校验参数，非法 JSON 留下拒绝回执。[wire_arguments](src/minicodeagent/chat_payload.py) 只在发送历史副本时用 `{}` 表示解析失败的参数。原调用不会以空参数执行。运行 `python -m pytest -q tests/test_llm.py -k high` 可观察模拟 SDK 对该路径的检查。

**输出截断**　[请求组装](src/minicodeagent/llm.py)将主请求上限和摘要上限分开处理。[CLI](src/minicodeagent/cli.py) 在派发前检查显式上限是否能放进本地输出预留。服务商返回 `length` 时，即使带有工具参数也不执行，当前轮以 `output_length` 结束。[恢复测试](tests/test_context_overflow_cli.py)展示如何在同一会话用新的用户消息继续。自动调整思考模式和评测费用控制不属于 CLI。

运行 `python examples/repair_demo.py`，按下表在一次真实的测试失败和修复中跟踪调用。只有模型决策使用脚本。

| 断点 | 要看什么 | 为什么重要 |
| --- | --- | --- |
| [AgentLoop._run 与 _request](src/minicodeagent/agent.py) | 持久会话先登记请求，回复与工具结果按 ID 配对 | 已登记、已收到回复、已执行是三个不同状态。 |
| [ToolRegistry.execute](src/minicodeagent/tools/registry.py) → [RuntimeTools._mutation](src/minicodeagent/tools/runtime.py) | 参数、路径、前像、Diff 和批准收据 | 如果批准期间用户改了文件，旧批准失效。 |
| [RuntimeTools._execute_command](src/minicodeagent/tools/runtime.py) → [pytest_checks](src/minicodeagent/execution/evidence.py) | 命令进程、退出状态、JUnit 和工作区指纹 | 打印一句通过、全部跳过或没有收据，都不足以验证编辑。 |
| [gate_evidence](src/minicodeagent/execution/evidence.py) → [check_completion](src/minicodeagent/execution/gate.py) | 修改后清空旧通过集合，保留本轮失败断言身份 | 跑通另一个用例不会解决原失败。修复后可跑完整套件或重新覆盖失败用例。 |
| [SessionReplay.replay](src/minicodeagent/context/replay.py) | 历史事实、当前轮次、待结算调用 | 可以在不调用模型、不重放副作用的前提下检查状态。 |

### 从一次真实编辑读懂证据边界

在 [Go 回放](examples/replay_repair.py) 中，先看 `check()` 如何核对两条失败信息，再看 `ToolRegistry.execute` 如何限制文件编辑。最后检查测试字节未变并重跑同一命令。这里的 Go 命令由演示脚本直接运行，只有编辑经过注册表。要跟踪模型请求、审批、命令、门禁和持久化的完整路径，请用 [Python 演示](examples/repair_demo.py)。

在 [CLI 的 _show_session](src/minicodeagent/cli.py) 中，`local_test_edits` 依据当前轮已确认的文件写入及前像，按常见路径标出新建和修改。新建后再次修改仍归为新建。它不覆盖命令内部写入、内嵌用例或所有命名惯例，也不参与门禁。可以对照 [执行回归](tests/test_execution_controls.py) 查看拒绝写入、用例身份和修订变化。

### 如何追查一次运行

1. **工具调用为何不直接重放？** 命令可能已经写入文件，进程却在结果落盘前中断。先检查 `show`，人工核对未知副作用，再决定如何恢复。新消息缺少模型配置时，不会提前关闭未结束轮次。
2. **怎样避免反复套用失败补丁？** 修改策略指纹和文件前像共同决定是否重复。成功修改、确认验证或出现未知副作用后结束旧的匹配窗口。这个判断只覆盖已观测的重复操作，无法推断任意两种算法语义相同。
3. **绿灯能说明什么？** 普通编辑门禁使用工作目录、JUnit 文件字段（若有）、类名和用例名的摘要识别失败断言。跳过用例不能清除失败。身份相同无法证明断言语义没变，旧日志也无法补造用例身份。自建测试始终需要对照公开规格复核，外部独立验收负责判断最终行为。

### 写了测试却一直读文件怎么办？

跟踪 [suggest_test](src/minicodeagent/execution/trajectory.py) 和 [AgentLoop._test_reminder](src/minicodeagent/agent.py)。例如先读第 1～30、31～60 行，再读第 20～40 行。即使第三次参数全新，同一文件修订的这些行都已见过。中间有缺口或文件内容变化就不能这样判定。

普通编辑轮次在修改测试后连续两次读到已覆盖区域，或只剩一个可用批次时出现一次覆盖读取，才会在读结果中附加一次提醒。上限取剩余工具批次和剩余请求数减一的较小值，留出接收工具结果的机会。新信息使连续计数归零，其他工具操作结束该段读取。阶段控制器有独立策略。提醒不拦截阅读，也不能充当测试回执。

用 `python -m pytest -q tests/test_execution_controls.py -k "overlapping_reads or read_reminder"` 检查真实文件、审批和 Pytest 调用。模型回复由脚本提供。

## 截断恢复后的失败案例

Java Dominoes 的公开示例要求牌可以翻转。历史候选按无向图寻找回路，输出时却只记录牌的编号，丢掉了行进方向。把示例的三张牌仅换顺序，6 种排列都不能闭环。允许逐张翻转后，48 种组合中有 6 种可行。候选最后修改了遍历栈，仍按原方向输出，所以公开样例复验失败，独立验收 11/13，整题未通过。

这条轨迹也能说明为什么恢复调用、交付代码和通过验收要分别统计。

| 现场 | 证据与决策 |
| --- | --- |
| 第 5 次请求用完 8192 个输出 tokens | 实验客户端只切换一次到非思考模式。后续请求仍允许输出 8192，所以本地必须保留相同空间。 |
| 两次测试只差一秒的构建耗时 | 中间发生了源码编辑。两个工具调用各自证明对应修订的失败，不能按相同命令或相似输出合并。 |
| 第 25 次请求准备发送 | 估计输入 23,350，容量 22,937。旧摘录会增至 23,602，当前用户轮又没有可归档前缀，运行时在本地停止。这一步没有服务商用量。 |
| 用修订版离线重算 | 按实际 JSON 转义逐条排除会膨胀的摘录，估计输入降至 23,283，仍超限 346。回放保留了原失败，没有推算新的通过成绩。 |

读代码时可先看 [ContextWindowManager.prepare](src/minicodeagent/context/manager.py) 如何选投影，再用 `python -m pytest -q tests/test_l2_persistence.py` 检查旧回执、摘录和完整事务的关系。

## 产品运行时

| 组件 | 主要职责 |
| --- | --- |
| [CLI](src/minicodeagent/cli.py) | 参数、项目、Python 探测、模型设置、单次操作确认及 Session。 |
| [Agent Loop](src/minicodeagent/agent.py) | 管理单个用户轮次、请求预算、模型回复、工具批次和终态。 |
| [LLM 适配器](src/minicodeagent/llm.py) | 建立主请求与摘要 payload，解析回复、usage 和模型错误。 |
| [Registry](src/minicodeagent/tools/registry.py) 与 [Workspace](src/minicodeagent/workspace.py) | 工具 Schema、参数验证、固定的批次定义、根内文件路径和执行结果。 |
| [Event Store](src/minicodeagent/context/store.py) 和 [Session](src/minicodeagent/session/service.py) | JSONL、排他租约、会话打开和恢复、分叉。 |
| [Context Builder](src/minicodeagent/context/builder.py) 与 [管理器](src/minicodeagent/context/manager.py) | 构造模型可见历史、测量、选择和验证压缩视图。 |

### 执行顺序

1. `AgentLoop.run_turn` 或 `continue_turn` 绑定当前轮次。读取一次项目资料，准备系统消息及 tool schema。
2. `ContextBuilder.project` 构造模型可见投影。启用压缩时，`ContextWindowManager.prepare` 选择满足预算的视图，已接受的压缩候选先入事件。
3. 在持久会话中，`AgentLoop._request` 先保存主请求尝试登记，再调用模型。普通运行在进程内维护对话历史。瞬态错误按剩余预算重试。启用上下文管理时，明确的窗口拒绝允许一次合法压缩后再发。
4. 保存模型回复并记录已消费结果。工具批次准入检查本轮能否处理完整批次并发送后续请求。每个工具按其 ID 保存执行状态，失败继续以结构化回执进入历史。
5. 编辑轮收到自然结束回复后，根据 [执行证据](src/minicodeagent/execution/evidence.py) 和 [完成门禁](src/minicodeagent/execution/gate.py) 核对实际改动和当前版本的验证。缺证据时最多发送一次有预算的继续反馈。会话恢复沿用已用额度和已保存的门禁状态。
6. 达到停止条件时保存轮次终态。默认每轮主模型尝试 12 次，工具批次 8 次，每批 8 个调用。CLI 参数可明确调整。

内部 `ToolCall` UUID 区别于服务商 ID。[请求与工具协议](src/minicodeagent/protocol.py)定义 `ChatRequest`、`ModelReply` 和 `ToolResult`。[事件定义](src/minicodeagent/context/events.py)描述这些事实如何写入 `SessionEvent`。

## 持久化及恢复

### 从 JSONL 到离线视图

运行 `minicodeagent trace --session <UUID> -o trace.html`。[CLI](src/minicodeagent/cli.py) 调用与 `show` 相同的 [SessionReplay](src/minicodeagent/context/replay.py)。它校验日志、还原事件顺序和未结调用，再由[投影代码](src/minicodeagent/trace.py)按请求和工具 ID 关联记录。导出过程不调用模型、不打开工作区、不执行日志里的操作。已有输出文件不会被覆盖。

- **执行与验证分开。** 授权通过不等于工具已经执行。一次工具回执里的测试结果也不能证明后续修订仍有效。最后一轮的 Pytest 状态由 `gate_evidence` 归约，外部 Verifier 结果只在有独立证据的演示中单列。
- **用量与估算分开。** 请求登记包含未确认的尝试。页面只汇总已记录回复中的 usage，缺失时显示覆盖数。压缩条目记录已提交投影的前后估算，累计节省不能直接换算成 API 费用。
- **导出与原日志分开。** HTML 内嵌脚本和筛选后的数据，文件用序号代替。默认不导出原始提示、源码、命令行、工具输出、绝对时间或会话 ID。公开回放另含人工核对过的 Go 编辑与两个失败示例。分享本地页面前仍应检查活动信息和用量。

### 会话一致性

`JsonlEventStore` 校验会话身份、递增序号和事件结构。排他租约限定同一会话的写入者。`SessionReplay` 与 `SessionReducer` 从记录重建已知事实、计数和压缩视图。目录索引提供派生状态，原 JSONL 为审计依据。

请求登记、服务商收据、工具结果分别表明不同阶段。登记成功之后的异常可能留下未知发送或未知副作用。Resume 对未知工具需要确认后用原调用 ID 追加 `interrupted/unknown`。已保存终态回复也可按证据补齐结束事件。Fork 写独立子日志，依赖已有合法的历史边界。

## 预算和分层上下文

显式窗口预算的有效输入容量为窗口的 95% 向下取整减去输出预留，高水位 85%，目标 70%。紧凑 UTF-8 JSON 启发式与服务商报告的 token 使用分别记录。测量可以独立开启。

| 层 | 行为 |
| --- | --- |
| L1 | 对合格旧对话执行确定性的显示边缘整理。 |
| L2 | 从已消费的旧命令和搜索结果中提取证据。每条摘录的 JSON 编码必须比原文短，再复算整份请求。 |
| L3 | 为保护边界之前的连续前缀构建有出处的归档。 |
| L4 | 用单独的摘要预算生成并验证结构化 CodingHandoff。 |

最近完整块、当前目标以及未消费、未结算或结果不确定的工具事务保留。只有完整请求缩小且能放进输入容量时，才写入可回放的压缩提交。原始事件仍可查。摘要或引证校验失败时保留此前有效投影，超出容量时给出明确预算终态。 [预算实现](src/minicodeagent/context/budget.py) · [压缩](src/minicodeagent/context/compression)

持久会话显式启用 `--archive-context` 时采用第二版提交。分类器用工具名、结构化参数、读写回执和消费事实判定哪些结果仍需原样传给模型。完整的当前源码、部分读取、无法判定的命令结果和未消费工具事务受保护。L2 提取有来源的片段，L3 在工具结果位置留下带摘要指纹的引用，模型仍能对应原调用。L4 先验证目标、引证和边界，再按实际消息和工具定义重新估算容量。 [生命周期](src/minicodeagent/context/compression/lifecycle.py) · [投影选择](src/minicodeagent/context/manager.py)

持久化顺序为原文和 SHA-256、可重放的压缩提交、主请求登记、SDK 派发。检索工具只解析当前 Session 已提交的归档 ID，在返回前对照原事件、调用 ID 和原文字节。重开会话按 JSONL 重建可用引用。工具响应只有在模型完整接受后才有消费记录。原文可追溯、模型实际看见某项事实、独立功能验收通过是三项分别核验的结论。 [归档存储](src/minicodeagent/context/archive.py) · [原生集成测试](tests/test_archive_context.py)

## 阶段计划和结构化验证

`--long-horizon` 的计划作为原生工具结果追加到 Session。项目扫描只读取受限的 Python 路径并静态解析。读取事件保存区段与文件指纹，状态重建只采纳实际回执。模型选择显式测试文件或节点，Runtime 生成实际 argv，记录审批和测试文件前像，再调原有受控进程。判分仍由独立 Grader 完成。 [状态归约](src/minicodeagent/tools/horizon.py) · [测试运行](src/minicodeagent/tools/testing.py)

## 安全和评测边界

Workspace 的路径校验适用于文件工具。获批命令的文件与进程权限由当前 OS 账户及部署环境决定。运行时过滤模型密钥，限制捕获和进程时间，并记录工具结果。

写入和编辑先展示真实 diff，确认后复核路径与前像。命令显示 argv、cwd 和超时。审批事件先入日志。提示被拒绝、无交互终端、批准后前像变更时，工具记录未启动。配置隔离身份的评测器可以把命令子进程降为独立 POSIX UID。

相同文件状态下，连续两次无有效结果的同一修改策略会在第三次执行前被拒绝。指纹保留代码空白，包含规范化目标和确切修改。未启动的拒绝回执与真实工具调用配对，下一次模型请求可见原因。未知副作用也会终止旧轨迹匹配。 [有界轨迹](src/minicodeagent/execution/trajectory.py)

验证证据绑定源码快照和实际 Pytest 收据，改完后旧验证不再适用。具名用例的断言失败、初始化或清理错误都需要原用例重新通过。没有可运行用例身份的收集错误不会被编造为失败节点。存在适用测试但未补验时得到 limited。没有发现可见 Pytest 时，已完成改动可得到 unverified。独立 Grader 负责业务正确性。

`--read-only` 仅注册三个内置文件查询工具，并关闭解释器探测。历史日志和归档仍由运行时管理。只读任务也会将可见的项目材料发送给配置的模型。`--task-mode inspect` 仅选择完成策略。

独立评测部署可以让可信 Broker 持有凭据，并以隔离的候选进程和 Verifier 分别执行代码和验收。该部署的网络隔离、独立工作盘和外部评分器不随普通 CLI 启动。

```mermaid
flowchart LR
    Job["Harbor Job"] --> Agent["MiniCodeAgent Loop"]
    Agent -->|Unix Socket| Broker["可信 Broker 与请求账本"]
    Broker --> Provider["模型服务"]
    Agent -->|批准的 argv| Candidate["候选 Worker"]
    Candidate -->|清单中的文件| Artifacts["Harbor 产物快照"]
    Artifacts --> Verifier["独立 Verifier Worker"]
    Verifier -->|reward 与测试日志| Job
```
