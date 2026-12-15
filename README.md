# MiniCodeAgent

MiniCodeAgent 是用 Python 实现的本地编程助手。它通过原生 Tool Calling 阅读项目、提出修改并运行测试。你可以在写入前查看 Diff，逐次批准命令，事后从 JSONL 会话核对执行结果。

**第一次使用**建议先跑下面的 Python 示例。你会看到一次真实的测试失败、编辑预览、同一套测试通过，以及会话回放。脚本提供模型决策，无需 API Key。

[真实编辑回放](#demo) · [配置模型](#配置模型) · [运行机制](#运行机制) · [历史评测](#版本与评测) · [源码导读](ARCHITECTURE.md#源码导读)

## Installation & Quick Start

需要 Python 3.11 或更高版本。在仓库根目录选一组命令。首次安装需要下载依赖，演示只修改临时副本。

**Bash / zsh**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python examples/repair_demo.py
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe examples/repair_demo.py
```

看到 `2 passed | gate: completed` 和 `0 pending calls` 即完成。第一步出现的失败是示例预设的缺陷。用 `python -m minicodeagent --help` 查看命令。后文默认虚拟环境已激活，PowerShell 可运行 `.\.venv\Scripts\Activate.ps1`，也可继续用上面的解释器完整路径替代 `python`。

## Demo

### 用真实模型的改动修复一个 Go 函数

历史运行中，模型写的函数把 `my` 转成了 `myay`。收到两条失败断言后，模型修改了扫描辅音前缀的循环，保留测试，重新运行后通过了独立验收。

```diff
- for cons < n && !isVowel(lower[cons]) {
+ for cons < n && !isVowel(lower[cons]) && !(lower[cons] == 'y' && cons > 0) {
```

```sh
python examples/replay_repair.py
```

[这段回放](examples/replay_repair.py)需要 Go 1.18+。它在临时小项目里复现 `my` 和 `rhythm` 两个错误，通过工具注册表应用模型原始编辑，再用同一组测试检查修复和 `yellow` 对照。运行时不请求模型。示例只摘取相关逻辑，不含独立验收集。

### 如何读懂快速体验的输出

[示例](examples/bugfix/README.md)中的函数始终返回 0。[演示脚本](examples/repair_demo.py)只批准预设的编辑与测试，结束时清理临时目录。可在[调用链](ARCHITECTURE.md#源码导读)中逐步核对下面的输出。

```text
1. Pytest caught the bug: assert 0 == 6
2. Edit preview (temporary copy only)
-'    return 0\n'
+'    return sum(n for n in values if n % 2 == 0)\n'
3. Final pytest: 2 passed | gate: completed
4. JSONL replay: 20 events, 0 pending calls
```

## 配置模型

使用支持 Chat Completions 和原生工具调用的服务。下面以 DeepSeek 非思考模式为例。[.env.example](.env.example) 仅作参考，程序不会读取 `.env`。未设置 Base URL 时默认连接 OpenAI。

**Bash**

```bash
read -rsp 'API key: ' MINICODEAGENT_API_KEY && echo
export MINICODEAGENT_API_KEY
export MINICODEAGENT_MODEL=deepseek-flash
export MINICODEAGENT_BASE_URL=https://api.deepseek.com
export MINICODEAGENT_DEEPSEEK_THINKING=disabled
python -m minicodeagent doctor
```

**PowerShell 7**

```powershell
$env:MINICODEAGENT_API_KEY = Read-Host "API key" -MaskInput
$env:MINICODEAGENT_MODEL = "deepseek-flash"
$env:MINICODEAGENT_BASE_URL = "https://api.deepseek.com"
$env:MINICODEAGENT_DEEPSEEK_THINKING = "disabled"
python -m minicodeagent doctor
```

`doctor` 只检查本地配置，不验证远端凭据。连接其他服务时移除 DeepSeek 专用变量。以下任务命令会把模型可见的内容发给配置的服务，可能产生费用。请使用不含秘密的工作副本。

### 可选的 DeepSeek High

在上面的配置中把 `MINICODEAGENT_DEEPSEEK_THINKING` 改为 `high`。主请求默认输出上限为 8192，推理和回答共享额度。启用上下文压缩时可用 `--compact-context 32768 8192`。摘要仍独立限额并关闭思考。

推理字段只在当前客户端内存中用于连续工具调用，不写入会话。重启后若需带着已有回答继续，请先切回 `disabled`。未配置该变量时由服务商决定模式，客户端会拒绝未预期的推理字段。

## 使用

```sh
# 只向模型提供列目录、读取和字面搜索工具
python -m minicodeagent --workspace examples/bugfix --read-only --message "解释测试失败的原因"

# 复制到新目录，目录已存在时请换名
python -c "import shutil; shutil.copytree('examples/bugfix', '.mca-work/bugfix')"
python -m minicodeagent --workspace .mca-work/bugfix --skill verify-public-contract --message "修复 total_even，保留原测试并复验"
```

- 普通运行只保留内存历史。省略 `--message` 进入交互模式，输入 `/exit` 退出。
- 默认编辑模式要求有效改动。若存在可见 Pytest，需要当前修订的验证收据。没有适用测试时可能以 `unverified` 结束。只需分析时使用 `--read-only`。`--task-mode inspect` 只改变完成判定，仍允许申请编辑和命令。
- 修改先显示完整 Diff 与前后哈希。命令显示工作目录、参数和超时。默认拒绝，无交互终端不会自动批准。获批命令以当前用户权限运行，普通 CLI 不提供操作系统沙箱。
- 项目根的 `AGENTS.md` 提供项目约定。Python 环境探测需要单独批准，可用 `--python` 指定绝对路径。内置[公开契约技能](src/minicodeagent/skills/verify-public-contract/SKILL.md)仅在显式选择的调用中生效。

## 持久会话

以下例子使用 Bash。PowerShell 中将第一行改成 `$sid = python -m minicodeagent new --workspace .mca-work/bugfix --title totals`。

```bash
sid=$(python -m minicodeagent new --workspace .mca-work/bugfix --title totals)
python -m minicodeagent resume "$sid" --read-only --message "检查当前代码和测试"
python -m minicodeagent show "$sid"
python -m minicodeagent list
python -m minicodeagent fork "$sid" --title alternative
```

`show` 不调用模型，只显示日志中的最后一轮及未结算操作。它不会重新检查磁盘。Fork 复制历史，默认共享工作区。需要独立文件时先复制目录并指定 `--workspace`。中断后先检查副作用，再用 `resume "$sid" --continue` 续接打开的轮次，按需再次传入只读或技能选项。默认会话目录为 `~/.minicodeagent`，请勿公开原始日志。

查看 `last_turn.local_test_edits` 可以发现本轮通过文件工具创建或修改的疑似测试文件。结合 `verified_revision` 检查验证针对哪个修订。测试文件名无法证明该用例实际执行，Agent 自己写的期望也可能有误。

## 运行机制

```mermaid
flowchart LR
    U[CLI / Session] --> A[AgentLoop]
    A --> C[ContextBuilder + 可选压缩]
    C --> D[组装请求与输出预留]
    D --> M[Chat Completions]
    M -->|输出截断| L[保存终态并停下]
    L --> U
    M -->|工具调用| T[ToolRegistry]
    T -->|写入或命令| P[Diff / 单次批准]
    T -->|读取| W[Workspace]
    P --> W
    W --> E[工具回执与文件指纹]
    E --> A
    M -->|编辑轮次请求结束| G[编辑完成门禁]
    M -->|只读回答| U
    E --> G
    G -->|证据不足且仍有额度| A
    G -->|终态| U
    A --> J[内存或 JSONL 事件]
    J --> C
```

在普通编辑轮次里，Agent 写完测试又反复读取同一版本的已读代码时，工具回执会提醒它申请运行测试。只有剩余额度还允许模型接收测试结果时才提醒，不自动执行命令，不增加预算。是否真的测试、断言是否合理，仍需核对[执行证据](ARCHITECTURE.md#源码导读)。

长会话可显式启用分层压缩。L1 整理空白，L2 提取工具证据，L3 压缩历史前缀，L4 按需调用模型生成结构化摘要。持久会话可加 `--archive-context` 保存原文，允许按受限引用检索。

```sh
python -m minicodeagent --workspace examples/bugfix --read-only --compact-context 32768 4096 --measure-context --message "梳理公开接口"
```

请按模型调整窗口。第二个数是本地输出预留。可选环境变量 `MINICODEAGENT_MAX_OUTPUT_TOKENS` 单独设置主请求的 `max_tokens`，不覆盖摘要上限。启用压缩时，预留量至少要覆盖主请求上限。未指定主请求上限时，High 使用 8192，其他模式沿用服务商默认值。

例如把主请求上限调到 8192，PowerShell 用 `$env:MINICODEAGENT_MAX_OUTPUT_TOKENS='8192'`，Bash 用 `export MINICODEAGENT_MAX_OUTPUT_TOKENS=8192`，再把上例改为 `--compact-context 32768 8192`。模型可能将输出全部用于推理。遇到 `output_length` 时不会执行截断的工具调用。持久会话可先查看当前文件，再通过 `resume --message` 开新一轮。Token 估算与服务商 usage 分开记录。

## 版本与评测

两次历史运行使用相同的 140 道 Aider Polyglot 任务，覆盖六种语言。Harbor 在独立环境验收，每题只计首次结果，评分不可用的题仍在总分母内。

| 版本 | 独立通过 / 计划 | 有效判分 | 评分不可用 |
| --- | ---: | ---: | ---: |
| 历史基线 · v3-broker-2 | 86/140（61.43%） | 124 | 16 |
| job-rc1 · v3-broker-4 | 73/140（52.14%） | 121 | 19 |

以下为单独的定向实验。各行按所在组的计划任务数统计，选题和样本量不同。**当前候选版没有独立的 140 题新成绩。**

| 对照组 | 独立通过 / 计划 | 有效判分 | 评分不可用 |
| --- | ---: | ---: | ---: |
| job-rc2 · v3-broker-2 | 6/12 | 10 | 2 |
| job-rc2 · v3-broker-5 | 6/12 | 11 | 1 |
| job-rc3 · 非思考 4096 | 2/6 | 6 | 0 |
| job-rc3 · 思考 High 4096 | 4/6 | 6 | 0 |
| job-rc4 · 非思考 4096 | 7/24 | 21 | 3 |
| job-rc4 · 思考 High 4096 | 11/24 | 20 | 4 |
| job-rc4 · 思考 High 8192 | 16/24 | 22 | 2 |
| job-rc5 · 非思考 4096 | 16/30 | 25 | 5 |
| job-rc5 · 思考 High 8192 | 18/30 | 25 | 5 |
| 截断专项 · High 8192 | 3/6 | 6 | 0 |
| 截断专项 · High 8192 + 一次恢复 | 2/6 | 5 | 1 |

**job-rc5 独立验证**从未参与上一轮预算选型的任务中按语言各抽 5 题。两组都使用 DeepSeek V4.1 Flash 1214、相同工具与短提示，每题累计输出最多 32768 tokens。23 对共同有效，15 对均通过，6 对均失败，仅 High 通过 2 对。另有 7 对缺分。

High 的请求次数从 525 降到 265，但出现 6 次纯推理截断。按总费用除以独立通过数，单次成功成本约为 US$0.0075，非思考约为 US$0.0077。要求交付文件确有变化时，High 通过 17 题，非思考通过 16 题。增益未达到预设的扩大评测条件，High 保持可选。

**一次恢复能解决什么？** 截断专项从六道曾发生截断的题目重新开始。两组均有 3 题改动交付文件，5 对共同有效结果没有胜负变化。Java Dominoes 恢复了工具调用并写出代码，但公开样例仍失败，独立验收只过 11/13 个用例。参见[失败复盘](ARCHITECTURE.md#截断恢复后的失败案例)。自动切换推理模式未纳入公开 CLI。

job-rc4 选取六种语言各 4 题，每组每题从初始状态独立执行一次，单题累计输出上限相同。按表中三组顺序，**交付源码有变化且通过**分别为 7、9、14 题。两组 High 均有两题保持原代码也能通过。High 4096 另有一槽在本地拒绝后中断，保留原验收通过记录，主统计按缺失处理。

两组 High 共同有效的 19 题中，只有 8192 通过的有 5 题，只有 4096 通过的有 1 题。输出截断从 11 次降至 4 次。定向样本不能外推到全部 140 题。CLI 默认不开启 Skill，也不自动切换模型。私有评测部署与原始记录不包含在 CLI 包内。

## 测试和源码

```sh
python -m pytest -q
python -m pytest -q tests/test_execution_controls.py tests/test_cross_process_resume.py
```

Windows 上如果归档测试报路径过长，请先把临时目录设到较短的可写路径，再运行测试。

[核心循环](src/minicodeagent/agent.py) · [工具和权限](src/minicodeagent/tools/) · [执行证据](src/minicodeagent/execution/) · [上下文](src/minicodeagent/context/) · [会话](src/minicodeagent/session/) · [测试](tests/) · [架构与限制](ARCHITECTURE.md)

项目借鉴 FirstCoder 的执行证据、工具事务和会话设计。参见[来源与第三方许可](THIRD_PARTY_NOTICES.md)。
