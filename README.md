# MiniCodeAgent

**一个可以逐步检查代码修改过程的 Python 编程助手。** 模型通过原生 Tool Calling 查找代码、申请编辑、运行测试。你可以在写入前查看差异，也可以在会话结束后核对哪次修改通过了哪些测试。

[快速体验](#installation--quick-start) · [真实编辑回放](#demo) · [架构与源码](ARCHITECTURE.md) · [评测与失败复盘](docs/BENCHMARK.md) · [CI](.github/workflows/ci.yml)

![离线演示输出节选。Pytest 发现实际值 0 与预期 6 不符，工具修改临时副本，两个测试通过，会话回放无未结调用。](docs/repair-demo.svg)

## Installation & Quick Start

需要 **Python 3.11+**。首次安装会下载依赖。以下演示使用脚本提供模型决策，实际执行文件编辑、Pytest 和 JSONL 回放，**无需 API Key**。在仓库根目录选一组命令。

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

第一次测试失败是[示例](examples/bugfix/README.md)预设的缺陷。[脚本](examples/repair_demo.py)只批准演示内的编辑与命令，结束时清理临时副本。看到 `2 passed | gate: completed` 和 `0 pending calls` 即完成。

下文默认已激活虚拟环境。PowerShell 可运行 `.\.venv\Scripts\Activate.ps1`，也可继续用上面的解释器路径代替 `python`。

## Demo

**回放一次真实模型的编辑。** 在 Go Pig Latin 任务中，模型第一次实现把 `my` 错译成 `myay`。看到 `my` 和 `rhythm` 两条失败断言后，它修改了辅音前缀的扫描条件。

```diff
- for cons < n && !isVowel(lower[cons]) {
+ for cons < n && !isVowel(lower[cons]) && !(lower[cons] == 'y' && cons > 0) {
```

装有 Go 1.18+ 时可运行 `python examples/replay_repair.py`。[回放脚本](examples/replay_repair.py)在精简项目中复现两条失败，通过工具注册表应用原始编辑，确认测试未变，再运行原用例和 `yellow` 对照。历史任务通过了独立验收。这里重放的是一次编辑，无需模型，也不包含外部评分器。

## 运行机制

```mermaid
flowchart TD
    U["CLI · 用户任务"] --> A["AgentLoop · 请求与工具预算"]
    A --> C["ContextBuilder · 历史投影与可选压缩"]
    C --> M["模型 · Chat Completions"]
    M -->|工具调用| T["ToolRegistry · 参数与路径校验"]
    T -->|写入或命令| P["显示差异或参数 · 单次审批"]
    P -->|允许| W["Workspace · 文件和进程"]
    T -->|读取| W
    P -->|拒绝| E["事件记录 · 内存或 JSONL"]
    W -->|工具结果与修订指纹| E
    E --> A
    M -->|请求结束编辑| G["完成检查 · 改动与测试证据"]
    G -->|缺证据且有余额| A
    G -->|结束| R["结果与原因"]
```

| 工程问题 | 实现与边界 |
| --- | --- |
| 怎样避免执行错误操作？ | [工具注册表](src/minicodeagent/tools/registry.py)校验参数。文件工具检查工作区边界，编辑批准后复核文件前像。命令以当前用户权限运行，**普通 CLI 没有操作系统沙箱**。 |
| 测试绿了就能结束吗？ | [执行证据](src/minicodeagent/execution/evidence.py)把 Pytest 回执与工作区修订关联。修改后旧通过记录失效，其他用例通过不能清除未解决的失败。自测期望仍可能有误。 |
| 中断后如何继续？ | [Session](src/minicodeagent/session/service.py)按事件恢复已用额度和待处理调用。遇到未知副作用先核对，不自动重放命令。 |
| 上下文装不下怎么办？ | [分层压缩](src/minicodeagent/context/manager.py)按需整理空白、摘录工具结果、归档历史前缀、生成经校验的摘要。原始事件保留。无法安全容纳时停止。 |

想跟一次完整调用，可从[五个源码断点](ARCHITECTURE.md#源码导读)开始，再看[截断恢复后的失败案例](ARCHITECTURE.md#截断恢复后的失败案例)。

## 配置模型

使用支持 Chat Completions 和原生工具调用的服务。[.env.example](.env.example) 仅供参考，程序不会自动读取 `.env`。未设置 Base URL 时默认连接 OpenAI。以下示例显式选择 DeepSeek 非思考模式，模型名请按实际账户填写。

```bash
# Bash
read -rsp 'API key: ' MINICODEAGENT_API_KEY && echo
export MINICODEAGENT_API_KEY
export MINICODEAGENT_MODEL=deepseek-flash
export MINICODEAGENT_BASE_URL=https://api.deepseek.com
export MINICODEAGENT_DEEPSEEK_THINKING=disabled
python -m minicodeagent doctor
```

```powershell
# PowerShell 7
$env:MINICODEAGENT_API_KEY = Read-Host "API key" -MaskInput
$env:MINICODEAGENT_MODEL = "deepseek-flash"
$env:MINICODEAGENT_BASE_URL = "https://api.deepseek.com"
$env:MINICODEAGENT_DEEPSEEK_THINKING = "disabled"
python -m minicodeagent doctor
```

`doctor` 只检查本地配置。连接其他服务时移除 DeepSeek 专用变量。**发送任务会把模型可见内容交给服务商并可能产生费用。** 只读模式同样会发送请求。

```sh
python -m minicodeagent --workspace examples/bugfix --read-only --message "解释测试失败的原因"

# 在新目录中修复。目标已存在时请换名，并同步更新下一行路径。
python -c "import shutil; shutil.copytree('examples/bugfix', '.mca-work/bugfix')"
python -m minicodeagent --workspace .mca-work/bugfix --message "修复 total_even，保留原测试并复验"
```

默认只保留进程内历史。省略 `--message` 可交互运行，用 `/exit` 退出。写入和命令需要确认。要限制为列目录、读文件、搜索，使用 `--read-only`。可用 `--skill verify-public-contract` 显式启用[公开契约检查](src/minicodeagent/skills/verify-public-contract/SKILL.md)。

<details>
<summary>持久会话、项目约定与恢复</summary>

下面的 Bash 示例使用刚才复制的目录。PowerShell 用户将第一行换成 `$sid = python -m minicodeagent new --workspace .mca-work/bugfix --title totals`。

```bash
sid=$(python -m minicodeagent new --workspace .mca-work/bugfix --title totals)
python -m minicodeagent resume "$sid" --read-only --message "检查当前代码和测试"
python -m minicodeagent show "$sid"
python -m minicodeagent list
python -m minicodeagent fork "$sid" --title alternative
```

`show` 读取日志，不访问模型或重新验证磁盘。中断后先核对副作用，再用 `resume "$sid" --continue` 续接打开的轮次，按需再次传入只读或技能选项。Fork 默认共享工作区，需要独立文件时先复制目录并指定 `--workspace`。

项目根的 `AGENTS.md` 可提供约定。Python 解释器探测需要单独批准，也可用 `--python` 指定绝对路径。默认会话目录为 `~/.minicodeagent`，不要公开原始日志。

</details>

<details>
<summary>可选推理、输出上限与上下文压缩</summary>

```sh
python -m minicodeagent --workspace examples/bugfix --read-only --compact-context 32768 4096 --measure-context --message "梳理公开接口"
```

窗口应匹配实际模型。第二个数是本地输出预留，主请求上限由 `MINICODEAGENT_MAX_OUTPUT_TOKENS` 单独设置。启用压缩时，预留至少要覆盖显式上限。估算值与实际服务商用量分开记录。持久会话可加 `--archive-context` 启用按引用检索。

选择 DeepSeek High 时设置 `MINICODEAGENT_DEEPSEEK_THINKING=high`，主请求输出默认上限 8192，示例改用 `--compact-context 32768 8192`。推理和回答共享额度，摘要另行限额。推理字段只在客户端内存中关联，重启后继续已有回答请先切回 `disabled`。遇到 `output_length` 时不会执行截断的工具调用。持久会话可检查文件后用 `resume --message` 开启新一轮。

</details>

## Benchmark

历史两次全量运行使用相同的 140 道 Aider Polyglot 任务，覆盖六种语言。Harbor 对交付代码独立验收，缺分保留在计划分母内。

| 版本 | Pass@1 | 断言失败 | 缺分 |
| --- | ---: | ---: | ---: |
| 历史基线 v3-broker-2 | 86/140（61.43%） | 38 | 16 |
| job-rc1 | 73/140（52.14%） | 48 | 19 |

当前候选未跑新一轮全量评测。job-rc5 的 30 题定向验证中，非思考 4096 通过 16 题，High 8192 通过 18 题。High 请求更少，总费用略高，仍保留为可选项。[分语言结果、配对统计与限制](docs/BENCHMARK.md)

## 本地验证

```sh
python -m minicodeagent --help
python -m pytest -q
```

[GitHub Actions](.github/workflows/ci.yml) 安装发行包，在 Windows 和 Ubuntu 运行离线测试与 Python 演示，Ubuntu 另跑 Go 回放。Windows 临时路径过长时可将 `TEMP` 和 `TMP` 指向较短的可写目录。

本项目参考 [FirstCoder](https://github.com/KomorGiaoGiao/FirstCoder) 的工具事务、执行证据和会话设计。参见[第三方许可与来源](THIRD_PARTY_NOTICES.md)。MiniCodeAgent 自身暂未指定许可证。
