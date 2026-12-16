# MiniCodeAgent

**Reliable Coding Agent Runtime for Long-Horizon Software Engineering**

![Python 3.11+ · 500+ tests · 6 languages · Offline replay](docs/status.svg)

MiniCodeAgent 是一个用 Python 构建的命令行编程助手。模型在你的项目里读代码、提出修改、运行测试。写入前可以审查 Diff，结束后可以追溯**哪一版代码跑了哪些用例，以及任务为什么停下**。

[快速体验](#installation--quick-start) · [执行轨迹](#demo) · [Benchmark](#benchmark) · [架构与源码](ARCHITECTURE.md) · [连接模型](docs/USAGE.md)

[![真实 Go 修复轨迹。左侧时间线展示从测试失败到修改、复验的过程，右侧是第 84 条编辑回执和差异。](docs/trace.png)](#demo)

## Installation & Quick Start

需要 **Python 3.11+**。下载仓库后在根目录执行一组命令。安装依赖后可以完全离线体验，**无需 API Key**。

**Bash / zsh**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m minicodeagent trace --demo -o replay.html
python examples/repair_demo.py --trace repair.html
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m minicodeagent trace --demo -o replay.html
.\.venv\Scripts\python.exe examples/repair_demo.py --trace repair.html
```

用浏览器打开 **`replay.html`** 查看真实模型的一次 Go 修复，或打开 **`repair.html`** 检查刚刚在本机执行的 Python 修复。两个文件都可独立打开。再次运行时请换一个文件名，导出器会保护已有文件。

## Demo

**沿着失败断言看一次真实编辑。** 在 `replay.html` 搜索事件编号，点右侧的关联编号可跳回调用与审批。

| 事件 | Go · Pig Latin |
| --- | --- |
| `#80` 测试失败 | 模型把 `my` 转成了 `myay`，`rhythm` 也出现同类错误。 |
| `#84` 编辑回执 | 扫描辅音前缀时，遇到非首位的 `y` 就停止。 |
| `#88` 复验 | 保留原测试并重新运行，两个失败消失。 |
| `#98` 结束 | 工具批次用尽，Runtime 标为 `limited`。这次交付的代码通过了外部独立验收。 |

有 Go 1.18+ 时运行 `python examples/replay_repair.py`，在[精简项目](examples/replay_repair.py)中复现失败、原始编辑和三条检查。演示不含外部评分器。

<details>
<summary>本地 Python 修复为什么先报错？</summary>

[离线脚本](examples/repair_demo.py)在临时目录中运行一个[有缺陷的求和函数](examples/bugfix/README.md)。模型决策由脚本提供，编辑、Pytest 和会话回放实际执行。第一次失败是预期行为。修复后应看到 `2 passed | gate: completed` 和 `0 pending calls`。

![本地 Python 修复的终端输出](docs/repair-demo.svg)

</details>

## 运行机制

```mermaid
flowchart LR
    A["Agent Loop"] --> B["上下文投影"] --> C["模型"]
    C -->|工具调用| D["参数校验与按需审批"]
    D --> E["文件与测试回执"]
    E --> F["会话事件"] --> A
    C -->|申请结束| G["修订与验证检查"]
    G -->|缺证据且有预算| A
    G --> H["结果与停止原因"]
```

- **验证当前修订。** [完成门禁](src/minicodeagent/execution/evidence.py)关联工作区指纹与 Pytest 回执。编辑后旧验证失效，其他用例通过不能消除本轮具名失败。
- **按收益压缩。** [L1～L4](ARCHITECTURE.md#预算和分层上下文)依次处理冗余空白、工具摘录、归档与摘要。压缩后重新估算整份请求，只有缩小且能放入预算的投影才会提交。原始事件仍可追溯。
- **从事件恢复。** [持久会话](ARCHITECTURE.md#持久化及恢复)按 JSONL 重建额度、工具状态和未结调用。副作用未知时先确认，避免重复执行。

## 连接自己的项目

[配置模型](docs/USAGE.md)后，在已激活的虚拟环境中运行以下 Bash 命令。普通交互只保留内存历史。用 `new` 创建持久会话可随时导出离线轨迹。

```bash
python -m minicodeagent doctor
sid=$(python -m minicodeagent new --workspace . --title review)
python -m minicodeagent resume "$sid" --read-only --message "说明主要入口和测试方式"
python -m minicodeagent trace --session "$sid" -o trace.html
```

`resume` 会向配置的服务商发送模型可见内容，可能产生费用。默认文件编辑和命令需要逐次确认，**获批命令使用当前账户权限**。只在可信工作区执行。分享轨迹前请核对内容，不要公开原始会话。

## Benchmark

**6 种语言 · 140 道固定任务 · 460 次累计运行 · 7,210 次真实请求 · 46,184,262 tokens**

两次全量评测在同一组 Aider Polyglot 任务上独立验收，历史基线通过 **86/140**，后续全量通过 **73/140**。基线中 C++ 通过 **14/16（87.5%）**，JavaScript 通过 **26/31（83.9%）**。缺分计入分母。当前候选未重新跑全量。

![24 题 High 4096 到 High 8192 截断次数下降 63.6%。另 30 题非思考 4096 到 High 8192 主请求减少 49.5%，输入减少 56.4%。](docs/benchmark.svg)

30 题对照中，通过数从 16 增至 18，输出 tokens 增加 34.0%，估算总费用从 US$0.1240 升至 US$0.1343。High 保持可选。两次全量和五组对照均计入运行总量，同一任务可能出现多次。

[实验设计与分语言结果](docs/BENCHMARK.md) · [截断恢复为何仍会失败](ARCHITECTURE.md#截断恢复后的失败案例) · [汇总数据](docs/cohorts.csv)

## 本地验证

```sh
python -m pytest -q
python docs/recompute.py
```

[GitHub Actions](.github/workflows/ci.yml) 在 Windows 与 Ubuntu 安装发行包、运行测试和离线演示。复算脚本仅使用 Python 标准库。Windows 下如临时路径过长或 Pytest 临时目录不可写，可将当前终端的 `TEMP` 和 `TMP` 指向较短的可写目录。

[源码导读](ARCHITECTURE.md#源码导读) · [更新记录](CHANGELOG.md) · [第三方来源与许可](THIRD_PARTY_NOTICES.md) · 项目自身尚未指定许可证。
