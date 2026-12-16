# MiniCodeAgent

**Reliable Coding Agent Runtime for Long-Horizon Software Engineering**

[![CI](https://github.com/2889781392to-dot/MiniCodeAgent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/2889781392to-dot/MiniCodeAgent/actions/workflows/ci.yml) ![Python 3.11+ · 500+ tests · 6 languages · Offline replay](docs/status.svg)

MiniCodeAgent 是一个 Python 编程助手。你可以在终端审查模型提出的修改，批准编辑和测试，并沿着执行记录追溯**哪次改动解决了失败，哪些结论还缺少证据**。

**[▶ Live Demo · 在线查看三条真实轨迹](https://2889781392to-dot.github.io/MiniCodeAgent/)**　无需安装或 API Key

[本地体验](#installation--quick-start) · [架构与源码](ARCHITECTURE.md) · [Benchmark](#benchmark) · [连接模型](docs/USAGE.md)

[![Trace Explorer。切换案例，沿失败、修改、复验和独立验收查看工具回执。](docs/trace.png)](https://2889781392to-dot.github.io/MiniCodeAgent/)

## Demo

| 真实任务 | 值得追踪的瞬间 |
| --- | --- |
| [Go · Pig Latin](https://2889781392to-dot.github.io/MiniCodeAgent/#pig-latin) | 两个单词转换失败。改动一处循环条件后，原测试和独立验收均通过。 |
| [Java · Dominoes](https://2889781392to-dot.github.io/MiniCodeAgent/#dominoes) | L2 压缩节省了约 1,444 个输入 tokens，后续请求为什么仍然超出窗口？ |
| [JavaScript · Go Counting](https://2889781392to-dot.github.io/MiniCodeAgent/#go-counting) | 自建测试从失败变成 8 项全绿。改动发生在测试还是生产代码里？ |

选择关键事件，点击编号回到原调用与审批。页面只回放[脱敏后的历史记录](demo/README.md)，不会执行代码或连接模型。

## Installation & Quick Start

需要 **Python 3.11+**。在仓库根目录执行以下命令，安装依赖后可离线运行。

**Bash / zsh**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m minicodeagent trace --demo -o replay.html
python examples/repair_demo.py --trace repair.html
```

<details>
<summary>Windows PowerShell</summary>

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m minicodeagent trace --demo -o replay.html
.\.venv\Scripts\python.exe examples/repair_demo.py --trace repair.html
```

</details>

打开 `replay.html` 回放 Go 编辑，打开 `repair.html` 检查刚刚运行的 Python 修复。导出时请使用新的文件名。

<details>
<summary>为什么第一次测试会失败？</summary>

[演示脚本](examples/repair_demo.py)把有缺陷的求和函数复制到临时目录。脚本提供模型决策，实际执行编辑、Pytest 和 JSONL 回放。最终应看到 `2 passed | gate: completed` 和 `0 pending calls`。

![本地 Python 修复的终端输出](docs/repair-demo.svg)

装有 Go 1.18+ 时，还可用 `python examples/replay_repair.py` 在精简项目中复现 Pig Latin 的失败、原始编辑和三条检查。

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

[配置模型和持久会话](docs/USAGE.md)后，可以用 `minicodeagent trace --session <UUID> -o trace.html` 导出自己的离线轨迹。只在可信项目中批准命令，命令将使用当前账户的权限。

## Benchmark

**6 种语言 · 140 道固定任务 · 460 次累计运行 · 7,210 次真实请求 · 46,184,262 tokens**

两次历史全量评测使用同一组 Aider Polyglot 任务，独立验收分别通过 **86/140** 和 **73/140**，缺分计入分母。首轮 C++ 通过 14/16，JavaScript 通过 26/31。累计用量还包含五组对照实验。

![24 题 High 4096 到 High 8192 的截断次数下降 63.6%。另 30 题非思考 4096 到 High 8192 主请求减少 49.5%，输入减少 56.4%。](docs/benchmark.svg)

30 题对照中，通过数从 16 增至 18，输出 tokens 增加 34.0%，估算总费用从 US$0.1240 升至 US$0.1343。High 保持可选。

[实验设计与分语言结果](docs/BENCHMARK.md) · [截断恢复为何仍会失败](ARCHITECTURE.md#截断恢复后的失败案例) · [汇总数据](docs/cohorts.csv)

## 本地验证

```sh
python -m pytest -q
python docs/recompute.py
```

[GitHub Actions](.github/workflows/ci.yml) 在 Windows 与 Ubuntu 安装发行包、运行测试和离线演示。复算脚本仅使用 Python 标准库。Windows 下如临时路径过长或 Pytest 临时目录不可写，可将当前终端的 `TEMP` 和 `TMP` 指向较短的可写目录。

[源码导读](ARCHITECTURE.md#源码导读) · [更新记录](CHANGELOG.md) · [第三方来源与许可](THIRD_PARTY_NOTICES.md) · 项目自身尚未指定许可证。
