# 连接模型与管理会话

[安装与离线演示](../README.md#installation--quick-start) · [事件与恢复](../ARCHITECTURE.md#持久化及恢复)

在仓库根目录激活虚拟环境后运行。PowerShell 可执行 `.\.venv\Scripts\Activate.ps1`，也可直接使用 `.\.venv\Scripts\python.exe` 代替 `python`。

## 导出执行轨迹

已保存的会话可用 `python -m minicodeagent list` 查找。将下面的 UUID 替换为会话 ID。如创建时指定了数据目录，导出时也要传入相同的 `--data-root`。

```sh
python -m minicodeagent trace --session UUID -o trace.html
```

用浏览器打开新文件。点 **Issues** 定位失败或拒绝，选择 **Edits** 和 **Tests** 对照修改与复验。点击右侧的事件编号可以回到模型调用或审批。**Context** 只展示已经提交的压缩，节省量来自本地估算。导出无需凭据，不重新执行历史操作。

本地会话使用文件别名，省略源码、命令参数、原始对话和工具输出。页面仍包含操作顺序、相对时间和已记录的用量，请先审阅再分享。公开演示中的代码片段经过单独筛选。

## 配置模型

使用支持 Chat Completions 和原生工具调用的服务。[.env.example](../.env.example) 仅供参考，程序不会自动读取 `.env`。未设置 Base URL 时默认连接 OpenAI。以下示例显式选择 DeepSeek 非思考模式，模型名请按实际账户填写。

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

默认只保留进程内历史。省略 `--message` 可交互运行，用 `/exit` 退出。写入和命令需要确认。要限制为列目录、读文件、搜索，使用 `--read-only`。可用 `--skill verify-public-contract` 显式启用[公开契约检查](../src/minicodeagent/skills/verify-public-contract/SKILL.md)。

<details>
<summary>持久会话、项目约定与恢复</summary>

下面的 Bash 示例使用刚才复制的目录。PowerShell 用户将第一行换成 `$sid = python -m minicodeagent new --workspace .mca-work/bugfix --title totals`。

```bash
sid=$(python -m minicodeagent new --workspace .mca-work/bugfix --title totals)
python -m minicodeagent resume "$sid" --read-only --message "检查当前代码和测试"
python -m minicodeagent show "$sid"
python -m minicodeagent trace --session "$sid" -o trace.html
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
