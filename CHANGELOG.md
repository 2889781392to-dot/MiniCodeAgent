# 更新记录

## 0.1.0 · 待发布

### Trace Explorer

- [在线演示](https://2889781392to-dot.github.io/MiniCodeAgent/)收录了 Go、Java 和 JavaScript 三条真实轨迹。可按关键事件跳转，比较工具回执、当前修订和独立验收。
- [本地构建](demo/README.md)使用标准库，生成单个可离线打开的 HTML。普通 CI 不会发布站点。

### 执行与回放

- 新增 `minicodeagent trace --session <UUID> -o trace.html`，从持久会话导出可离线搜索的单文件视图。用 `--demo` 查看脱敏后的 Go 编辑。
- 补充[临时目录修复演示](examples/repair_demo.py)和[真实编辑回放](examples/replay_repair.py)，均可离线运行。
- 编辑完成检查关联工作区修订和 Pytest 用例。具名初始化及清理错误需由同一用例复验，其他绿灯不能抵消失败。
- Windows 路径校验在 Python 3.13 及以上使用 `os.path.isreserved`，保持对设备路径和备用数据流的限制。

### 长任务与模型适配

- L2 按 JSON 实际编码大小筛选工具摘录。持久会话可选按引用检索归档，保留未结工具回执。
- 可选 DeepSeek High 和独立主请求输出上限。上下文预算校验输出预留，截断返回中的工具调用不会执行。

### 工程验证

- 增加 Windows、Ubuntu 的安装和离线回归工作流。
- 发布[历史评测统计、失败分析与复算方法](docs/BENCHMARK.md)。当前改动尚未进行新一轮全量模型评测。
