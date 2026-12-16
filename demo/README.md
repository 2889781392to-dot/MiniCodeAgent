# Trace Explorer

[在线打开](https://2889781392to-dot.github.io/MiniCodeAgent/) · [CLI 导出自己的会话](../docs/USAGE.md#导出执行轨迹)

选择案例后，用带编号的按钮定位关键事件。点 **Issues** 看失败或拒绝，点 **Edits** 与 **Tests** 对照改动和复验。详情中的编号可跳回原请求和审批。浏览器前进、后退可切换案例。

| 回放 | 事件 | 本地证据 | 外部验收 |
| --- | ---: | --- | --- |
| [Pig Latin](https://2889781392to-dot.github.io/MiniCodeAgent/#pig-latin) | 98 | #80 观察到两个错误，#84 改动生产文件，#88 用同一命令复验 | 通过 |
| [Dominoes](https://2889781392to-dot.github.io/MiniCodeAgent/#dominoes) | 99 | #22 输出截断，#82 提交 L2 压缩，#98 测试仍失败，#99 本地预算停止 | 11/13，未通过 |
| [Go Counting](https://2889781392to-dot.github.io/MiniCodeAgent/#go-counting) | 93 | #13 写入生产文件，#65 更改预期坐标，#80 再次写入测试，#84 八条自测全绿 | 未通过 |

**证据边界。** 这是三次独立执行的脱敏切片，不能合并为通过率。保留了事件顺序、相对时间、工具状态和已记录的主模型用量。Go 运行中的一项执行状态不确定，未自动补为成功。Java 的压缩节省来自历史事件，最后一次请求的容量差来自同配置离线复算，未计为服务商用量。JavaScript 的自测改动本身不能证明改错了测试，也不能证明实现已修复。

## 本地构建

在仓库根目录运行 `python demo/build.py`，浏览器打开 `demo/_site/index.html`。只需要 Python 3.11+ 标准库，无需服务器。生成的单个文件内嵌样式、脚本和三个案例，可离线使用。

[构建脚本](build.py)只接受三份已审阅且内容指纹匹配的投影，复用 [CLI HTML 模板](../src/minicodeagent/trace.html)。除人工筛选的 Go 片段和少量自测事实外，原始对话、工具参数、文件路径、测试日志、工作区和评测材料均不进入页面。请勿把自己的 Session 放入本目录。

[普通 CI](../.github/workflows/ci.yml)只构建和验证。[Pages 工作流](../.github/workflows/pages.yml)限定在 main 手动运行，只发布构建目录。
