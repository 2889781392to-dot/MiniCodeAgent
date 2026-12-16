# 第三方来源和声明

- 独立评测使用 [Harbor](https://github.com/harbor-framework/harbor) 与 [Aider Polyglot Benchmark](https://github.com/Aider-AI/polyglot-benchmark) 的六语言任务子集。公开版本只提供汇总结果、脱敏回放及案例分析，未捆绑题库、评测测试或原始会话。
- [Go 演示](examples/replay_repair.py)与[轨迹中的编辑片段](src/minicodeagent/trace-demo.json) 取材于 [Exercism Go](https://github.com/exercism/go/tree/514d499c3d7ea7e9d03fc52fbe6774cbc6a5e0b3) 的 Pig Latin 任务。演示保留了一次模型编辑的前后片段，使用精简函数和三个示例输入。参见 [Exercism Go 的 MIT 许可与版权声明](docs/licenses/Exercism-Go-MIT.txt)。
- **FirstCoder** 为架构研究参考，涵盖 Agent Loop、工具事务、会话回放与上下文投影。代码和测试以本项目的接口及行为验证。参照提交为 `3856a10203bc21b8f78a7060be3a99bc44f2e0ac`。 [FirstCoder 源码](https://github.com/KomorGiaoGiao/FirstCoder/tree/3856a10203bc21b8f78a7060be3a99bc44f2e0ac) · [FirstCoder 许可原文](docs/licenses/FirstCoder-MIT.txt)
- [Trace Explorer](demo/README.md) 的 Java 和 JavaScript 案例仅展示 MiniCodeAgent 运行元数据、公开自测现象与复盘说明，不分发原题实现或外部评分测试。
- Python SDK 及测试依赖通过项目元数据安装，各依赖采用其上游许可。 [依赖配置](pyproject.toml)

MiniCodeAgent 暂未声明项目许可证。以上第三方许可仅适用于各自的材料。
