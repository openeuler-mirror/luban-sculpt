<div style="text-align: center;">
    <H1>Luban-Sculpt：面向国产算力的大模型量化工具</H1>
</div>

Luban-Sculpt 是面向国产化、多芯片异构算力环境的大模型后训练量化工具，提供统一的量化配置、硬件感知调度、模型架构识别及多后端量化执行能力，致力于通过统一的配置与执行流程，降低大模型在不同硬件平台上的量化适配成本。

项目结合硬件能力识别、模型架构适配和多后端量化执行能力，为开发者提供从量化策略配置、校准执行到模型导出与结果校验的一体化工作流程，帮助大模型更便捷地适配异构计算平台。

## 简介

<div style="text-align: center;">
  <img src="../docs/images/introduction.png" width="70%">
</div>

Luban-Sculpt 主要由量化配置、硬件感知引擎、模型架构适配、多后端执行和结果校验等模块组成，各模块可根据模型与硬件环境协同工作。

- **统一量化配置**：采用 Recipe 与 Profile 分离的配置机制，分别描述模型量化策略、校准参数和硬件能力，实现量化任务的统一编排与复用。
- **硬件感知适配**：通过硬件能力描述与量化方案匹配机制，为不同芯片平台选择适合的量化策略和执行后端。
- **模型架构适配**：识别 Dense、MoE 等模型架构差异，按模型结构应用相应的量化策略和层级处理规则。
- **多后端量化执行**：集成 llm-compressor、GPTQModel、msModelSlim、LMSlim 等量化工具链，支持按硬件环境和量化方案选用对应后端。
- **量化方案与结果管理**：支持 FP8、INT8、INT4 等不同精度量化方案（具体可用性取决于后端及硬件），并提供量化结果导出、格式检查和信息报告能力。

## 入门

### 环境准备

建议使用 Python 3.10 及以上版本，并根据所使用的硬件平台安装对应的驱动、计算框架和量化后端依赖。

```bash
git clone https://atomgit.com/openeuler/luban-sculpt.git
cd luban-sculpt

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

> 不同量化后端可能需要额外安装依赖。执行量化任务前，请确认所选后端及硬件环境已经准备完毕

### 快速开始

以 NVIDIA H20 平台上的 Qwen 模型 FP8 量化为例：

```bash
# 查看可用的量化后端
luban-sculpt backends

# 执行量化；将模型路径替换为实际路径
luban-sculpt compress \
  --profile nvidia_h20 \
  --recipe luban_sculpt/recipes/qwen2_5_7b.yaml \
  --precision fp8_dynamic \
  --model-dir /path/to/Qwen2.5-7B-Instruct \
  --output ./output

# 检查并查看量化产物
luban-sculpt validate --model ./output/stage_0_llm_compressor/
luban-sculpt report --model ./output/stage_0_llm_compressor/
```

其中，Profile 描述目标硬件能力，Recipe 描述量化策略与校准配置，Precision 用于指定本次量化采用的精度方案，例如 `fp8_dynamic`、`fp8_block`、`w8a8_int8` 等，其可选值受所选量化后端以及硬件能力的共同约束。用户可通过切换 Profile 和 Recipe，适配其他模型、量化方案和硬件平台。

> 示例命令依赖对应版本的 Recipe、量化后端及 GPU 环境。部分后端在缺少实际工具链时可能仅执行 dry-run，不代表已生成可用于推理的真实量化权重。

更多设计与使用信息可参阅仓库中的 [设计与测试文档](../docs/)、[平台与后端示例](../example/)、[Recipe](../luban_sculpt/recipes/) 和 [Profile](../luban_sculpt/profiles/) 目录。

### llm_compressor 的 Observer 配置

使用 `llm_compressor` 后端时，通常可以省略 Observer 配置。程序优先使用 Recipe 中显式指定的值，其次使用当前安装的 `compressed-tensors` 预设。若预设中的静态量化项缺少 Observer，程序为权重补充 `memoryless_minmax`，为静态输入或输出激活补充 `minmax`。动态激活不自动添加 Observer。

需要自定义时，在阶段的 `llm_compressor` 下使用 `weight_observer`、`input_observer`、`output_observer`，或使用 `observer` 字典（键为 `weights`、`input`、`output`）。程序会先忽略 `null`、空字符串和纯空白字符串。剩余的有效配置不能混用两种写法。例如，`observer: {weights: null, input: minmax}` 保留指定的输入 Observer，权重沿用预设或自动补全。若生成 dry-run 脚本时无法读取后端预设，脚本只保留显式配置。

## 贡献

欢迎社区开发者参与 Luban-Sculpt 的建设，包括功能开发、芯片与后端适配、模型支持、问题反馈和文档完善。您可以通过本仓库的 Issue 反馈问题或建议，并通过 Pull Request 贡献代码。

## 许可证

参见[项目许可证说明](../README.md#许可证)。
