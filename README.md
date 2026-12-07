# LuBan-Sculpt

LuBan-Sculpt 是面向国产算力和异构硬件的大模型后训练量化工具，
支持从量化配置、校准到模型导出和结果校验的工作流程。

- 使用 Recipe 和 Profile 描述量化策略与目标硬件能力。
- 识别 Dense、MoE 等模型架构，并按硬件及精度方案选择量化后端。
- 提供 FP8、INT8、INT4 量化方案及产物检查。可用方案取决于硬件和后端。

## 环境要求

Python 3.10 或以上。实际量化需按平台安装对应驱动、计算框架和量化后端依赖。

## 快速开始

在仓库根目录、已激活的 Python 环境中执行。

```bash
python -m pip install -e .
luban-sculpt backends
luban-sculpt compress --help
```

量化、校验和报告命令见[FP8 示例](doc/usage.md#快速开始)。

## 文档

- [使用手册](doc/usage.md)
- [设计及测试文档](docs/)
- [平台与后端示例](example/)

## 许可证

本项目采用 Apache-2.0 开源许可证。详见 [LICENSE](LICENSE)。
