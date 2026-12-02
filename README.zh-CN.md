# radiomics

![Radiomics · Imaging features and validation](website/_static/brand/readme-cover.png)

[![Tests](https://github.com/hurry060215-tech/radiomics/actions/workflows/tests.yml/badge.svg)](https://github.com/hurry060215-tech/radiomics/actions/workflows/tests.yml)
[![Documentation](https://github.com/hurry060215-tech/radiomics/actions/workflows/docs.yml/badge.svg)](https://github.com/hurry060215-tech/radiomics/actions/workflows/docs.yml)
[![107 Original features](https://img.shields.io/badge/Original-107%20features-185b51)](https://hurry060215-tech.github.io/radiomics/latest/reference/features-native.html)
[![软件许可：MIT 和 BSD-3-Clause](https://img.shields.io/badge/license-MIT%20%2B%20BSD--3--Clause-506860)](LICENSE)

**面向 CT/MR 影像组学、跨医院验证与轻量病理的开源 Rust 引擎。** 提供 Python API 和独立 CLI。

[在线文档](https://hurry060215-tech.github.io/radiomics/latest/) · [公开研究图录](https://hurry060215-tech.github.io/radiomics/latest/research-atlas.zh-CN.html) · [正式性能报告](https://hurry060215-tech.github.io/radiomics/latest/reference/radiomics-benchmark-e058439d.html) · [English](README.md)

| 从哪里开始 | 入口 |
|---|---|
| 第一次使用，先看完整示例 | [桌面向导](#运行桌面向导) |
| 安装、平台要求和预编译产物 | [安装指南](https://hurry060215-tech.github.io/radiomics/latest/installation.html) |
| 无数据先跑通 | [快速开始](https://hurry060215-tech.github.io/radiomics/latest/quickstart.html) |
| 逐单元学习或换用自己的数据 | [10 篇 Notebook：8 篇附执行输出，2 篇自备数据](https://hurry060215-tech.github.io/radiomics/latest/tutorials/index.html) |
| 想看真实公开影像 | [IBSI PAT1 CT/ROI](https://hurry060215-tech.github.io/radiomics/latest/tutorials/07_public_ct.html) |
| 真实公开表格的建模演示 | [UCI WDBC的569条记录](https://hurry060215-tech.github.io/radiomics/latest/tutorials/08_public_tabular.html) |
| 使用自己的 NIfTI、ROI、临床表 | [文件驱动研究流程](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/file-workflows.html) |
| 从 CT/MR DICOM 和 RTSTRUCT 开始 | [影像与轮廓导入](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/dicom-rtstruct.html) |
| 导出模型、锁定外院预测并评估 | [跨医院验证](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/training.html#id2) |
| 使用patch、mask、embedding | [轻量病理教程](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/pathology.html) |
| 想核对方法与性能 | [技术报告](https://hurry060215-tech.github.io/radiomics/latest/reference/technical-report.html)、[支持矩阵](https://hurry060215-tech.github.io/radiomics/latest/reference/support-matrix.html) |

```bash
git clone https://github.com/hurry060215-tech/radiomics.git
cd radiomics
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate
python -m pip install .
python -c "import ov_radiomics as rad; print(rad.backend_info())"
python examples/native/01_extract.py --output artifacts/first-extraction
```

源码安装需Rust1.85+及系统链接器；已有Windows/Linux wheel不需要Rust。基础原生流程
不依赖sklearn、SciPy、statsmodels、PyRadiomics、SimpleITK、ov或GPU。wheel不会附带
独立CLI，需要下载对应Actions产物或单独Cargo构建。

## 运行桌面向导

Windows x64 初次体验可以下载[候选工作流](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml)中的 `radiomics-wizard-windows-x86_64`，解压并双击 `Radiomics.cmd`。首次启动用随包 wheel 创建专属环境，需本机有 Python 3.9–3.12 和 Tk。详见[中文向导指南](docs/user-guide/local-wizard.md)。

准备一份源码检出或解压后的对应版本源码包，在装有原生 `ov-radiomics` 的 Python 环境中，从源码根目录运行：

```bash
python examples/wizard/app.py
```

Windows 也可以双击根目录的 **Radiomics.cmd**。在源码目录中，启动器优先使用根目录 `.venv`，其次使用当前环境 PATH 中的 `python`。图形界面需要有桌面显示且支持 Tk（`tkinter`）的 Python；`python -m tkinter` 可打开测试窗口。演示依赖基础安装中的 NumPy、pandas 和 Matplotlib。

进入 **运行示例**，点击 **选择保存位置并运行示例**。向导生成 64 份合成 3D NIfTI、配对 ROI、临床表与标签，每人提取 107 项 Original 特征，再比较影像模型、临床模型和折外概率融合模型。点击 **查看本次结果**，可以检查 ROI 轮廓、逐人特征和留出集 ROC 报告。没有桌面显示时，可在终端运行 `python examples/wizard/app.py --demo-output results/first-demo`，指定一个新的结果目录。

公开源码压缩包可从 GitHub 匿名下载。当前候选二进制通过登录后的 GitHub Actions 下载；待正式发布时，可使用带版本号的 GitHub Release 资产提供稳定的匿名下载地址。PyPI 与 crates.io 发布继续暂缓。项目主体代码使用 MIT，marching-cubes 三角连接表采用 BSD-3-Clause，教程数据遵循各自许可。[安装与文件校验](https://hurry060215-tech.github.io/radiomics/latest/installation.html) · [完整许可声明](LICENSE)

## 功能与教程

核心能力覆盖：标量2D/3D NIfTI、ROI和原生预处理；默认55项Original统计/纹理及11项基础形态；
显式 `python_original_v1` 的3D原生107项（93项一阶/纹理和14项网格/PCA形态）；患者分组的二分类、多分类、回归；原生筛选、模型、统计、评价；
版本化`.rad`保存与无标签外部预测；普通病理图像QC、特征、已有mask统计、严格ID对齐、
切片/患者聚合与真实tile分数覆盖图。具体边界以支持矩阵为准。

教程分开合成演示、真实公开数据和用户已有文件。第08篇使用真实UCI细胞核测量和
B/M结局，按记录ID分组；它不是本包提取的影像组学特征，也不能证明569位独立患者。
合成分数不代表
诊断效果；公开CT为CC-BY-NC-3.0且没有建模结局；真实工作流不会替用户生成结局、
猜患者身份或从DPI推断病理尺度。原始公开CT不入Git。

原生训练/筛选/临床API请显式传 `backend="rust"`。兼容默认可能是可选Python路径；
`auto`只接受原生扩展，不静默回退。测试集不能参与筛选、填补、阈值选择或参数拟合。

本项目参考ov的安装、教程、数据与API文档组织方式，保持独立实现、安装和发布。
最终冻结基准完成 60 个配置和 854 次观测，10 个设有速度目标的配置全部达标。在同一台 Windows x86-64 主机和同一例公开 PAT1 CT 上，原生单线程预载数组和 NIfTI 至导出的中位速度分别为 PyRadiomics 3.0.1 的 **1.991× / 1.563×**。[最终报告](docs/radiomics-benchmark-e058439d.md) · [历史结果 0.400× / 1.225×](docs/radiomics-benchmark-v2-results.md)。
原生 Mean 使用 Neumaier 补偿求和。高动态范围用例的原生结果为 0.5，冻结的 PyRadiomics 结果为 0.0。[标量精度审计](docs/scalar-accuracy-audit.md)。
IBSI采用独立轨道，raw Kurtosis已知定义差异不标为通过。完整结果见技术报告。

没有自动发布PyPI/crates.io、修改版本或修改ov源码。开发、文档预览和反馈方法见
[English README](README.md)、[贡献指南](CONTRIBUTING.md)与[安全说明](SECURITY.md)。
