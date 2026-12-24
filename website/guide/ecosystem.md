# 生态分工：影像工具、组学接口与独立核心

[English](../en/ecosystem.md) · [安装](../installation.md)

独立包负责明确范围内的特征提取和建模。OmicVerse 的可选适配层提供命名空间入口，
保留独立安装、计算核心和许可证边界。用户可以直接使用独立包或 CLI。

## 从 OmicVerse 进入影像组学

从[双入口 Notebook](../tutorials/12_ov_ct_study.ipynb)开始。先运行 `ov-radiomics doctor`，需强制检查 OV 时运行 `ov-radiomics doctor --require-ov --json`。

OmicVerse 于 2026 年 12 月 20 日合并了[可选适配层 #1096](https://github.com/omicverse/omicverse/pull/1096)。[OmicVerse 2.5.0](https://github.com/omicverse/omicverse/releases/tag/v2.5.0) 发布在合并之前，该版本没有 `ov.radiomics`。是否可用取决于当前解释器中实际安装的两个包。

1. 按[安装指南](../installation.md)安装独立 wheel。在只需要影像分析时可直接使用 `import ov_radiomics as rad`。
2. 在相同环境中使用已包含该入口的 OmicVerse。本次核对使用了 [OmicVerse 源码 d8e106a](https://github.com/omicverse/omicverse/tree/d8e106a6c00b60861884aad0535a0972cff2bb37)。无需改动当前稳定版环境，建议在独立环境中试用。
3. 检查模块、原生接口和示例数量。当前候选是 0.1.1，原生接口修订号为 6。早期部分 0.1.0 开发构建共用版本号，仍需核对制品摘要。

```python
import omicverse as ov

rad = ov.radiomics
print(rad.backend_info())
print(len(rad.Radiomics.from_images(rad.datasets.phantom()).features))  # 107
print(len(rad.recipes.catalog()))  # 16
```

如遇 `AttributeError`，先检查 `"radiomics" in dir(ov)`。若适配层能找到但缺少独立包或某项工作流，检查 wheel 来源与上面的运行结果。当前 OV 安装元数据尚未启用 `radiomics` 扩展依赖。完整演练见[16 套研究课题](../recipes/index.md)。

## 我的操作可以从哪里调用

[逐项功能对照](../reference/support-matrix.md)列出独立 API、已合并的 OV 入口、额外依赖、示例和核验边界。两种入口都用同一个独立 wheel 计算。下面的命令以独立包导入名 `rad` 和 OmicVerse 导入名 `ov` 为准。

| 操作 | 独立包 | 已合并的 OV 入口 |
|---|---|---|
| 从阅片序列接入影像和 ROI | `rad.io.from_dicom_series` | `ov.radiomics.io.from_dicom_series` |
| 读取带有字段定义的特征表 | `rad.read_study` | `ov.radiomics.io.read_study` |
| 以明确的预测列训练 | `rad.train_models` | `ov.radiomics.Radiomics.train`，在队列实例上调用 |
| 从已存队列恢复分析 | `rad.read` | `ov.radiomics.Radiomics.load` |
| 回读影像 H5AD | `rad.Radiomics.from_anndata` | `ov.radiomics.Radiomics.from_anndata` |
| 查看 LASSO 系数与折内损失 | `rad.plot_lasso_path` 和 `rad.plot_lasso_cv` | 同一环境直接导入独立包 |
| 病理图块分析 | `rad.pathology` | 图块表可用 `ov.radiomics.interop` 交接，病理计算直接用独立包 |

要从阅片开始，可运行[斜轴 CT 与 RTSTRUCT 示例](../reference/user-guide/physical-imaging.md)。保存和重载见[影像研究对象与 H5AD](../reference/user-guide/cohort-views.md)。[上游 PR #1156](https://github.com/omicverse/omicverse/pull/1156) 单列检索、附加入口和报告支持。是否可用请以实际安装的 OV 版本为准。

## 选择入口

| 入口 | 主要职责 | 维护与依赖边界 |
|---|---|---|
| `ov.radiology` | DICOM 几何、测量、阅片 | 由 OmicVerse 维护的影像工具 |
| `ov.radiomics` | 对独立组学包的可选、延迟访问 | 适配代码位于 OmicVerse 仓库 |
| `ov_radiomics` | 明确的原生特征子集、具名表格、建模和评价 | 独立发行的 MIT 包 |
| `radiomics` CLI | 文件驱动提取、训练和预测 | 调用共享 Rust 核心，不需要 Python |

在安装了独立 wheel 的环境中可以直接使用 `import ov_radiomics as rad`。
当前 OmicVerse 环境包含适配层时也可以使用 `from omicverse import radiomics as rad`。
两者共用 `rad.datasets.phantom()`、`rad.Radiomics.from_images(...)`、
`rad.study` 和 `rad.survival`。[独立包研究示例](../tutorials/11_python_study.ipynb)

```{mermaid}
flowchart TD
    A[ov.radiology：几何、测量、阅片] -->|显式提供影像与 mask| C[独立 ov_radiomics 包]
    B[ov.radiomics：可选延迟适配] -->|独立安装边界| C
    C --> D[共享 Rust 核心]
    E[独立 radiomics CLI] --> D
```

独立包使用可选 DICOM 适配器导入受支持的影像与勾画。若需 AnnData 视图，
`cohort.to_anndata()` 以样本为行、数值特征为列，保留样本编号和测量协议。

适配层按需加载独立包，独立包无需依赖 OmicVerse。接入范围以[公开导出列表](https://github.com/omicverse/omicverse/blob/d8e106a6c00b60861884aad0535a0972cff2bb37/omicverse/radiomics/__init__.py)为准。在两种入口之间切换时，可统一使用 `rad.io.read_study` 和 `rad.io.convert_rtstruct`。部分独立包顶层函数只可通过独立包访问。

独立包使用 MIT；OmicVerse 使用 GPL-3.0。GPL 项目可引用 MIT 包；不能把 GPL 实现
复制回独立包后按 MIT 发布。详情见[贡献政策](../contributing.md)。

原生、可选 Python 和明确暂缓的范围见[能力边界](../reference/native-boundaries.md)。
共享核心不意味着所有旧 Python 结果对象都支持原生绘图或序列化。

## 文档版本与后续工作

`latest/` 跟随维护分支，`v0.1.0/` 保留实际发行标签对应的历史文档。页脚的提交号说明本次页面由哪个源码版本生成。

Read the Docs、conda-forge 和 Docker 发行均为后续事项，不属于本轮发布承诺。
