# 快速开始与学习路线

先完成[安装](installation.md)。以下内置示例和[教程 11](tutorials/11_python_study.ipynb)只需当前 wheel，脚本示例使用完整仓库。

## 直接用 Python 包

在安装好的环境中，使用内置的三维模拟影像和独立的模拟研究表。以下步骤可离线运行。

```python
import ov_radiomics as rad

scan = rad.Radiomics.from_images(rad.datasets.phantom())
print(len(scan.features))  # 107

result = rad.study.analyze_study(None, demo=True)
print(result.metrics[["stage", "model", "auc", "brier"]])
result.save("binary-demo")
```

打开 `binary-demo/index.html`。下一步可用[自己的影像与临床资料](reference/user-guide/python-cohort.md)、[滤波特征](reference/user-guide/filters.md)或[生存分析](reference/user-guide/survival.md)。

## 从课题直接开始

运行 `ov-radiomics recipe 1 --output ct-example` 可从模拟影像与 ROI 开始，一次完成测量、建模、画图和重放。运行 `ov-radiomics recipe 1 --templates --output ct-input` 生成填写本院资料的空白表。其余主题见 [16 套研究课题](recipes/index.md)。

(wheel-example)=
## 在任意目录提取六个体素的均值

在安装 wheel 的解释器中运行以下代码。六个体素的值依次为 1、1、2、2、3、3，ROI 覆盖全部体素，预期均值为 2.0。

```{literalinclude} _static/wheel_quickstart.py
:language: python
```

也可{download}`下载同一示例 <_static/wheel_quickstart.py>`后运行。

## 从完整仓库运行文件示例

```bash
python -c "import ov_radiomics as rad; print(rad.backend_info())"
python examples/native/01_extract.py --output artifacts/first-extraction
```

检查 `artifacts/first-extraction/python-api/features.csv`：三行样本的 `original_shape_basic_VoxelCount` 都为24，`original_shape_basic_Volume_mm3` 都为576。`diagnostics.csv`给出失败/质量信息，`config.json`记录实际参数与实现标识。这是合成软件演示，不是临床数据。

## 用Notebook理解每一步

```bash
jupyter lab
```

打开 `website/tutorials/` 下的 Notebook。01–08 附逐步代码和执行输出。09–10 使用自备数据，结果保存在本机。重新运行时使用新的输出目录，依次执行环境、ID 和数据检查单元。

| 目标 | 教程 | 数据性质 |
|---|---|---|
| 理解几何和特征 | [01 基础提取](tutorials/01_extract.ipynb) | 自建小型NIfTI |
| 影像＋临床、共享划分与融合 | [02 二分类](tutorials/02_image_clinical_binary.ipynb) | 固定合成患者/病灶 |
| 换任务，不把类别当连续值 | [03 多分类与回归](tutorials/03_multiclass_regression.ipynb) | 固定合成表格 |
| 多区域、Delta与局部生境 | [04 研究组合](tutorials/04_regions_delta_habitat.ipynb) | 合成配对数据 |
| patch到患者及图像导出 | [05 轻量病理](tutorials/05_patch_patient.ipynb) | 合成RGB图像 |
| embedding按ID绑定与局部概率 | [06 Embedding](tutorials/06_embedding_overlay.ipynb) | 合成embedding与显式坐标 |
| 真实公开文件、许可与ROI预览 | [07 公开CT](tutorials/07_public_ct.ipynb) | IBSI PAT1真实公开CT/GTV |
| 真实数值与真实标签的原生训练 | [08 公开表格](tutorials/08_public_tabular.ipynb) | UCI WDBC，569条记录、30项细胞核测量 |
| 本地影像与 ROI 提取 | [09 自备影像](tutorials/09_local_image_features.ipynb) | 自备图像、掩膜、样本与患者标识 |
| 固定分组训练与预测 | [10 本地建模](tutorials/10_local_modeling.ipynb) | 自备特征表、研究分组与实际结局 |

## 换成自己的文件

批处理和自己的研究优先用 `examples/real/` 的文件入口：

```bash
python examples/real/nifti_extract.py --help
python examples/real/train_table.py train --help
python examples/real/train_table.py predict --help
python examples/real/patch_features.py --help
```

这些入口接受已有文件，不创建临床结局，不根据行数猜测患者或tile身份。先读[输入契约](reference/user-guide/input-contracts.md)，再按[文件工作流](reference/user-guide/file-workflows.md)构建自己的清单和列角色配置。

错误排查见[结果解读与常见错误](reference/user-guide/results-and-errors.md)。保留完整报错、`backend_info()`、配置和脱敏表头，不要直接上传患者影像或临床表到公开issue。
