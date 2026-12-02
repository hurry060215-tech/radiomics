# radiomics

![Radiomics](website/_static/brand/readme-cover.png)

**用 CT 或 MR 影像和 ROI 提取特征，结合临床表建模，再用独立队列评价模型。** 可以使用中文桌面向导、Python 或命令行。

[English](README.md) · [安装](https://hurry060215-tech.github.io/radiomics/latest/installation.html) · [教程](https://hurry060215-tech.github.io/radiomics/latest/tutorials/index.html) · [API](https://hurry060215-tech.github.io/radiomics/latest/reference/api.html)

## 第一次运行

在 Windows 上，按[桌面向导指南](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html)下载并解压候选包，双击 `Radiomics.cmd`，选择 **运行示例**。需要 64 位 Python 3.9–3.12（含 Tk）。示例使用 64 个模拟病例，你可以打开 ROI 预览、107 列特征表和模型比较报告。

使用 Python 时，先按安装指南安装，再运行[第一个特征提取示例](https://hurry060215-tech.github.io/radiomics/latest/quickstart.html)。

## 使用自己的数据

| 手头的数据 | 从这里开始 |
|---|---|
| 影像和 ROI | [从 NIfTI 提取特征](https://hurry060215-tech.github.io/radiomics/latest/tutorials/09_local_image_features.html) · [导入 DICOM 和 RTSTRUCT](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/dicom-rtstruct.html) |
| 特征表和临床结局 | [划分患者、训练模型并评价](https://hurry060215-tech.github.io/radiomics/latest/tutorials/10_local_modeling.html) |
| 其他医院提供的模型 | [导入推理包、锁定预测，再接入随访结局](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html) |

[支持范围](https://hurry060215-tech.github.io/radiomics/latest/reference/support-matrix.html) · [PAT1 性能对照与测量条件（1.991× / 1.563×）](https://hurry060215-tech.github.io/radiomics/latest/reference/radiomics-benchmark-e058439d.html) · [贡献指南](CONTRIBUTING.md) · [开源许可](LICENSE)
