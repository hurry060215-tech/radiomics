# radiomics

![Radiomics](website/_static/brand/readme-cover.png)

**ov-radiomics** 是独立的开源影像组学 Python 包。用 Rust 核心从 CT 或 MR 提取特征，结合临床资料建模，完成独立验证和生存分析。

[English](README.md) · [安装](https://hurry060215-tech.github.io/radiomics/latest/installation.html) · [教程](https://hurry060215-tech.github.io/radiomics/latest/tutorials/index.html) · [16 套研究课题](https://hurry060215-tech.github.io/radiomics/latest/recipes/index.html) · [API](https://hurry060215-tech.github.io/radiomics/latest/reference/api.html)

## 第一次运行

按安装指南安装对应平台的 wheel。下面的三维体模与二分类模拟队列可以分别运行。

```python
import ov_radiomics as rad

scan = rad.Radiomics.from_images(rad.datasets.phantom())
print(len(scan.features))  # 107

result = rad.study.analyze_study(None, demo=True)
print(result.metrics[["stage", "model", "auc", "brier"]])
result.save("binary-demo")
```

打开 `binary-demo/index.html` 查看报告。[完整 Python 示例](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/python-cohort.html) · [Windows 桌面向导](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html)

运行 `ov-radiomics recipe 1 --output ct-example`，打开 `ct-example/index.html` 查看从 CT 测量到模型复核的全过程。运行 `ov-radiomics recipe 1 --templates --output ct-input`，生成自己的研究需要填写的 CSV 表。

**OmicVerse 用户**可在包含适配层的 OV 环境中安装独立 wheel，通过 [`ov.radiomics` 运行相同示例](https://hurry060215-tech.github.io/radiomics/latest/guide/ecosystem.html)。OmicVerse 2.5.0 发布在适配层合并之前，可直接使用上面的独立入口。

运行 `ov-radiomics doctor` 核对环境。三维 Original 配置提取 107 列。Wavelet、LoG 和 LBP 需 `filters` 扩展。DICOM 限于指南声明的未压缩、经典单帧 CT/MR 范围。补偿求和用于 Mean，具体见[验算边界](https://hurry060215-tech.github.io/radiomics/latest/validation.html)。

## 使用自己的数据

| 手头的数据 | 从这里开始 |
|---|---|
| 影像和 ROI | [从 NIfTI 提取特征](https://hurry060215-tech.github.io/radiomics/latest/tutorials/09_local_image_features.html) · [导入 DICOM、RTSTRUCT 或 SEG](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/dicom-rtstruct.html) |
| 多尺度影像 | [小波、LoG 和 LBP 特征](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/filters.html) |
| 特征表和临床结局 | [特征筛选、模型比较与分中心评价](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/study.html) |
| 随访时间和事件 | [KM、Cox 和时间依赖 ROC](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/survival.html) |
| 有诊断与人工 ROI 的公开脑肿瘤 MRI | [233 人的患者级五折研究](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/public-brain-mri.html) |
| 其他医院提供的模型 | [导入推理包、锁定预测，再接入随访结局](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/local-wizard.html) |

[支持范围](https://hurry060215-tech.github.io/radiomics/latest/reference/support-matrix.html) · [PAT1 性能对照与测量条件（1.991× / 1.563×）](https://hurry060215-tech.github.io/radiomics/latest/reference/radiomics-benchmark-e058439d.html) · [贡献指南](CONTRIBUTING.md) · [开源许可](LICENSE)
