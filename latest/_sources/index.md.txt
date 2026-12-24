---
myst:
  html_meta:
    "property=og:title": "Radiomics · 影像组学与外院验证"
    "property=og:description": "CT/MR 影像组学、107 项 Original 特征、DICOM/RTSTRUCT 导入与跨医院模型验证。"
    "property=og:type": "website"
    "property=og:image": "https://hurry060215-tech.github.io/radiomics/latest/_static/brand/social-preview.png"
    "property=og:image:alt": "Radiomics brand artwork with an illustrated synthetic ROI"
    "twitter:card": "summary_large_image"
---

# 影像组学研究指南

用 CT 或 MR 影像和 ROI 提取特征，结合临床表训练模型，并在独立队列上评价预测结果。

<div class="portal-actions"><a class="portal-primary" href="quickstart.html">运行 Python 示例</a><a href="installation.html">安装</a><a href="reference/user-guide/local-wizard.html">桌面向导</a></div>

[开始第一项 OV 影像研究](tutorials/12_ov_ct_study.ipynb) · [233 人公开 MRI 教程](tutorials/13_public_brain_mri.ipynb) · [保存项目或转换 H5AD](reference/user-guide/cohort-views.md) · [独立包与 OV 功能对照](reference/support-matrix.md)

## 使用自己的数据

| 我手头有 | 下一步 |
|---|---|
| 一批影像和临床资料 | [按编号连接数据并训练模型](reference/user-guide/python-cohort.md)，或[提取小波、LoG 和多尺度特征](reference/user-guide/filters.md)。 |
| 影像和 ROI | [检查 NIfTI 配对并导出特征表](tutorials/09_local_image_features.ipynb)，或先[导入 DICOM 和 RTSTRUCT](reference/user-guide/dicom-rtstruct.md)。 |
| 特征表和结局 | [比较二分类模型并生成报告](reference/user-guide/study.md)，或[训练多分类和回归模型](reference/user-guide/training.md)。 |
| 随访时间与事件 | [绘制 KM 曲线，拟合 Cox 模型并评价时间依赖 AUC](reference/user-guide/survival.md)。 |
| 外院推理包 | 在[本地向导](reference/user-guide/local-wizard.md)中选择“验证外院模型”，先锁定预测，随访结束后再接入结局。 |

[16 套研究课题](recipes/index.md)可单独下载，涵盖单中心、跨院、多序列、瘤周、生境、预后和临床增益。每套都包含模拟数据、质量检查、模型与预测复核。

[全部教程](tutorials/index.md)也收录瘤周、纵向变化和病理图块分析。查函数用法请看 [API](reference.md)，查特征范围和性能对照请看[验证说明](validation.md)。

```{toctree}
:hidden:
:maxdepth: 3

安装 <installation>
研究课题 <recipes/index>
教程 <tutorials/index>
用户指南 <user-guide/index>
生态分工 <guide/ecosystem>
English <en/index>
API <reference>
验证与开发 <development/index>
```
