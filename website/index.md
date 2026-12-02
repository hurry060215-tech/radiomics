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

<div class="portal-actions"><a class="portal-primary" href="reference/user-guide/local-wizard.html">用桌面向导运行示例</a><a href="quickstart.html">用 Python 提取第一个特征</a></div>

## 使用自己的数据

| 我手头有 | 下一步 |
|---|---|
| 影像和 ROI | [检查 NIfTI 配对并导出特征表](tutorials/09_local_image_features.ipynb)，或先[导入 DICOM 和 RTSTRUCT](reference/user-guide/dicom-rtstruct.md)。 |
| 特征表和结局 | [按患者划分队列，训练模型并查看预测](tutorials/10_local_modeling.ipynb)。 |
| 外院推理包 | 在[本地向导](reference/user-guide/local-wizard.md)中选择“验证外院模型”，先锁定预测，随访结束后再接入结局。 |

[全部教程](tutorials/index.md)也收录瘤周、纵向变化和病理图块分析。查函数用法请看 [API](reference.md)，查特征范围和性能对照请看[验证说明](validation.md)。

```{toctree}
:hidden:
:maxdepth: 3

安装 <installation>
教程 <tutorials/index>
用户指南 <user-guide/index>
生态分工 <guide/ecosystem>
English <en/index>
API <reference>
验证与开发 <development/index>
```
