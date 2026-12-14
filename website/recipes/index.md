# 16 套影像组学课题

每套 Notebook 可以单独运行。先用内置模拟队列生成图表与模型，再按开头的字段说明换成本地资料。运行前[安装当前 wheel](../installation.md) 和 Jupyter。默认分析只用基础包，在本地处理数据。

```python
import ov_radiomics as rad

print(rad.recipes.catalog()[["number", "title"]])
study = rad.recipes.run(1, "my-first-ct")
print(study.metrics[["stage", "model", "auc", "brier"]])
```

打开 `my-first-ct/index.html` 查看结果。命令行等价入口是 `ov-radiomics recipe 1 --output my-first-ct`，每次请选择新目录。[数据清单、参数与重放说明](../reference/user-guide/recipes.md)列出了本地输入要求和可选依赖。

## 建模和独立验证

| 课题 | 研究问题 | 源文件 |
|---|---|---|
| [01 · 单中心 CT 与二分类](01_single_center_ct.ipynb) | 一份 CT 和一份病灶轮廓怎样得到第一张特征表和验证集 ROC？ | {download}`Notebook <01_single_center_ct.ipynb>` |
| [02 · 外院锁定预测与延迟揭盲](02_external_validation.ipynb) | 另一家医院只有推理包和本地影像，随访结束后怎样核实预测未被改动？ | {download}`Notebook <02_external_validation.ipynb>` |
| [03 · 影像、临床和联合模型](03_clinical_fusion.ipynb) | 如何让临床模型、影像模型和两个联合方案在同一批患者上公平比较？ | {download}`Notebook <03_clinical_fusion.ipynb>` |
| [04 · 多分类与一对其余](04_multiclass_ovr.ipynb) | 将三个病理类别同时建模，和针对某一个类别单独拟合有什么区别？ | {download}`Notebook <04_multiclass_ovr.ipynb>` |
| [05 · 连续结局与残差](05_regression.ipynb) | 预测连续指标时，如何检查模型在高值、低值附近是否存在系统偏差？ | {download}`Notebook <05_regression.ipynb>` |

## 区域、序列与随访

| 课题 | 研究问题 | 源文件 |
|---|---|---|
| [06 · 瘤内与瘤周](06_peritumoral.ipynb) | 病灶外三毫米的组织能否改变同一患者的预测？ | {download}`Notebook <06_peritumoral.ipynb>` |
| [07 · 多层同心瘤周环](07_layered_rings.ipynb) | 距肿瘤边界不同距离的区域怎样分开测量并排除环间重叠？ | {download}`Notebook <07_layered_rings.ipynb>` |
| [08 · 增强 CT 多期融合](08_multiphase_ct.ipynb) | 动脉期、静脉期和延迟期的特征怎样配准、拼接与比较？ | {download}`Notebook <08_multiphase_ct.ipynb>` |
| [09 · 多序列 MRI 与 ADC](09_multisequence_mri.ipynb) | 定性 MR 序列和定量 ADC 怎样保留各自单位并进入同一个模型？ | {download}`Notebook <09_multisequence_mri.ipynb>` |
| [10 · 三次随访的 Delta 特征](10_delta.ipynb) | 怎样在同一病灶的治疗前、中、后检查中，核对变化方向与预测时间点？ | {download}`Notebook <10_delta.ipynb>` |

## 生境与空间异质性

| 课题 | 研究问题 | 源文件 |
|---|---|---|
| [11 · 训练集共享的 Habitat 分区](11_habitats.ipynb) | 如何让 H1、H2、H3 在不同患者之间沿用同一套分区规则？ | {download}`Notebook <11_habitats.ipynb>` |
| [12 · 瘤内空间异质性 ITH](12_ith.ipynb) | 区域占比接近时，怎样区别成片分布与散在碎片？ | {download}`Notebook <12_ith.ipynb>` |

## 生存、多中心和临床增益

| 课题 | 研究问题 | 源文件 |
|---|---|---|
| [13 · KM、Cox 与生存评价](13_survival.ipynb) | 面对不同随访长度，如何报告风险比、比例风险诊断和固定时点的预测？ | {download}`Notebook <13_survival.ipynb>` |
| [14 · LASSO Cox 与 Elastic Net](14_lasso_cox.ipynb) | 当影像候选变量很多时，怎样避免先在全队列选变量再验证？ | {download}`Notebook <14_lasso_cox.ipynb>` |
| [15 · 多中心 ComBat 校正](15_combat.ipynb) | 怎样判断中心效应减弱后，模型在同一批验证患者上的表现是否也改变？ | {download}`Notebook <15_combat.ipynb>` |
| [16 · 临床增益与个体解释](16_clinical_increment.ipynb) | 增加影像变量后，同一批患者的概率、排序和风险分层分别改变了多少？ | {download}`Notebook <16_clinical_increment.ipynb>` |

网页输出均使用模拟数据。生存模型的多行预测按患者、特征组和算法计数。拆分同一来源的数据只能用于流程演练。真实跨院结论需要独立来源、合法关联核查及明确的随访终点。

```{toctree}
:hidden:
:maxdepth: 1

01_single_center_ct
02_external_validation
03_clinical_fusion
04_multiclass_ovr
05_regression
06_peritumoral
07_layered_rings
08_multiphase_ct
09_multisequence_mri
10_delta
11_habitats
12_ith
13_survival
14_lasso_cox
15_combat
16_clinical_increment
```
