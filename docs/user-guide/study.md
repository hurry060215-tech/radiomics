# 二分类研究与分中心评价

从预先划分的患者表出发，先在训练组完成变量处理、特征筛选和模型拟合，再用留出组计算模型表现。Python 接口可以在内存中读取每张表，也可生成本地 HTML 报告、CSV 表和 PNG/PDF 图。安装包含 Rust 扩展的基础包后即可运行。

## 跑通示例

```python
from ov_radiomics import study

result = study.analyze_study(None, demo=True)
print(result.summary["n_included"])
print(result.metrics[["stage", "model", "auc", "brier"]])
print(result.tables["odds_ratios"])
print(result.exclusions)
result.save("results/study-demo")
```

打开 `results/study-demo/index.html`。固定种子模拟了 312 名患者，其中 2 人缺少结局，191 人进入训练组，119 人进入留出组。留出组包含 3 个模拟中心。可用 `demo.csv` 查看输入格式，示例数值仅用于检查流程。

同一示例也可以从命令行启动。每次保存选择新目录或空目录。

```console
python -m ov_radiomics.study --demo --output results/study-cli
```

## 换成自己的患者表

使用 pandas DataFrame 或 UTF-8 CSV。每位患者一行，多次扫描或多个病灶应按预先规定的方法归并。若需保留多个病灶并按患者分折，参见[三任务原生训练](training.md)。

| 字段 | 分析约定 |
|---|---|
| 患者编号 | 唯一、完整，在训练与留出两组间也必须唯一。CSV 中保留前导零。 |
| 结局 | 训练组须包含两个类别。用 `positive` 指定阳性原值。留出组可仅有一类，未知编码会报错。 |
| 数据划分 | 默认训练为 `train`，留出为 `val`、`validation` 或 `test` 中的一种。自定义标签通过 `train_label` 和 `validation_label` 指定。 |
| 中心 | 可选，指定后对留出组按中心评价。训练和留出数据中出现相同中心时会标记 `seen_in_training`。 |
| 预测变量 | 数值变量通过 `features` 指定，分类变量通过 `categorical` 指定。只纳入实际预测时已经可用的变量。 |

缺失结局、划分或已指定中心，以及候选变量全部缺失的患者列入 `exclusions.csv`，记录各项原因。缺失项建议留空。缺失或重复编号、无穷值、列角色冲突、训练组任一类别人数少于折数都会中止分析。输入表中的额外列不会自动用于建模。

下例仍用模拟表演示字段映射，实际研究可将 `data` 换成文件路径。分析对象 `StudyResult` 的 `tables` 按表名索引，调用 `save` 不会重新训练。

```python
from ov_radiomics import study

data = study.demo_cohort()
analysis = study.analyze_study(
    data,
    patient="patient_id",
    outcome="outcome",
    positive="1",
    split="split",
    train_label="train",
    validation_label="val",
    center="center",
    features=["age", "volume", "texture"],
    categorical=["stage"],
    adjust=["age", "stage"],
    method="mrmr",
    top_k=4,
    threshold=0.42,
    folds=5,
    seed=42,
)
print(analysis.tables["table1"])
print(analysis.tables["centers"])
print(analysis.predictions.head())
```

已有 `cohort.csv` 时，可按实际字段替换以下参数。Python 中的 `study.run_study(data, output, **options)` 一次完成拟合、保存和返回摘要。

```console
python -m ov_radiomics.study --input cohort.csv --patient patient_id --outcome outcome --positive 1 --split split --train-label train --validation-label val --center center --features age volume texture --categorical stage --adjust age stage --method mrmr --top-k 4 --threshold 0.42 --folds 5 --output results/study
```

## 理解筛选和模型比较

患者按编号稳定排序。Logistic 与随机森林共用 Rust 的 `training_folds` 根据同一个种子生成的患者分折。每一折只在该折的训练部分拟合中位数填补、分类变量编码、标准化及筛选。分类变量以训练众数为参照，缺失和未见水平使用参照编码。未见水平计入 `selection.csv`，最终模型受影响的留出记录在 `shap.csv` 中标为 `novel_category`。高频新类别值得回查编码字典。

默认删除零方差列和绝对 Pearson 相关大于 0.90 的冗余列，可分别修改 `variance`、`correlation`。后续通过 `method` 选择一种方法，最多保留 `top_k` 个编码后的变量。

| 方法 | 排序及参数 |
|---|---|
| `mrmr` | 逐步最大化与结局的互信息减去与已选变量的平均互信息。至多五个离散水平直接计数，连续变量按并列中秩分到五档。 |
| `lasso` | L1 惩罚的二分类 Logistic，固定惩罚 `alpha` 默认 0.01，按保留系数绝对值排序。 |
| `rfe` | 用 L2 Logistic 递归消除低权重变量，每次移除初始列数的 15%，至少一列。 |
| `filter` | 按标准化变量与二分类结局的点二列相关绝对值排序。 |

`folds.csv` 和 `cv_metrics.csv` 记录训练分折和逐折表现。`predictions.csv` 的 `oof` 行为折外预测，`holdout` 行由全部训练数据拟合后产生。Rust 预测 Logistic 在平均损失上使用 `1 / 训练人数` 的 L2 正则化参数。原生随机森林使用 100 棵树、最小叶节点样本数 3。两者使用相同的筛选结果，固定阈值按概率大于等于阈值判阳。

当留出组同时包含阴性和阳性时，报告为每个模型绘制混淆矩阵和逐例预测概率图。矩阵按实际结局分行，按预测类别分列。概率图的柱高为预测概率，颜色表示实际结局，横向虚线为判阳阈值。每张图分别排序，跨模型核对单例请在 `predictions.csv` 中按 `patient_id` 查找。仅有一种结局时仍保留两模型的全部判阳计数。

## 阅读结果

- **临床统计**。`table1` 比较训练和留出组，`univariate` 在训练组内比较两种结局。连续变量报告中位数、四分位数、Mann–Whitney 检验和秩二列相关。分类变量报告人数、比例和 Cramér’s V，采用无连续性校正的卡方检验。当期望频数小于 5 时，2×2 表用双侧 Fisher 精确检验，更大列联表用固定边际的 10,000 次条件随机化检验。每张表内对可估计的 P 值单独做 Benjamini–Hochberg 调整。
- **多因素回归**。`odds_ratios` 在训练组完整病例上用无惩罚 Logistic 估计 OR 和 95% Wald 区间，分类参照为完整病例中按字典序排列的第一项。事先确定的协变量传给 `adjust`。省略时使用筛选出的原始变量，推断仅供探索。分离、秩亏或估计失败时查看 `status`。[原生回归和分离诊断](../clinical-native.md)
- **校准与区分度**。`metrics` 包含 AUC、Brier、固定阈值混淆矩阵和两种校准估计。`calibration_in_the_large` 为固定斜率 1、将原预测对数优势作为偏置项估计的整体校准截距（CITL）。正值表示整体低估，负值表示整体高估。`calibration_intercept` 与 `calibration_slope` 为联合拟合的截距和斜率。固定风险预测可估计 CITL 时，联合模型的斜率仍可能无法估计，请分别查看 `citl_status` 和 `calibration_status`。详见[校准截距与斜率的计算定义](https://cran.r-project.org/web/packages/CalibrationCurves/vignettes/CalibrationCurves.html)。仅为校准回归将概率约束到 `[1e-10, 1-1e-10]`，调整例数见 `n_clipped`。留出组两类各至少 2 人时计算 AUC 的 DeLong 区间及模型间配对检验。仅有一类结局时仍报告病例流、Brier 和可计算的比例。
- **临床效用**。`dca` 给出净获益及全部干预、均不干预两条参考线。`clinical_impact` 逐阈值列出预测高危、真阳性、假阳性例数及每千人的预测高危人数和真阳性人数。
- **分中心评价**。`centers` 使用同一组冻结预测。`heterogeneity` 基于互斥的留出患者组，对中心 AUC 与 Brier 分别作逆方差固定效应汇总，报告 Cochran Q 及 I²。AUC 用 DeLong 方差，Brier 用逐例平方误差的样本方差除以人数。仅方差可估计且大于零的中心参与，至少需要两个。`sensitivity` 每次排除一个中心，计算相对整体留出组的变化，不重新拟合。中心名称本身无法证明独立性。
- **模型解释**。`coefficients`、`nomogram` 和 `shap` 解释同一个预测 Logistic 模型。每个编码项的干预式线性 SHAP 等于原始尺度系数乘以该值与训练均值之差。逐项相加再加 `base_logit` 即可还原对数优势。列线图按训练取值范围给各项分配分值，多页图合并所有项后再读概率。[线性 SHAP 方法](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)

## 复用 Logistic 方程

`model.json` 保存预测 Logistic 的原始及标准化系数、填补与编码参数、类别顺序和阈值。分析所在进程可以直接调用 `result.predict(data)`，也可在另一进程读取 JSON。新表需提供编号和入选的原始变量，并沿用训练时的测量定义与单位。

```python
from ov_radiomics import study

data = study.demo_cohort()
unlabeled = data.loc[data["split"] == "val"].drop(columns=["outcome", "split"])
predictions = study.predict_logistic(unlabeled, "results/study-demo/model.json")
print(predictions[["patient_id", "probability", "prediction", "novel_category"]].head())
```

如需保存完整训练审计模型 `.rad`、导出 `.rad-inference`、核对特征协议或盲态锁定预测，使用[外院模型验证流程](training.md)。本研究的 Logistic JSON 供同一方程复算，随机森林在这里用于模型比较。

## 验算

仓库中运行 `python -m pytest -q tests/test_study.py tests/test_study_clinical.py`。安装参考依赖后还会对照 SciPy、Statsmodels 和 scikit-learn，核查完整病例回归、分离证书、离散互信息、秩检验和判别指标。测试同时用逐例配对计数复核 DeLong，用原始系数、SHAP 和列线图三条路径复核预测，并独立扰动训练折外和留出数据检查泄漏。
