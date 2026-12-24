# 三任务原生训练、患者分组与无标签预测

## 跨医院无标签预测与结局核验

在开发端调用 `fit.models["LR"].export_inference("site.rad-inference")`。
在接收端用 `model = rad.load_inference("site.rad-inference")` 读取，查看
`model.required_features` 确定需准备的原始变量名。经过筛选的模型只导出最终预测用到的
原始变量及其转换参数。只要有一个哑变量被保留，对应的分类列及其完整训练词表就会保留。
融合包按组件返回所需列。旧推理包沿用其已保存的输入要求。

先冻结训练模型的类别顺序、阈值和特征测量协议。接收端使用完整模型或单独导出的
`.rad-inference`。本例面向二分类，每位患者只在一次评价中计数。StudyTableSpec
应显式给出样本、患者、队列、数值及分类特征列，并设置 `"outcome_column": null`。
将中心写入 `center`，缺少中心字段时按已声明的外部队列汇总。融合模型沿用具名组件
输入映射。示例中的 `independent_site` 是研究者声明的数据来源，独立性需要医院自行核实。

可直接复制[字段模板](../../examples/real/external-validation-templates/README.md)，或运行
`python examples/real/external_validation.py templates --output site-template`。
其中包括患者临床表、影像特征表、盲态研究 JSON、延后提供的结局表，以及两个可选
研究键表，示例行均为虚构。换用真实模型时请同步替换特征、单位、分类和适用的测量定义。

双方拥有获准使用且处于同一命名空间的研究键时，在 `predict` 时同时传入
`--development-linkage development-linkage.csv --external-linkage external-linkage.csv`。
前者逐一列出开发患者的 `study_key`，后者逐一映射接收患者的 `ID,study_key`。重复、交叉、
空键或缺少接收患者均会中止运行。无共享键时报告为 `not_verified`。提供者需核实键的实际
对应关系与开发名单完整性。档案仅记录两份名单的摘要及计数。

```console
python examples/real/external_validation.py predict --model model.rad-inference --study external-study.json --study-type independent_site --output external-blind
python examples/real/external_validation.py evaluate --run external-blind --labels outcomes.csv --expected-lock-sha256 <预测时保存的摘要> --output external-scored
python examples/real/external_validation.py verify --run external-blind --evaluation external-scored --expected-evaluation-sha256 <评价时保存的摘要>
```

每步向标准输出写出一行 JSON。将返回的 SHA-256 单独保存在研究登记记录中，以便后来识别
被同时改写的数据与目录内清单。结局文件表头为 `ID,target`，其中 ID 为预测表中的患者键；
顺序可以改变，重复、额外或缺少 ID 会报错。未观察到的结局保留该患者行、留空 target，
报告会给出缺失病例数。获得结局文件时可传入数据提供方独立给出的 `--expected-labels-sha256`。

预测归档给出每个来源的病例流、测量协议状态、各数值列的缺失率和各中心的患者概率分布。
新推理包的漂移参考不再携带训练样本的精确最小值与最大值。缺少边界时
`training_range_status` 为 `not_verified`，超出训练值域的人数和比例均留空。
旧包保留的边界仍能读取并用于核查。早期模型若缺少缺失计数，缺失率也保留空值。
最小最大值归一化等模型参数本身可能反映极值。外发前仍须复核列名、编码、协议和参数。
评价归档保存原始
结局文件字节、患者级 AUC 与可估计的 DeLong 区间、Brier、对数损失、固定阈值混淆矩阵和五档
校准。只有单一结局类别的中心单列状态，缺失结局不会进入分母。两份归档都可能含患者资料。

评价同时保存总体可靠性图 `calibration-overall.png` 和每中心一页的
`calibration-by-center.pdf`。点为预设概率档内的平均预测风险和观察事件率，
误差线为 95% Wilson 区间；每个非空档均标人数。无可评价结局的中心保留独立页面。
两份图的实际文件字节同样纳入评价锁。

用 `--study-type synthetic` 标注模拟研究；同中心时间留出使用 `retrospective_temporal`。
仅用公开的程序生成数据即可复现测试中的两个模拟接收中心：

```console
python -m pytest -q tests/test_blinded_external_workflow.py
```

## 从任意自有 CSV/Parquet 特征开始

特征不必来自本包。已有 radiomics、数值临床变量、聚合的病理或外部 embedding 都可以进入同一训练入口。特征定义、单位和来源需要一致，不能因为列名相同就认定不同软件的特征等价。

假设已准备 `features.parquet`，每行有 `sample_id/patient_id/cohort`；`clinical.csv` 每患者一行，有真实 `outcome`、年龄和性别。以下 `study.json` 是可直接解析的完整配置；把特征名和结局名换成你的真实列：

```json
{
  "schema_version": 1,
  "table": "features.parquet",
  "clinical": "clinical.csv",
  "clinical_key": "patient",
  "join_policy": "exact",
  "id_column": "sample_id",
  "patient_column": "patient_id",
  "cohort_column": "cohort",
  "outcome_column": "outcome",
  "numeric_features": ["feature_a", "feature_b", "age_years"],
  "categorical_features": ["sex"],
  "optional_metadata": {},
  "missing_values": [""],
  "nan_as_missing": false
}
```

全在一张表时省略 `clinical/clinical_key`；基础特征表没有患者/队列时，用[输入契约](input-contracts.md)里的 metadata/clinical 连接。`numeric_features` 始终显式列出，不使用“除结局外全部列”作为真实研究默认。

## 二分类

例如真实结局列中恰好使用 `stable/progressed`：

```powershell
python examples/real/train_table.py train --study data/study.json --task binary --classes stable progressed --models LR --cv 3 --inner-cv 2 --seed 20261115 --threshold 0.5 --plots --output results/binary-01
```

`probability` 是第二类 `progressed` 的概率。阈值0.5在本例预先指定；脚本不在测试队列搜索最优阈值。若实际类别是字符串 `0/1`，用 `--classes 0 1`；若是 `negative/positive`，必须写实际文本。不可用某个特征阈值临时生成“真实标签”。

默认模型 LR 为带 L2 的 Logistic，默认 Standard scaling；类别众数填补和 one-hot、数值中位数填补均在训练折内拟合。默认不启用筛选。你可以用 `--models LR KNN GaussianNB RandomForest` 作有限模型比较；这会增加训练量，默认比较指标为患者级 AUC。没有参数网格时单候选不会伪造调参结果。模型的精确定义和正则化目标见[原生模型](../models-native.md)。

## 多分类

```powershell
python examples/real/train_table.py train --study data/subtype-study.json --task multiclass --classes subtype_A subtype_B subtype_C --models LR --cv 3 --inner-cv 2 --plots --output results/multiclass-01
```

此处 LR 为多项 softmax。三个编码是类别，不会当成连续的0/1/2做平方损失回归。保存每类概率和固定类别顺序；默认比较 macro OvR AUC，评价另给 macro/micro/weighted 汇总。图中的每条曲线是该类对其余类别的 OvR ROC，不能把所有曲线当作一个二分类总体。DeLong、DCA、H–L 的整体语义仍限二分类。

## 回归

```powershell
python examples/real/train_table.py train --study data/continuous-study.json --task regression --models Ridge --cv 3 --inner-cv 2 --plots --output results/regression-01
```

回归 `outcome_column` 必须指向实际连续量，不传 `--classes`。默认 Ridge、比较 RMSE，同时导出 MAE/RMSE/R²；图为患者真实值对预测值。预测单位与结局单位相同，软件不猜“天/月/分”等物理或临床含义。可以选择原生 Linear、KNN、RandomForest；秩不足 OLS、数值不收敛等将报错。

## 患者分组到底发生在哪里

`patient_id` 可以重复；每次外层和内层划分均以患者作为不可拆分组。填补、编码、缩放、筛选、参数选择只在对应训练患者拟合。固定 `test/external_*` 不参加这些拟合。保存的 `training/split_plan.json` 包括实际患者集合、类别顺序和种子，不能仅靠“第1折”判断两次训练共享划分。

默认 `--fit-unit sample --scoring-unit patient`：用每病灶一行训练，同时评价前按患者汇总；同患者结局必须一致。病理已经聚合到每患者一行时用 `--fit-unit patient`。真正病灶级研究可显式 `--scoring-unit sample`，此时脚本不提供患者图，省略 `--plots`；划分仍保留患者组。

当训练每类患者太少、折内缺类别、外部队列患者重叠、同患者跨 train/test、所有特征被筛空时，程序会报错。它不自动减少折数、合并类别、放宽阈值或改为随机按行划分。需要先修改研究方案和输入，再作为新的运行保存。

## 需要筛选或参数网格时

脚本的保守起点没有隐藏筛选。要使用筛选，可在自己的 Python 脚本调用同一公共 API，将 selector 传入完整训练 pipeline：

```python
import ov_radiomics as rad

loaded = rad.read_study("data/study.json", task="binary")
selector = rad.FeatureSelector(
    task="binary", backend="rust", scale="standard",
    univariate="auto", p_threshold=0.05, p_adjust="bh",
    corr_threshold=0.9, sparse_method="squared_lasso",
    alphas=[0.001, 0.01, 0.1]
)
result = rad.train_models(
    loaded.dataframe, loaded.target, loaded.features,
    categorical=loaded.categorical, backend="rust", task="binary",
    classes=["stable", "progressed"], positive_label="progressed",
    selector=selector, patient_id="patient_id", cv=3, inner_cv=2,
    model_params={"LR": [{"lambda": 0.01}, {"lambda": 0.1}]}
)
result.save("results/selected-binary-01")
```

这不是建议为每个小队列使用高维筛选和大量候选；它说明选择步骤必须进入患者分组 pipeline。多分类需要 task 对应的 OvR L1 Logistic 特征并集，不能照抄 squared_lasso。单因素默认二分类 Mann–Whitney、多分类 Kruskal–Wallis、回归 Pearson；零特征结果应解释，而不是反复降低阈值直到出现期望结果。

## 保存、加载和无标签外部预测

每次训练输出 `best-model.rad` 和每模型的 `training/model-*.rad`。`.rad` 是版本化类型状态，保存训练填补/编码/缩放/筛选、模型、类别/特征顺序、阈值和训练来源；无需 pickle/joblib。

完整模型会写入 `manifest.training_configuration.split_plan`。其中 `sample_patients` 关联样本与患者，分类任务的 `patient_classes` 记录类别。`fitted.training_samples` 保留训练样本与患者的映射。共享模型前，请按研究授权审阅这些标识和类别。建模前可使用一致的研究编码，以便检查跨队列患者重叠，由数据持有方单独保管映射表。公开复现可分享用合成数据训练的模型。手工删字段会破坏模型的溯源和校验。

外部数据准备完整 `external-study.json`：

```json
{
  "schema_version": 1,
  "table": "external-features.parquet",
  "clinical": "external-clinical.csv",
  "clinical_key": "patient",
  "join_policy": "exact",
  "id_column": "sample_id",
  "patient_column": "patient_id",
  "cohort_column": "cohort",
  "outcome_column": null,
  "default_cohort": "external_B",
  "numeric_features": ["feature_a", "feature_b", "age_years"],
  "categorical_features": ["sex"],
  "optional_metadata": {},
  "missing_values": [""],
  "nan_as_missing": false
}
```

```powershell
python examples/real/train_table.py predict --model results/binary-01/best-model.rad --study data/external-study.json --output results/external-B-01
```

训练命令的 `--predict-study data/external-study.json` 专用于无标签外部队列。请填写外部队列名称，患者须独立于已保存的 `train` 和 `test` 人群。脚本先验证输入，再保存并重新加载 `.rad`，逐项核对加载前后的外部预测。

独立的 `predict` 命令也支持按原队列重新预测。已拟合的训练样本必须保留 `train` 标签，结果表的 `prediction_type` 标为 `apparent`。留出测试样本保留 `test` 标签，结果标为 `holdout`。两种入口都沿用保存模型的任务、类别顺序和阈值。

已有 DataFrame 时可直接：

```python
import ov_radiomics as rad
bundle = rad.load_model("results/binary-01/best-model.rad")
external = rad.read_study("data/external-study.json", task=bundle.manifest["task"])
predictions = bundle.predict_study(external.to_dict()["data"])
predictions.dataframe.to_csv("results/external-predictions.csv", index=False)
```

未知 schema、缺少特征、类型不匹配或训练患者与外部重叠明确报错。不因列顺序变化重新拟合，也不因为有相同行数就接受缺失或错误 ID。

## 旧研究结果应如何复核

| 原分析条件 | 应复核或重算的结果 |
|---|---|
| 一位患者有多行，使用默认 Python 随机留出或按行交叉验证 | 从原始患者列逐折核对训练、验证、测试患者交集。出现重叠时，用患者分组重建划分，在训练折内重新拟合填补、筛选、模型与融合。重新导出 OOF 以及留出指标。只在旧预测上重算 AUC 不能修复泄漏。 |
| 病理按 tile 拟合、按患者选模，一名患者有多张切片，切片的 tile 数量不等 | 用保存的带 slide ID 的折外预测，先在切片内平均，再给每张切片等权，逐折重算患者指标。如旧指标参与参数搜索或模型选择，重新执行内外层训练和最终选择，保存新模型及阈值。 |
| 旧文件名含 external-predictions | 检查患者集合与训练、已知留出的交集，同时查看每行的 group 和 prediction_type。将 apparent 与已知 holdout 分开报告；真正独立的无标签输入使用专用外部入口。 |
| 同时使用 roi_label 和完整配置，或曾选择背景标签 0 | 逐样本检查 effective_roi_labels 及原始 mask。发现错误选择时在新目录重提特征、重建相关缓存、重新拟合和评价依赖这些特征的模型。 |
| 合法的斜轴 NIfTI 曾被判定为剪切而排除 | 回到原始头字段重做几何检查。记录恢复纳入的病例、重采样方法与物理单位，更新病例流，并复核受纳入变化影响的研究结果。 |

保存原分析的提交、划分与指标，给新结果一个独立目录。若只有生成的报告、缺少患者键或折外预测，先记录不能追溯的环节，再据原始输入重跑。
