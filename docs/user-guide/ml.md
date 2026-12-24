# 在同一批患者上比较模型

用 `rad.ml.compare` 比较二分类、多分类或连续结局。所有候选模型共用每次重复内的外层分折和调参分折。每个训练子集独立学习缺失填补、缩放、特征筛选和类别词表。最后按训练折外表现选择模型，在全部训练记录上重新确定参数并拟合，再对每个留出组预测。

## 跑通一个模拟研究

只装当前基础 wheel 即可运行以下例子。准备一个新的结果目录。

```python
import ov_radiomics as rad

data = rad.datasets.binary()
cohort = rad.Radiomics(data, features=["age", "texture", "volume", "stage"])
result = cohort.compare(
    models=["LR", "RandomForest"],
    categorical=["stage"],
    selection="mrmr",
    top_k=4,
    correlation=0.90,
    cv=3,
    inner_cv=2,
    repeats=2,
    param_grid={"LR": {"lambda": [0.01, 0.1, 1.0]}},
    learning_sizes=[0.5, 0.75, 1.0],
    threshold=0.42,
    seed=42,
)
print(result.best_model)
print(result.metrics[["stage", "model", "n", "n_missing", "auc", "brier"]])
print(result.selection_stability)
result.save("results/model-comparison")
```

打开 `results/model-comparison/index.html`。示例有 312 位模拟患者。191 位有结局的患者进入训练，1 位缺少训练结局的患者列入排除表。留出组 120 位均有预测，其中 119 位有结局可用于评价。每次重复内每位训练患者恰好得到一次折外预测。

也可从终端执行。完整的参数网格可选用按模型名索引的 JSON 文件，通过 `--param-grid` 读取。

```console
ov-radiomics ml --demo --cv 3 --selection mrmr --top-k 3 --output results/ml-demo
ov-radiomics ml --help
```

## 替换为研究表

输入为 DataFrame 或 UTF-8 CSV。指定预测变量 `features`，其中分类列也应列入 `categorical`。默认患者编号、结局、队列列分别为 `patient_id`、`outcome` 和 `split`。训练组原值默认是 `train`，每个其他原值单独构成留出组。可用 `validation_label` 显式限定唯一留出组。保留 `oof` 作为折外结果的查询名称。

同一患者有多个病灶时，用 `sample` 指定唯一的扫描或病灶编号列。所有观测必须共享患者结局和组别。训练与调参在观测行上拟合，评价前先按患者对概率或连续预测取平均，再应用阈值或取最大概率类别。相同患者的多个观测在外层、内层和 SVM 校准中始终位于同一折。需要患者等权训练时，应先按预设规则汇总每位患者的特征。

```python
import ov_radiomics as rad

data = rad.datasets.binary().dropna(subset=["outcome"])
plan = rad.SplitPlan.from_data(
    data, "outcome", id_col="patient_id", split="split",
    outer_cv=3, inner_cv=2, seed=42,
)
options = dict(models=["LR"], split_plan=plan)
image = rad.ml.compare(data, features=["texture", "volume"], **options)
clinical = rad.ml.compare(data, features=["age", "stage"], categorical=["stage"], **options)
assert image.folds.equals(clinical.folds)
```

复用预先定义的 `SplitPlan` 时，将核对样本、患者、分组、训练类别和中心。指定多次重复时，每次重复传入一份分折方案。无显式方案时按研究编号稳定排序并在 Rust 中以固定种子按患者分折。学习曲线在每个外层训练折内部逐渐增加患者，评价患者始终使用该折的同一留出人群；有参数搜索时，各训练规模单独重新调参。

## 模型与依赖

`rad.ml.models("binary")`、`rad.ml.models("multiclass")`、`rad.ml.models("regression")` 返回当前任务的注册表。列 `native` 表示有 Rust 实现，`python_available` 表示能找到可选库。

| 入口 | 可用模型 | 依赖 |
|---|---|---|
| 原生分类 | LR、KNN、GaussianNB、RandomForest | 基础 wheel |
| 原生回归 | Linear、Ridge、KNN、RandomForest | 基础 wheel |
| 可选分类和回归 | SVM、ExtraTrees、MLP、DecisionTree、AdaBoost、GradientBoosting、ElasticNet | `[ml]` |
| 可选分类 | LDA、QDA | `[ml]` |
| 可选提升模型 | XGBoost、LightGBM、CatBoost | `[ml,boost]` |

`backend="auto"` 优先选择已实现的原生算法。可以传入 `backend={"RandomForest": "python"}` 只替换指定估计器。分类 SVM 用患者分组的训练折外决策值拟合 Logistic 概率映射，校准子折重新学习预处理和筛选。每个训练子集中每类至少需要两位患者。ElasticNet 分类使用带弹性网惩罚的 Logistic，回归使用平方损失弹性网。

## 训练折内的选择与调参

- `selection="mrmr"` 和 `"rfe"` 按 `top_k` 选取编码后的特征。原始分类变量只要有一个编码项入选，就计入当折选择次数。
- `selection="lasso"` 按 `alpha` 进行二分类 L1 Logistic、多分类逐类 L1 Logistic 或平方损失 LASSO。可单独指定 `variance`、`correlation` 和 `scale`。常量列在训练子集内删除。
- 内部验证默认使用 `cv_unknown="mode"`。某个分类水平只在验证折出现时，使用该训练子集的众数进行编码，并记入 `category_audit`。内层调参、学习曲线及 SVM 校准子折都使用各自训练子集的词表和众数。选择 `cv_unknown="error"` 或命令行 `--cv-unknown error` 可以在首次遇到未知的有效输入水平时中止。最终留出预测和新数据预测始终要求入选变量沿用已知水平。请在建模前审查外部数据编码。
- `tuning="grid"` 检查所有给定候选。`"random"` 从有限网格中无放回抽样。`"bayesian"` 和 `"optuna"` 均使用可选 `[optimize]` 中的 Optuna TPE。在有限候选域内缓存重复建议，最多评价 `n_trials` 组不同位置。固定参数通过 `model_params` 设置。
- `class_weight="balanced"` 在每一个拟合子集中按类别频率重新计算样本权重，使用支持权重的 Python 估计器。`smote=True` 需要 `[smote]`，仅用于每患者一个观测的纯数值分类训练子集。重采样和类别加权分别运行。
- 选择标准为外层各折的 AUC、多分类宏平均逐类 AUC 或 RMSE 的均值。前两者取最高，RMSE 取最低。完全并列时按候选顺序选取。重复折外概率按患者再次平均后用于描述，留出评价仅使用最终模型。
- `result.ovr` 按同一多分类模型输出每类对其余类的评价。`rad.ml.compare_ovr(table, features=...)` 则针对每个阳性类别重新训练二分类模型，并按对应的二分类结局重新分折。

## 结果和复算

| 对象或文件 | 可以核对的内容 |
|---|---|
| `result.folds`、`result.inner_folds` | 外层样本与患者分配、各次调参的内层验证患者 |
| `result.tuning` | 每次候选参数、内层各折分数及赢家 |
| `result.category_audit` | 发生新水平的折、变量、训练众数及涉及行数。`inner_fold` 和 `calibration_fold` 的 0 表示未细分至该层。`training_mode` 表示使用训练众数，`unused` 表示该变量未参与当折预测。计数为观测行数，重复验证和不同拟合阶段的记录不可直接相加 |
| `result.selection`、`result.selection_stability` | 每折和最终保留的原始变量、外层训练折入选频率 |
| `result.cv_results`、`result.learning_curve` | 各次外层验证分数、不同训练规模下的评价 |
| `result.oof_predictions`、`result.pooled_oof` | 每次重复及汇总后的逐患者折外预测 |
| `result.predictions`、`result.metrics` | 各留出组逐患者预测、缺失随访数和患者级指标。二分类留出组各类至少两人时可计算 DeLong 区间 |
| `result.resources` | 预处理和拟合阶段的墙钟时间、进程 CPU 时间、可用时的进程 RSS 与累计峰值工作集，内存按 MiB 记录 |
| `models/`、`manifest.json` | 原生 JSON、可选估计器 Joblib、特征协议、模型配置、版本与文件 SHA-256 |

```python
import ov_radiomics as rad

loaded = rad.ml.load("results/model-comparison")
rows = rad.datasets.binary().query("split == 'val'").drop(columns=["outcome", "split"])
prediction = loaded.predict(rows, model="LR")
print(prediction.head())
print(prediction.attrs["input_protocol_report"]["status"])
```

原生模型可直接重载。使用第三方估计器的目录含可执行反序列化的 Joblib 文件，只在来源可信时显式传入 `trusted=True`。保存的目录包含本地审计记录、研究编号及逐例预测。跨医院交换时请使用[支持的独立推理包](training.md)。预测保留已知协议冲突检查；外部普通 CSV 缺少测量协议时会标记未核实。

如果需要基线表、多因素 OR、校准斜率和中心间异质性，请参阅[二分类研究](study.md)。模型解释见[树模型与个体效应](explain.md)。
