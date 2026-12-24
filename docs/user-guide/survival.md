# 生存分析与预后分层

准备好患者编号、随访时间、事件和固定分组后，可选择以下入口。

| 研究问题 | 使用入口 |
|---|---|
| 少量预先指定的协变量，估计 HR 和置信区间 | `analyze_survival` |
| 上千个影像候选变量，按患者分折选择惩罚强度 | [LASSO-Cox 与弹性网](#penalized-cox) |
| 固定同一批病例，对照影像、临床、联合模型 | [多模型比较与复用](#survival-comparison) |
| 一个事件可能阻止另一个事件发生 | [竞争风险累积发生率](#competing-events) |

用患者级随访表训练 Cox 比例风险模型，在预先划定的验证队列上评价排序能力和特定时点的预测表现。适用于单个结局、右删失、每位患者一行的研究。默认由 Rust 核心完成估计、拟合、预测和评价。Python 整理数据、生成图表和报告。需要对照时可显式选择 `backend="python"` 或命令行的 `--backend python`。

## 先运行一份模拟研究

```console
python -m ov_radiomics.survival --demo --output results/survival-demo
```

打开 `results/survival-demo/index.html`。模拟数据使用固定种子生成，160 人训练、80 人验证。先核对人数、事件数和删失数，再看验证集 Kaplan–Meier 曲线及其下方的在险人数。点击图片可以打开 SVG 矢量图。将 `synthetic.csv` 用作字段模板，保留自己的原始编号和随访记录。

## 用自己的随访表

在方案中先确定时间起点、事件定义、末次随访日、删失规则和分析时点。总生存期（OS）、无进展生存期（PFS）、无病生存期（DFS）分别使用对应的时间列和事件列。每次运行指定一个结局，`--endpoint` 仅记录结局名称。下例的时间单位为月。

```console
python -m ov_radiomics.survival --input followup.csv --id patient_id --time pfs_months --event pfs_event --split cohort --features age rad_score --horizons 12 24 36 --endpoint PFS --unit months --output results/pfs
```

| 字段 | 内容 |
|---|---|
| `patient_id` | 每位患者一个非空编号。不同队列间也必须唯一，读取 CSV 保留前导零。多病灶需按研究方案先汇总。 |
| `pfs_months` | 从同一起点定义计算的非负随访时间。所有评价时点均使用同一单位。 |
| `pfs_event` | 观察到方案定义的事件填 1，右删失填 0。随访记录缺失时留空。 |
| `cohort` | 训练集默认 `train`，验证集从 `val`、`validation`、`test` 中使用一个。自定义编码可传 `--train-label 开发 --validation-label 留出`。 |
| `age rad_score` | 预先指定的数值型预测变量。分类变量先固定参考水平并编码。通过模型生成的风险评分应来自独立来源或无泄漏的训练折外预测。 |

输入采用 UTF-8 CSV。选定的时间、事件、特征或自定义分组有空值时，排除相应患者并在 `exclusions.csv` 中记录原因。患者编号重复、事件编码错误、分组未明确、非有限数值等会中止分析。训练和验证均需保留可分析患者。每次指定一个新目录或空目录。

如果有预设的两组分层，可增加 `--group treatment_arm`。这个字段只用于画 Kaplan–Meier 曲线和做双侧 log-rank 检验。默认分组使用训练集风险评分中位数，达到或超过该值进入高风险组。训练集中按拟合评分分层后的检验仅作描述。验证集沿用训练阈值。

## 在 Python 中复现

```python
from ov_radiomics import survival

data = survival.demo_cohort()
result = survival.analyze_survival(
    data,
    features=["age", "score"],
    horizons=[12, 24, 36],
    endpoint="OS",
    unit="months",
)
print(result.summary["validation"])
print(result.model.effects[["feature", "hazard_ratio", "lower_95", "upper_95"]])
summary = result.save("results/survival-from-frame")

# 使用已有模型和研究时点，也可以指定新时点。
features = data.loc[data["split"] == "val", ["score", "age"]]
print(result.predict(features).head())
print(result.predict(features, horizons=[6, 18]).head())
```

如需直接从本地 CSV 生成图表与报告，调用 `survival.run_study("followup.csv", "results/pfs", features=["age", "rad_score"], time="pfs_months", event="pfs_event", split="cohort", endpoint="PFS")`。单独使用 `kaplan_meier`、`logrank`、`fit_cox`、`concordance_index` 和 `time_dependent_roc` 时，向量按患者位置对齐，pandas 输入需要同序索引。

保存的 `cox_model.json` 包含训练均值、系数、基线风险和分层阈值。重载后可直接对同名、同量纲的特征表预测。随访起点与时间单位需与原训练方案一致，原方案记录在同目录的 `summary.json`。

```python
import json
from pathlib import Path
from ov_radiomics import survival

saved = Path("results/survival-demo/cox_model.json")
model = survival.CoxModel.from_dict(json.loads(saved.read_text(encoding="utf-8")))
features = survival.demo_cohort().loc[160:, ["score", "age"]]
print(model.predict(features, horizons=[12, 24, 36]).head())
```

## 从原生 CLI 和 Rust 调用

将下列模拟输入保存为 `request.json`。直接调用独立可执行文件时，可省略 `--output` 让结果写入标准输出。

```json
{"method":"kaplan_meier","time":[1,2,2,3],"event":[0,1,0,1]}
```

```console
radiomics survival --input request.json --output result.json
```

输出按 `method` 和 `result` 组织。示例在时间 2 有 3 人处于风险集中，其中 1 人出现事件，1 人删失，生存率为 2/3。Rust 使用 `ov_radiomics_core::survival::analyze(&request)`，类型分别为 `SurvivalRequest` 与 `SurvivalResponse`。调用方先按唯一患者编号对齐数据，训练与验证分别准备。

| method | JSON 输入 |
|---|---|
| `kaplan_meier` | 在 `time` 和 `event` 两个等长数组中记录每位患者的随访时间和事件标志。 |
| `logrank` | 另加分组数组 `group`，取 0 或 1。 |
| `concordance_index` | 另加风险评分数组 `risk`，分数越高预测事件越早。 |
| `time_dependent_roc` | `time`、`event` 和 `risk` 为待评价队列，另传训练集 `train_time`、`train_event` 与单个 `horizon`。 |
| `fit_cox` | 在训练集 `time`、`event` 之外，传入变量名数组 `features` 和每位患者一行的二维数值数组 `values`。 |
| `predict_cox` | 将 `fit_cox` 返回的 `result` 或 `cox_model.json` 的对象作为 `model`，提供 `features`、`values`、`horizons`。按变量名匹配输入，逐人按请求顺序返回生存概率。 |
| `fit_cox_path` | 在 `fit_cox` 的数据字段外传入 `config`。例如 `{"grid":[1,0.5,0.1],"relative":true,"l1_ratio":0.5,"screen_k":null,"tolerance":1e-7,"max_iterations":12000}`。返回训练矩阵的完整惩罚路径。 |
| `predict_penalized_cox` | 使用所选路径点的 `model`、同名有限数值矩阵 `features` 和 `values`、预测时点 `horizons`。有缺失值时，先应用训练折的填补参数。 |
| `uno_c_index` | 参数与 `time_dependent_roc` 相同，将 `horizon` 替换为截断时点 `tau`。 |
| `score_horizon` | 训练与评价的时间和事件字段、`horizon`、逐例生存概率 `survival`、升序干预阈值 `thresholds`。返回 IPCW Brier 及净获益表。 |
| `aalen_johansen` | `time`、整数事件类型 `event`、关注的事件类型 `cause`。0 表示删失，正整数表示不同事件。 |

## 如何读结果

- `summary.json` 保存病例流、来源、列名、阈值、时间单位、分组及评价时点。直接传入 DataFrame 时，`input_source` 为 `dataframe`，`input_sha256` 为空。通过 CSV 或命令行演示运行时，摘要记录原始输入字节的 SHA-256。训练集指标属于拟合表现，验证集标签来自输入表。医院独立性由研究设计核实。
- `hazard_ratios.csv` 提供未惩罚 Cox 回归的原始量纲系数、标准误、HR、95% Wald 区间和双侧 P 值。拟合仅使用训练集，并列事件按 Breslow 法处理。需事先控制变量数、检查比例风险和线性假设。无训练事件、共线或拟合不收敛时需复核研究设计。
- `predictions.csv` 包含每位纳入患者的中心化对数相对风险、风险组、KM 分层和各时点生存概率。`baseline_hazard.csv` 给出训练特征均值处的累积基线风险。对时点 t，预测生存率为 `exp(-H0(t) * exp(risk_score))`。超出训练随访范围的预测留空。
- `nomogram.csv` 记录各变量计分规则。单项得分为 `(取值 - zero_at) × points_per_unit`。把各项得分相加后对照列线图的总分轴读取生存率。图中范围取自训练集。所有系数均为零时省略列线图。
- `kaplan_meier.csv` 给出各时点前的在险人数、事件、删失、生存率和 Greenwood 对数双变换的 95% 区间。同一时点先计事件再计删失。两组 log-rank 检验使用含并列事件校正的方差。
- Harrell C 使用可比患者对。较早发生事件的患者具有更高评分时记 1 分，评分数值完全相等才记半分。所有可区分的风险值分别排序，避免固定容差合并不同阈值。相同时间的两个事件不作比较，事件与同一时点的删失可以比较。缺少可比患者对时记录原因。
- `roc.csv` 给出累积病例、动态对照的 ROC 坐标。病例为截至该时点观察到事件者，对照为随访超过该时点者。通过训练集反向 Kaplan–Meier 法估计删失生存函数 G，在病例事件前取权重 `1 / G(T−)`。对照在同一评价时点共享 `1 / G(h)`，计算假阳性率时该权重约去。评价时点及此前已删失者不进入比较。该估计假设独立删失且训练集的删失分布适用于验证集。没有病例或对照、权重不可用或超出训练随访时显示原因。

上述 Cox 工作流针对单个右删失结局与固定协变量。左截断、重复事件或时变协变量需要相应设计。

(penalized-cox)=
## LASSO-Cox 与弹性网

只传入开发队列。示例生成 180 个候选变量，部分列高度相关。真实研究时用已核对的影像特征替换模拟列，并预先指定时间起点、事件定义、候选特征与评价计划。

```python
import numpy as np
import pandas as pd
from ov_radiomics import survival

data = survival.demo_cohort()
train = data.loc[data.split == "train"]
valid = data.loc[data.split == "val"]
rng = np.random.default_rng(42)
features = pd.DataFrame(
    rng.normal(size=(len(data), 180)),
    index=data.index,
    columns=[f"f{i}" for i in range(180)],
)
features["f0"] = data.score
features["f1"] = features.f0 + rng.normal(0, 0.05, len(data))
model = survival.fit_penalized_cox(
    features.loc[train.index], train.duration, train.event,
    patients=train.patient_id, folds=4, seed=42, l1_ratio=1.0,
    screen_k=30, fractions=[1, 0.5, 0.25, 0.1], selection="min",
)
print(model.cv[["alpha", "mean_loss", "se_loss", "selected", "nonzero"]])
print(model.coefficients.query("selected"))
model.save("lasso-cox.json")
restored = survival.PenalizedCoxModel.load("lasso-cox.json")
scores = restored.predict(features.loc[valid.index], horizons=[12, 24, 36])
print(scores.head())
```

每个训练折独立计算中位数填补、均值、总体标准差及候选变量排序。全缺失或恒定的列会被排除。可选的 `screen_k` 使用零系数 Cox 模型的单变量得分统计量绝对值，只保留前 k 项可估计变量。未指定时保留全部可估计变量。每名患者只能有一行，每个验证折至少需要两个观察到的事件。若事件数不足，请减少折数或在报告中说明当前样本不支持交叉验证。若缺省 `patients`，行索引须能唯一标识患者。

原生求解器最小化按训练人数平均的负偏对数似然，并对标准化系数施加 L1、L2 混合惩罚。并列事件按 Breslow 处理。`l1_ratio=1` 为 LASSO-Cox，0 与 1 之间为弹性网。使用 `fractions` 时，每折从其自身训练数据计算可使系数全为零的最小惩罚强度，再乘以给定比例。也可以直接指定正数 `alphas`，两种网格互斥。

默认 `cv_loss="grouped"` 采用 [Verweij–van Houwelingen 差值法](https://rdrr.io/cran/glmnet/f/vignettes/Coxnet.Rmd)。每折先用训练患者拟合。固定该折的填补值、系数和中心后，用整个开发组的负偏对数似然减去折内训练组的负偏对数似然，再除以该折验证事件数。这里的开发组不含最终留出患者。`cv_loss="heldout"` 仅使用折内验证风险集计算每次事件的平均损失。命令行对应 `--cv-loss grouped` 和 `--cv-loss heldout`。`cv.csv` 的 `cv_loss` 记录实际选择。`selection="min"` 取平均验证损失最小的点，`"one_se"` 在最小值加一个标准误的范围内优先选择更强的惩罚。最终系数、基线风险和风险分层阈值由整个开发集重拟合。查阅 `model.path`、`model.screening`、`model.folds` 和 `model.cv` 可复核变量、划分及收敛。选中零变量时模型仅使用基线生存函数。惩罚模型输出原始量纲系数，选后推断需单独设计。

(survival-comparison)=
## 同一验证队列上的多模型比较

安装基础 wheel 后，命令行可直接生成三组特征和三种方法的报告。

```console
ov-radiomics survival --demo --models cox lasso elastic_net --folds 3 --output results/survival-models
```

使用自己的 CSV 时，`--features` 指定一组变量。同时使用 `--imaging` 和 `--clinical` 可建立影像、临床、联合三组。高维数据建议先用带惩罚的方法。普通 Cox 要求协变量数少于训练人数、矩阵满秩且模型可识别。

```console
ov-radiomics survival --input followup.csv --id patient_id --time duration --event event --split split --imaging texture volume --clinical age BMI --models lasso elastic_net --screen-k 30 --horizons 12 24 36 --output results/followup
```

Python 接口允许任意命名的特征集合。以下例子以模拟风险评分代表一个预先获得的影像变量。实际使用时，训练目标衍生的风险评分须采用折外预测或事先独立锁定的模型。

```python
from ov_radiomics import survival

data = survival.demo_cohort()
comparison = survival.compare_survival(
    data,
    feature_sets={
        "imaging": ["score"],
        "clinical": ["age"],
        "combined": ["score", "age"],
    },
    models=("cox", "lasso", "elastic_net"),
    horizons=[12, 24, 36], folds=3, seed=42,
)
print(comparison.metrics.query("role == 'validation'"))
print(comparison.univariate)
print(comparison.diagnostics)
comparison.save("results/compare")

package = survival.load_survival_models("results/compare")
unlabeled = data.loc[data.split == "val", ["patient_id", "score", "age"]]
print(package.predict(unlabeled).head())
```

打开 `results/compare/index.html` 查看验证组曲线。比较时采用所有指定变量共同的完整病例，缺失原因保留在 `exclusions.csv`。若使用单独的 `fit_penalized_cox`，则允许预测变量缺失并按训练折中位数填补。保持独立验证队列只用于评价，避免据此选择惩罚强度或优化阈值。

| 结果 | 判读 |
|---|---|
| `metrics.csv` 和 `horizon_metrics.csv` | 训练与验证分行。Harrell C、Uno C 越大表示排序越好。Brier 和 IBS 越低表示概率误差越小。缺少有效支持时保留状态。 |
| `cv.csv`、`folds.csv`、`path.csv`、`screening.csv` | 每次重拟合的网格、折损失、分折名单、系数路径和开发集初筛。每折的实际惩罚强度在 `alpha_1` 等列。 |
| `univariate.csv` | 在训练集对每个协变量独立拟合 Cox，输出 HR、区间与 BH 校正结果。不可估计的列保留原因。 |
| `diagnostics.csv`、`schoenfeld.csv`、`scaled_schoenfeld.csv` | 普通 Cox 在训练集上的比例风险检验、原始和缩放残差。采用恒等时间变换，对各时间交互项和整体效应做得分检验。 |
| `calibration.csv` | 验证组按预测失败风险的分位点分组，并列风险保持同组。观察值取 1 减组内 KM 生存率。 |
| `dca.csv` | 对每个时点以预测失败风险达到阈值判为干预，报告删失加权净获益、全部干预和全部不干预的比较。 |
| `predictions.csv` 和 `models.json` | 逐例评价表保留结局。模型 JSON 仅保存评分参数与特征名称，重载时按列名匹配输入。 |

删失生存函数 G 仅用训练组反向 KM 估计。同一时刻先发生事件、后删失。观察到的事件使用左极限 G(T−)，对照使用评价时点的 G(h)。例如在第 2 个月先出现事件、后出现删失，该事件不受同月删失跳变影响。可用 [pec 的 subjectTimesLag 定义](https://rdrr.io/cran/pec/man/ipcw.html)核对取值方向。

- Uno C 仅计较早事件时间严格小于 `tau` 的可比对，权重为 `1 / G(T−)²`。缺省 `tau` 为最后一个评价时点。截断时点上的删失不改变更早事件的可比性。详见[Uno 权重定义](https://www.randomforestsrc.org/articles/uno)。
- Brier 和 DCA 使用截至时点 h 的事件权重 `1 / G(T−)`，随访超过 h 的对照权重为 `1 / G(h)`。在 h 及此前已删失者贡献为零。IBS 在指定网格上做梯形积分并除以时间跨度。至少需要两个有支持的时点。
- `summary.json` 保存 `ipcw_event`、`ipcw_control` 和 `risk_ties`。估计依赖独立删失及删失分布可迁移等假设。

### 可选生存树模型

在具有相应额外依赖的环境中安装 `ov-radiomics` 的 `survival-ml` 扩展。源码目录可运行 `python -m pip install ".[survival-ml]"`。组合中加入 `rsf` 或 `boosting`，使用 scikit-survival 的随机生存森林、Cox 梯度提升。模型在训练后转换为独立的数值决策树，并核对评分和生存概率。重载已导出的模型只需基础包。提升树的 Breslow 基线在对数尺度计算，常规范围保持原有 v1 格式。超出常规浮点范围时使用带 `log_baseline` 的 v2 模型，需以支持该格式的版本重载。森林风险值为累积风险汇总，其绝对数值与 Cox 对数风险的量纲不同。

```console
ov-radiomics survival --demo --models cox lasso elastic_net rsf boosting --trees 100 --output results/survival-ml
```

(competing-events)=
## 竞争风险累积发生率

例如复发为 1，复发前死亡为 2，末次无事件随访为 0。Aalen–Johansen 估计同时考虑其他事件对无事件人群的影响。以下示例给出事件 1 的累积发生率。

```python
from ov_radiomics import survival

incidence = survival.aalen_johansen(
    [1, 2, 2, 3, 5, 5], [2, 1, 0, 2, 1, 0], cause=1
)
print(incidence[["time", "at_risk", "cumulative_incidence"]])
```

该入口提供非参数累积发生率。协变量调整的 Fine–Gray 回归需要另行建模。单一事件的 Cox 入口会拒绝 0 和 1 以外的事件编码。

## 独立数值对照

在相同的 160 条模拟开发记录上，使用 R `glmnet` 5.0（Breslow 并列处理）对照 5 个惩罚强度和两种 L1 比例，原始量纲系数最大绝对差约 3.2 × 10⁻⁸。R `survival` 的 `cox.zph(transform="identity")` 给出的整体卡方为 3.177963。采用左极限规则后，验证组 36 个月截断 Uno C 为 0.607664，12、24、36 个月网格 IBS 为 0.210947。详见[扩展生存测试](../../tests/test_survival_comparison.py)和[原生核对](../../crates/radiomics-core/src/survival/tests.rs)。

[惩罚 Cox 的参考接口](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.linear_model.CoxnetSurvivalAnalysis.html) · [IPCW 一致性指数](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_ipcw.html) · [Brier 分数定义](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.brier_score.html) · [竞争风险累积发生率](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.nonparametric.cumulative_incidence_competing_risks.html)

在上述固定模拟表上，用 R `survival` 3.8.3 的 `coxph(ties="breslow")`、`survfit`、`survdiff` 和 `concordance(reverse=TRUE)` 独立验算。80 位验证患者的 240 个时点生存概率与参考的最大绝对差小于 1e-12。验证集 Harrell C 为 0.599545，两组 log-rank 统计量为 6.602454。

使用 scikit-survival 0.25.0 对照上述整数月份模拟数据，12、24、36 个月验证集 AUC 分别为 0.642782、0.663747、0.665838。独立核对保持原始模型拟合、预测值及评价时点不变，仅为使参考库在并列时刻也先计事件，将参考评价输入的事件时间和严格截断上限各提前 0.25 个月。该处理仅用于此整数网格测试。实际分析不调整随访时间。直接用[参考库原有时点取值](https://github.com/sebp/scikit-survival/blob/v0.25.0/sksurv/nonparametric.py)可复现旧右连续口径下的 AUC 0.642684、0.663180、0.663557，Uno C 0.606450 和 IBS 0.212235。上述数值仅用于软件回归测试。校验命令为 `python -m pytest -q tests/test_survival.py`。[时间依赖 AUC 定义](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.cumulative_dynamic_auc.html) · [一致性指数定义](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_censored.html)
