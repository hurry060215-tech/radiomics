# 生存分析与预后分层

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

## 如何读结果

- `summary.json` 保存病例流、来源、列名、阈值、时间单位、分组及评价时点。直接传入 DataFrame 时，`input_source` 为 `dataframe`，`input_sha256` 为空。通过 CSV 或命令行演示运行时，摘要记录原始输入字节的 SHA-256。训练集指标属于拟合表现，验证集标签来自输入表。医院独立性由研究设计核实。
- `hazard_ratios.csv` 提供未惩罚 Cox 回归的原始量纲系数、标准误、HR、95% Wald 区间和双侧 P 值。拟合仅使用训练集，并列事件按 Breslow 法处理。需事先控制变量数、检查比例风险和线性假设。无训练事件、共线或拟合不收敛时需复核研究设计。
- `predictions.csv` 包含每位纳入患者的中心化对数相对风险、风险组、KM 分层和各时点生存概率。`baseline_hazard.csv` 给出训练特征均值处的累积基线风险。对时点 t，预测生存率为 `exp(-H0(t) * exp(risk_score))`。超出训练随访范围的预测留空。
- `nomogram.csv` 记录各变量计分规则。单项得分为 `(取值 - zero_at) × points_per_unit`。把各项得分相加后对照列线图的总分轴读取生存率。图中范围取自训练集。所有系数均为零时省略列线图。
- `kaplan_meier.csv` 给出各时点前的在险人数、事件、删失、生存率和 Greenwood 对数双变换的 95% 区间。同一时点先计事件再计删失。两组 log-rank 检验使用含并列事件校正的方差。
- Harrell C 使用可比患者对。较早发生事件的患者具有更高评分时记 1 分，评分并列记半分。相同时间的两个事件不作比较，事件与同一时点的删失可以比较。缺少可比患者对时记录原因。
- `roc.csv` 给出累积病例、动态对照的 ROC 坐标。病例为截至该时点观察到事件者，对照为随访超过该时点者。通过训练集反向 Kaplan–Meier 法估计删失生存函数 G，在病例事件时间取权重 `1 / G(t)`。时点前已删失者不进入比较。该估计假设独立删失且训练集的删失分布适用于验证集。没有病例或对照、权重不可用或超出训练随访时显示原因。

这套流程面向单一右删失结局。存在竞争事件、左截断、重复事件或时变协变量时需要相应的统计模型。

## 独立数值对照

在上述固定模拟表上，用 R `survival` 3.8.3 的 `coxph(ties="breslow")`、`survfit`、`survdiff` 和 `concordance(reverse=TRUE)` 独立验算。80 位验证患者的 240 个时点生存概率与参考的最大绝对差小于 1e-12。验证集 Harrell C 为 0.599545，两组 log-rank 统计量为 6.602454。

使用 scikit-survival 0.17.2 的 Cox 模型与 `cumulative_dynamic_auc` 对照，12、24、36 个月模拟验证集 AUC 分别为 0.642684、0.663180、0.663557。上述数值仅用于软件回归测试。校验命令为 `python -m pytest -q tests/test_survival.py`。[时间依赖 AUC 定义](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.cumulative_dynamic_auc.html) · [一致性指数定义](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_censored.html)
