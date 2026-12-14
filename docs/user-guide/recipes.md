# 从一张患者表开始的 16 套课题

安装当前候选 wheel 后，在任意目录运行下列代码。示例会生成模拟资料、测量影像、拟合模型、保存图表，然后从硬盘重载模型。每次使用新的目录。无需下载病例或安装 OmicVerse。

```python
import ov_radiomics as rad

print(rad.recipes.catalog())
inputs = rad.recipes.prepare(1, seed=42)
measured = rad.recipes.measure(inputs, profile="original", bin_count=16)
print(measured.data.groupby("split").size())
print(measured.views)
run = rad.recipes.run(measured, "first-ct")
print(run.metrics[["stage", "model", "n", "auc", "brier"]])
print(run.summary["maximum_error"])
replay = rad.recipes.predict("first-ct", "first-ct/unlabeled.csv")
print(replay.head())
```

同一流程可简写为 `rad.recipes.run(1, "another-ct")`，或使用 `ov-radiomics recipe 1 --output another-ct`。在[课题目录](https://hurry060215-tech.github.io/radiomics/latest/recipes/index.html)选择一项即可下载相应 Notebook。

## 先生成空白输入表

```bash
ov-radiomics recipe
ov-radiomics recipe 8 --templates --output multiphase
```

在 `multiphase` 内填写 `patients.csv` 及三个影像清单。每个课题也可以用 `rad.recipes.templates(8, "input-files")` 生成对应的空白表和命令。手工模拟或重分组的演练必须标明数据来源，传入 `synthetic=True` 或附加 `--synthetic`。内置模拟示例自动标记。

患者表的 `patient_id` 为唯一字符串，保留前导零。`split` 的取值为 `train` 或 `val`，分别表示开发和验证。二分类 `outcome` 取 0 或 1。示意行仅展示字段和格式，实际建模还要求开发集有足够的独立患者与事件支持分折。

```csv
patient_id,split,outcome
001,train,1
002,val,0
```

每份 NIfTI 清单用 `sample_id` 作为唯一影像标识，路径相对本清单解析。掩膜和影像需要同一网格，`roi_label` 为空时选标签 1。在 Python 中直接传入清单 DataFrame 时，用 `ID` 表示检查编号并提供可解析路径。也可以传入 `rad.ImageSample` 的列表。序列顺序由课题定义，连接根据患者编号完成。重复、缺失或多余的患者键会使测量停止。

```csv
sample_id,patient_id,image,mask,roi_label
A001,001,arterial/001.nii.gz,masks/A001.nii.gz,1
A002,002,arterial/002.nii.gz,masks/A002.nii.gz,2
```

```python
headers = rad.multimodal.audit(
    {"arterial": "multiphase/arterial.csv", "venous": "multiphase/venous.csv",
     "delayed": "multiphase/delayed.csv"},
    headers_only=True,
)
print(headers.groupby(["sequence", "status"]).size())

study = rad.recipes.prepare(
    8,
    data="multiphase/patients.csv",
    images={
        "arterial": "multiphase/arterial.csv",
        "venous": "multiphase/venous.csv",
        "delayed": "multiphase/delayed.csv",
    },
)
print(study.audit.head())
measurements = rad.recipes.measure(study, registration="identity", bin_count=16)
print(measurements.tables["alignment"])
# Review alignment before fitting the model.
result = rad.recipes.run(measurements, "ct-three-phases")
```

`study.audit` 和结果中的 `image_audit` 在标准化及配准前检查重复影像。遇到不同序列内容相同或跨患者编号重复，报告首页会提醒复核，原始行仍保留。共用 ROI 单独记录。详细用法见[序列质控](physical-imaging.md)。

`identity` 仅用于已经配准并核对过网格的输入。真实影像需要配准时，先按[物理影像指南](physical-imaging.md)选择参考、方法、偏置校正与质控标准。图像模板将整批检查保留在内存。大体积队列可先按同一指南分批提取和续算，再用 [Radiomics 研究对象](python-cohort.md)或[分组模型比较](ml.md)分析特征表。

## 数据与输出

| 编号 | 输入与预设 | 核对结果 |
|---|---|---|
| 01 | CT，二分类 | 107 个 Original 测量，五个预定候选量，折内筛选，留出 ROC |
| 02 | CT，额外提供 `center`，允许验证结局留空 | 本地审计模型、接收端推理包、锁定预测、逐中心评价 |
| 03 | CT，增加 `age, BMI` | 影像、临床、联合和折外融合预测 |
| 04 | CT，`outcome` 为多个类别 | 宏平均指标、按类一对其余评价、单独重拟合的对照 |
| 05 | CT，`outcome` 为连续结局 | Ridge、随机森林、误差与残差图 |
| 06–07 | CT，默认外边界分别为 3 mm 或 2、4、6 mm | 区域测量、边界接触、体积及联合模型 |
| 08 | `arterial, venous, delayed` 三份清单 | 配准质量、分期和联合模型 |
| 09 | `T1, T2, ADC`，T1 和 T2 在各自 ROI 标准化 | 定量 ADC 保留输入单位，另可开启 N4 |
| 10 | `pre, mid, post`，各清单需 `lesion_id, region, modality` | 逐间隔配对清单与变化量。含治疗后记录的预测在最后一次测量后才可用 |
| 11–12 | CT，在开发患者上拟合共享生境 | 区域占比、强度、分区图、连通性 ITH 和组成多样性 |
| 13 | `duration, event, age, score`，无需影像清单 | KM、风险比、比例风险诊断、时间依赖指标和校准 |
| 14 | `duration, event, age` 和 `rad_` 开头的列 | 逐折筛选、LASSO Cox 与 Elastic Net 路径、留出表现 |
| 15 | `center, age, sex, calibration, outcome` 和 `rad_` 开头的列 | 从开发集预留独立校正样本，比较原始特征与冻结 ComBat 变换 |
| 16 | CT，增加 `age, BMI` | 留出患者逐一配对，AUC 差、Brier 降低量、NRI、IDI 和对数优势贡献 |

随访课题默认使用 OS，单位为月，指定 12、24、36 个月。`event=1` 记录目标事件，`event=0` 表示右删失。按研究实际设置 `endpoint`、`unit` 和 `horizons`。校正表的 `calibration=1` 指明独立校正行，该行必须属于开发集，其他行填 0。验证前冻结测量、筛选、阈值及分析方案。

每套课题只使用一名患者每个序列的一次检查。多病灶研究须先明确病灶选择或患者级汇总规则。需要其他选择器、模型和交叉验证设计时，用 `measured.data` 和 `measured.views` 转入 [rad.ml](ml.md)。多次测量同一患者时须按患者分组。

## 外院实际接收与延迟评价

课题 02 演示完整流程。接收方实际使用时只需要推理包及本地无结局表，不加载开发表。将 `study.json` 的 `outcome_column` 设为 `null`，指定列角色、分组与提取协议。单模型和联合模型的输入格式见[外院验证示例](https://github.com/hurry060215-tech/radiomics/tree/main/examples/real/external-validation-templates)。

```python
import ov_radiomics as rad

anchor = rad.validation.freeze(
    "model.rad-inference", "study.json", "predictions", study_type="independent_site"
)
print(anchor)
```

独立保存摘要。收到随访表后读取之前保管的摘要，逐一核对 `ID,target`。失访患者仍要有一行，`target` 留空。可用 `development_linkage` 和 `external_linkage` 指定有合法共同关联键的清单进行重叠核查。没有关联资料时，系统记录 `not_verified`。同院时间留出使用 `retrospective_temporal`，演练使用 `synthetic`。

```python
evaluation = rad.validation.score_site(
    "predictions", "outcomes.csv", "evaluation", expected_lock_sha256=anchor
)
print(evaluation)
rad.validation.verify_archive(
    "predictions", "evaluation", expected_evaluation_sha256=evaluation
)
```

命令行对应 `ov-radiomics validate predict`、`evaluate` 和 `verify`，各命令支持 `--help`。仅有单一结局类别的中心保留病例流、混淆矩阵和可计算的误差。此时 AUC 保持缺失。

## 复核与共享

打开 `index.html`，核对 `recipe.json` 的患者数、模型、参数、测量配置和重放差异。`results/tables` 保存完整表，`results/figures` 保存 PNG、PDF 和 SVG。可从本机报告目录重新运行 `python replay.py`。`unlabeled.csv` 包含已测量的输入，重放不重训模型，也不从原始影像重新提取。联合课题重放特征拼接模型，生存课题逐特征组、逐算法重放。

完整目录可含结局、逐例预测、文件摘要和本院编号，请保存在受控环境。只导出汇总结果时，可调用 `rad.report.export(run, "manuscript", formats=("html", "pdf"), figures=run.figures)`。需要 Word 或 Excel 时使用 [report 扩展](plot-and-compare.md)。外院仅传递经过审核的推理包及测量说明。
