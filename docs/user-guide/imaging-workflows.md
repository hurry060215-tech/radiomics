# 从影像与标注到固定留出验证

已有 CT、病灶 ROI 和临床表时，可以用同一批留出记录回答三个不同的问题：影像能否区分结局，仅用临床变量的表现如何，联合模型是否带来增益。只有基础模型在完全相同的划分上产生折外预测，融合模型的权重才可以在没有接触留出标签的条件下学习。

## 影像与临床概率融合

从网页下载本页的脚本时，请一并下载[共用读写函数](../../examples/real/_common.py)，保留文件名 `_common.py`，与各脚本放在同一目录。安装本包及相应示例依赖后，可在该目录运行 `python 脚本名.py --help` 核对输入参数。

准备三份 CSV，每个 ID 在每张表中出现一次，三张表的 ID 集合须一致。ID 按原始字符串保存，如文件名包含 `.nii.gz`，三份文件使用相同后缀。

| 输入 | 本例读取的列 | 来源与用途 |
|---|---|---|
| 影像特征表 | `ID`、`original_firstorder_Mean`、`original_firstorder_Variance`、`original_firstorder_Entropy`、`original_glcm_Contrast` | 从源图和 mask 提取的四个预先指定特征。记录 ROI 标签、几何处理、离散化和方向聚合。 |
| 临床表 | `ID,age,BMI` | age 与 BMI 使用预测时点可获得的数值。同一研究应统一年龄和 BMI 单位。 |
| 结局与划分表 | `ID,label,group` | label 为 0/1，阳性为 1；group 为预先确定的 train/val。样本分组、终点和结局时间窗由研究者确定。 |

如果还没有特征表，先依照[影像文件教程](file-workflows.md)处理图像和 ROI，用包含一阶与 GLCM 的特征清单提取，在原生 `ExtractionResult.features` 里保留 ID 列。特定本地练习数据也可使用[教程 09](local-samples.md)的 `features.csv`。检查逐例 QA、提取失败、灰度离散化和图像空间后再连接临床数据。

```sh
python examples/real/ct_clinical_fusion.py --labels data/labels.csv --clinical data/clinical.csv --features data/features.csv --output results/ct-fusion
```

脚本对影像和临床分别拟合原生 Logistic 回归，在训练阶段学习中位数填补和标准化。两条流程共用三折外层和两折内层定义，种子 20261130，基础模型采用固定参数。融合 Logistic 只使用两个基础模型的训练折外概率；随后用完整训练集拟合的基础模型对 `val` 给分。阈值预设为 0.5。若同一患者有多个病灶或时间点，请先提供真实的患者键并使用[患者分组训练接口](training.md)。这个每记录一个 ID 的示例无法从文件名验证患者独立性。

| 输出 | 复核什么 |
|---|---|
| `protocol.json` | 源表哈希、特征清单、阳性编码、阈值、折数、记录数、包版本和脚本散列。 |
| `image/`、`clinical/`、`fusion.rad` | 两份基础模型的 `split_plan.json` 应一致；各自的 `oof_predictions.csv` 可追溯用于训练融合的分数。 |
| `holdout-predictions.csv` | 每个留出 ID 都有 image、clinical、fusion 三行，包含 `ID,view,probability,group`，并保留 `group=val`。 |
| `holdout-metrics.csv` | AUC 与 DeLong 区间衡量排序，Brier 衡量预测概率误差，灵敏度和特异度解释阈值 0.5 下的分类。AUC 相同的模型仍可能产生不同的错误和概率。 |

比较时先按 ID 核对三个模型的留出人群，列出阳性和阴性数，再解释 AUC、区间和阈值下的实数人数。需要调整阈值时，在训练阶段决定并冻结，然后使用新队列验证。绘图入口读取上述长格式概率表。[联合建模脚本](../../examples/real/ct_clinical_fusion.py) · [预测比较图](visual-style.md)

## 同一套记录怎样扩展

| 研究问题 | 可执行的部分 | 输入与解释边界 |
|---|---|---|
| 两份 ROI 勾画是否可重复？ | `examples/real/repeated_roi_icc.py` 按 ID 匹配两份标注，在相同提取参数下计算代表特征及 ICC(2,1) 区间。 | 先比较成对图像和 mask 的文件哈希、网格与 ROI 体素。两个文件完全一致时，高一致性只验证重复输入的处理稳定性。推断读者间一致性需要独立勾画。 |
| 瘤内与瘤周空间是否提供不同信息？ | `rad.mask.peritumoral_ring` 从原始 ROI 按毫米取环，可与器官 mask 取交集；分别提取后用 `rad.research.concat` 按键拼接。 | 先记录内外半径、单位、器官边界、实际体素数与空环。同一病灶的各区域始终属于同一患者组。 |
| CT 与 MR/DWI，或治疗前后的同一病灶怎样组合？ | `rad.research.concat` 连接已对齐模态；`rad.research.delta` 成对计算差、比值及相对变化。 | 要核对患者、病灶、模态、区域和时间点键，报告缺失配对并指定零分母策略。估计配准变换需要外部配准工具。随访特征只适用于其实际可用时间之后的任务。 |
| 怎样比较局部影像生境？ | `rad.habitat.fit` 对已准备的局部特征矩阵拟合 KMeans 并保存模型，可把类别关联回有坐标的观测。 | 跨患者比较同一编号时，在训练数据拟合并固定共享聚类中心；每例独立拟合得到的 H1 只代表该例的局部编号。 |
| 已有病理 SVS、patch 或 embedding 怎样接入？ | `examples/real/svs_patch_manifest.py` 用 Pillow TIFF 解码受支持的 RGB8、普通方向、level-0 不超过 8000 万像素的小型 Aperio 图像，按真实像素坐标选块；`examples/real/patch_features.py` 进行原生 QC、特征和层级聚合。 | 更大的多分辨率 WSI、特殊方向和其他压缩编码应通过能够处理该文件的外部阅读器解码。保存 level-0 坐标、有效像素、tile/slide/patient 键，再做覆盖图。已有每患者分数只支持患者级解释。 |
| 已有外部深度学习输出怎样使用？ | 把有明确样本或 tile ID 的固定 embedding、经审计的折外概率导入表格、聚合及建模流程。 | 3D 网络训练、分割网络、弱监督 MIL、Grad-CAM 和时序 Transformer 需要外部实现。有监督编码器也须保持训练患者隔离。 |
| 有删失生存或多中心资料怎么办？ | 用[生存分析](survival.md)拟合 Cox 模型、计算时间依赖 AUC。可用 `SplitPlan.center_holdout` 按中心留出，再看[分中心评价](study.md)。 | 采用明确的起点和事件定义。右删失与确认无事件的状态应区分。同一来源的 train/val 只支持同来源留出解释。 |

针对重复勾画，先按轮次准备两个包含 `images/` 和 `masks/` 的目录，两边使用相同记录键。只有现有网格满足脚本列出的微小头部漂移条件时才启用相应最近邻校正。核对 `ICC(2,1)` 的点估计及区间状态；重复文件可给出 1.0，而零残差方差可使区间无法估计。[重复勾画 ICC 脚本](../../examples/real/repeated_roi_icc.py)

```sh
python examples/real/repeated_roi_icc.py --first first_delineation --second second_delineation --header-drift-mm 0.001 --output results/icc
```

(paired-tumor-ring)=
## 从同一幅影像提取瘤内与毫米瘤周特征

用一个 cohort CSV 指定每个病灶样本的 `sample_id,patient_id,image,mask`，路径相对于 CSV。每行可提供正整数 `roi_label`（默认 1）及可选的 `organ_mask`。同一患者可有多行，样本 ID 必须唯一。准备带有毫米空间单位的 2D 或 3D NIfTI，并保留原始文件。

```sh
python examples/real/paired_roi_ring.py --cohort cohort.csv --outer-mm 3 --bin-count 32 --preview --output results/roi-ring
```

该例按体素中心的物理距离选取 `0 < 距离 ≤ 3 mm` 的外环，考虑各方向真实 spacing。可传 `--inner-mm` 排除最近的一段距离。指定 `organ_mask` 后只保留器官内非零体素；未指定时，环只受距离与影像视野限制。环与所选 ROI 的交集须为零。3 mm 和 32 个灰度箱是本例的显式参数。

满足距离条件的未选中孔洞或其他标签也可能进入环，器官掩膜可限制其解剖范围。每个成功样本产生一行 `paired-features.csv`。前缀 `roi::` 和 `ring::` 区分两个区域，默认每区 16 项一阶和 11 项基础形态。需要全部原生特征时添加 `--full`。每次按两个区域各自的强度范围离散化。患者、病灶、模态及时间点元数据独立于数值列。下游模型沿用患者分组。

`pair-qc.csv` 保存每个输入的文件哈希、来源标签、网格偏移、两个区域的体素数、未定义特征数和外环触及视野边缘标记。边缘标记提示完整物理壳层可能超出可见范围。空环、标签缺失和不兼容几何记录为失败；程序保留成功行并以非零退出码提示检查。可选的首例 PNG 只预览一个切面，3D 特征使用完整掩膜。每次运行使用新的输出目录。

默认使用原生网格检查。如果事先核实同尺寸影像与 mask 的微小差异仅来自头文件舍入，可明确传入 `--max-header-drift-mm`，仅在最远外角点位移不超过指定上限时就近重采样 mask。该选项不估算配准变换，也不变换影像强度。

[瘤内与毫米瘤周脚本](../../examples/real/paired_roi_ring.py) · [共用函数](../../examples/real/_common.py) · [区域组合契约](../research-native.md)

扩展到多模态或前后两次扫描时，先核对配对键与源文件身份。可按配对键比较影像、mask 的 SHA-256，再结合采集记录确认模态和时间点。两套目录中配对文件字节完全相同时，能验证重复计算，不能据此估计模态增益或病灶变化。

病理流程从实际像素坐标选择 patch，保留切片与层级键后再比较局部特征。[SVS 选块脚本](../../examples/real/svs_patch_manifest.py) · [病理操作指南](pathology.md)

## 按既有分组描述右删失生存数据

若已有 `ID,group,duration,event`，可在安装了可选 statsmodels 的环境中画 Kaplan–Meier 曲线。每个 ID 一条记录，观察时间从共同起点计，`event=1` 表示该时刻发生事件，`event=0` 表示右删失。同一时刻的事件和删失均进入该时刻事件发生前的风险集。图中加号表示删失，底部表格列出相应时间点前仍在风险集的记录数；曲线只延伸到该组最后的观察时间。

```sh
python examples/real/survival_distribution.py --input data/survival.csv --time-unit "source units" --output results/survival
```

`survival-table.csv` 保留每组各观察时刻的事件、删失、事前风险人数和 KM 概率；`risk-table.csv` 对应图中表格。按原始 train/val 分组描述样本构成可以发现随访长度或事件分布的差异。分组曲线本身不估计治疗效果，也不训练预后模型。[生存分布脚本](../../examples/real/survival_distribution.py) · [statsmodels 的右删失估计定义](https://www.statsmodels.org/stable/generated/statsmodels.duration.survfunc.SurvfuncRight.html)

## 已有皮肤照片标注的坐标质控

图像级分类、目标框和区域轮廓对应三个标注层级。将三种任务分别置于各自的目录中，每张 JPEG 配一份同名 LabelMe JSON。脚本校验 JSON 的图像名与实际解码尺寸，分类要求恰有一个启用的布尔 flag，矩形使用两个对角点，多边形至少有三个不同顶点并有非零面积。所有点都要是有限的 `(x,y)`，以左上角为原点，落在图像外边缘围成的坐标范围内。

```sh
python examples/real/image_annotation_qc.py --classification data/class-flags --detection data/boxes --segmentation data/polygons --output results/skin-qc
```

`records.csv` 给出每张图的核查结果与错误；`summary.json` 统计图像级 flags 和不同标签的目标数量。本地生成的 `classification.png`、`detection.png`、`segmentation.png` 并排展示原图和实际标注。分类图只显示整幅图的标签。框和轮廓保留原始坐标，预览优先展示目标较多的记录。此步骤不产生预测，计算 Dice 或检测准确率需要另行提供模型输出和评价方案。原始照片与标注叠加图均应遵循相同的数据使用与共享要求。[标注质控脚本](../../examples/real/image_annotation_qc.py)
