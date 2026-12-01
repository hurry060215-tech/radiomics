# Radiomics 仓库与文档站审核及下一阶段计划

2026 年 11 月 30 日，审核对象为 `hurry060215-tech/radiomics` 的 `main@1eba7e5455d5c1bf830a9e1834e8f5274af07fd3`、该提交构建的 Windows wheel 和 CLI，以及已部署的文档站。**下一轮先修复五个影响研究结果或合法输入的入口，再安排候选分发、真实性能复测和独立队列验证。** [审核提交](https://github.com/hurry060215-tech/radiomics/tree/1eba7e5455d5c1bf830a9e1834e8f5274af07fd3) · [文档发布元数据](https://hurry060215-tech.github.io/radiomics/publication.json)

本页保留审核时的行为和复现条件。修复后的验收口径、旧研究迁移和制品验证见[实施核对记录](../implementation-status.zh-CN.md)。

## 已验证的基线

| 范围 | 本轮可复核的结果 |
|---|---|
| GitHub | 远端主分支与本地审核提交一致。查询时开放 PR、开放 issue、GitHub Release 均为 0。源码标签 `v0.1.0` 指向 `bb2d3fe`，主分支比它多 59 个可达提交，两者的包版本均为 `0.1.0`。[源码标签](https://github.com/hurry060215-tech/radiomics/tree/v0.1.0) |
| CI | 同提交 17 个测试作业、4 个文档作业全部成功。Windows/Linux 各有 Python 3.9–3.12 矩阵，两平台的纯原生作业各通过 76 项。CI 中从 sdist 安装后运行所带套件为 310 通过、5 跳过。各矩阵作业覆盖重叠，测试数分别报告。[测试日志与产物](https://github.com/hurry060215-tech/radiomics/actions/runs/44114924966) · [文档部署](https://github.com/hurry060215-tech/radiomics/actions/runs/44114925121) |
| 本机 wheel 和 CLI | 下载该次 CI 的 Windows wheel、CLI 和 sdist，核对 wheel 与 sdist 的 `SHA256SUMS`。在临时检出中用解包的原始 wheel、已有 Python 3.9.21 依赖运行完整 pytest，**323 通过，14 个警告**。仓库外运行英文快速开始得到 Mean = 2.0。独立 CLI 对数字体模成功提取一行 66 个特征。这里复用了本机依赖，全新安装由上述 CI 另行验证。 |
| 数值与真实公开 CT | 对 SHA-256 匹配的 IBSI PAT1 CT/ROI，原图、重分割、裁剪各检查 66 个冻结参考值。当前 Python/Rust API 通过 198/198，当前 CLI 通过 198/198，沿用原容差。原图 ROI 为 125,256 体素。这 396 次比较来自**同一病例**。独立 IBSI 数字体模轨道在指定配置下有 54/55 项符合，raw Kurtosis 与 excess kurtosis 的定义差异已有记录。[CT 参考](../../public-ct-native-acceptance.md) · [支持矩阵](../../support-matrix.md) |
| 用户工作流 | 合成影像联合临床的二分类与折外融合、多分类与回归、病理 patch 到患者的示例均跑通。原生模型可保存、重载，并对无结局输入预测。第 07 课的 PAT1 只有影像与 ROI，第 08 课的 WDBC 有 569 条带结局的既有细胞核测量记录。二者支持各自教程的结论。影像提取到独立患者结局验证还需一套可贯通的数据。[WDBC 数据契约](../../user-guide/public-tabular.md) · [本地 09–10 输入契约](../../user-guide/local-samples.md) |

本次 Windows wheel 的 SHA-256 为 `261dfddcf47730115edcc57b085fe5590a36a89e197d0dd8bd215ebbb9b4c2c7`，sdist 为 `ef09da852cd2c88b8806d00befa430f505d31dd5cf56e04650ec918e9a22cc17`。Python 和 CLI 运行时报告的核心实现摘要为 `2bfb6ac2c20560ced773e773d8d458a767f2260273a06b5569e3c68d5a406b27`。

## 五个需要优先修复的入口

下表行为均由上述 CI wheel 和同提交示例在合成数据上复现。最后一列是建议加入 CI 的回归条件。随附脚本可按 `--case roi|geometry|legacy|pathology|external` 单独运行。[复现脚本](reproduce.py)

| 优先级与入口 | 实测行为及影响 | 合并前验收 |
|---|---|---|
| P0 · 多标签 ROI | 同一幅图显式指定 `roi_label=2`。通过 `bin_width=1` 调用得到均值 **20**、生效标签 `[2]`，改为带 `labels=[1]` 的完整配置后，调用仍成功，实际均值 **10**、标签 `[1]`。另一个单样本入口接受背景 `roi_label=0`，返回背景均值 90，而前景均值为 12。批量配置已有正标签校验。[Python 配置合并](../../../src/ov_radiomics/image.py#L313-L345) · [批量校验](../../../crates/radiomics-core/src/workflow.rs#L186-L191) | 区分未提供标签与显式传值。矛盾输入报告具体错误。保留并说明合法行级覆盖、多标签配置。对字典、JSON 文件、单样本、批量和 CLI 分别测试，断言实际均值、生效标签及缓存身份。 |
| P0 · 默认 Python 分折 | 30 名合成患者，每人两个病灶，均提供 `patient_id`。默认 `split_data` 在 `test_size=0.3, random_state=14` 时有 **12/30** 人跨训练和测试。继续使用默认 `train_models` 拟合三折 LR，进入训练集的 27 人中有 **12** 人跨多个折外验证折。默认兼容路径按行切分。原生患者分组路径有独立实现。[公共入口](../../../src/ov_radiomics/modeling.py#L16-L22) · [兼容实现](../../../src/ov_radiomics/_reference_modeling.py#L115-L149) | 标准患者列存在时检测重复患者。兼容路径可以明确拒绝并指向原生 `SplitPlan`，或执行真正的患者分组。覆盖自定义列、一人一行和一人多行，逐折验证训练与验证患者交集为零。 |
| P0 · 病理患者级评分 | `fit_unit="tile", scoring_unit="patient"` 时，交叉验证直接平均同一患者的所有 tile。公开患者评价先平均每张切片，再平均各切片。30 人、每人两张切片分别有 4 和 1 个 tile，同一批三折折外预测的 CV RMSE 为 **2.1844 / 1.9553 / 2.9574**，按公开患者聚合重算为 **4.0398 / 3.8468 / 4.8593**。切片取块数量会影响模型选择所依据的指标。[训练评分](../../../crates/radiomics-core/src/learning/training.rs#L407-L494) · [患者聚合](../../../crates/radiomics-core/src/learning/fusion.rs#L119-L177) | 调参、外折评分和公开评价采用同一层级与权重定义。对切片 tile 数失衡的分类和回归数据，用导出的同一份折外预测逐折重算指标，两端结果在声明容差内一致。 |
| P1 · 斜轴 NIfTI 几何 | 对 2×2×2 图像施加 11°、27°、43° 三轴纯旋转，按 NIfTI-1 的 float32 字段写入 sform。读回后归一化轴点积残差约为 `4.36e−8`，现行 `1e−10` 阈值触发 `sheared_affine`。重采样与按毫米生成瘤周环均报错，会挡住合法斜轴影像的这两条路线。[正交判定](../../../crates/radiomics-core/src/contracts.rs#L132-L143) · [NIfTI-1 字段定义](https://nifti.nimh.nih.gov/nifti-1/documentation/nifti1fields/) | 按头字段精度和允许的物理距离误差定义判定规则。在真实文件读写路径上覆盖多轴旋转、各向异性 spacing 和人为真剪切，分别验证毫米定位误差、合法操作和拒绝行为。 |
| P1 · 外部预测文件 | 在文件示例 `train --predict-study` 中，把已拟合的 4 条训练记录删除结局后作为“外部”输入。退出码为 0，产出 `external-predictions.csv`，4 行内部类型均为 `train/apparent`。底层识别出了训练来源，外层文件名仍会误导下游汇总。[导出位置](../../../examples/real/train_table.py#L213-L219) · [参数承诺](../../../examples/real/train_table.py#L313-L318) | 外部专用入口写文件前核对患者集合及队列身份。已拟合行、训练患者新增病灶均被拒绝。同研究的留出样本保留原身份。全新无标签患者通过。普通重预测接口继续支持带身份的 apparent/holdout 输出。 |

**模型共享。** 合成二分类训练生成的 `.rad` 含 `patient_classes`、`sample_patients` 和 `fitted.training_samples`，可把训练患者标识与类别、样本联系起来。审计用的完整模型具有保留溯源及重叠检查的用途。建议在导出和分享说明中列出实际字段。如确需跨机构交换，单独设计推理制品，用合成标识验证导出范围、预测一致性以及可执行的重叠检查。[模型写入](../../../crates/radiomics-core/src/learning/training.rs#L665-L681) · [安全与共享说明](../../../SECURITY.md)

## 网站检索与普通用户安装

生产 `latest` 对应 `1eba7e5`，冻结站点 `v0.1.0` 对应 `bb2d3fe`。对 147 个线上 URL 的最终 GET 均返回 200，内容与发布分支一致，覆盖 130 个 `latest` HTML 文件、搜索索引和 10 个 Notebook 下载。解析发布内容的 9,883 次站内超链接和 1,169 次锚点引用均找到目标。该检查覆盖 Pages 自身。GitHub 源码阅读路径另作检查。[版本入口](https://hurry060215-tech.github.io/radiomics/) · [教程目录](https://hurry060215-tech.github.io/radiomics/latest/tutorials/index.html)

- **中文检索。** 在 Chrome 里查询 `NIfTI` 命中 26 页，`患者` 和 `影像组学` 各命中 0 页，相关术语明明出现在正文。验收应在生成后的中英文页面上实搜，至少分别找到患者分组指南、影像组学教程与 NIfTI 入门页。[线上中文查询](https://hurry060215-tech.github.io/radiomics/latest/search.html?q=%E6%82%A3%E8%80%85)
- **README 到教程。** 在抽查的 10 个 GitHub 入口文件中，有 12 处二级链接指向仅在构建时生成的 `website/reference/`。例如安装指南的“自己的文件工作流”在 GitHub 返回 404，对应 Pages 页面可达。README 应把读者带入渲染好的站点。中文首程宜使用已实测的数组示例，wheel 用户在空目录即可得到均值 2.0。后续脚本及 Notebook 步骤再明确需要源码目录。教程总入口应说明 01–08 附执行输出，09–10 由用户用自有数据运行。[安装源文件](../../../website/installation.md#L75-L85) · [已部署工作流](https://hurry060215-tech.github.io/radiomics/latest/reference/user-guide/file-workflows.html) · [可独立运行的示例](../../../website/en/quickstart.md)
- **当前行为与历史报告。** 技术报告开头仍写 Mean 反例“当前尚未修复”。现有实现对该消去案例返回 0.5，与 `math.fsum` 一致，冻结的 PyRadiomics 值为 0.0。将报告开头标注为对应提交的历史结论，在 README、交付索引及报告摘要指向同一份当前状态。原始数值与容差继续保留。[技术报告](../../technical-report.md#L7-L13) · [当前回归测试](../../../tests/test_native_accuracy_known_gap.py) · [交付索引](../../delivery-index.md)

## 分发、性能与科学证据

**分发。** PyPI 和 TestPyPI 的 `ov-radiomics` 项目 JSON 在审核日均返回 404。GitHub 当前测试工作流有可下载的 wheel、sdist 与 CLI，需登录，当前这一批产物列出的到期日为 2027-02-15。`release.yml` 已定义手动发布流程，查询未见执行记录，GitHub 环境列表只返回 `github-pages`。现行流程分别在不同 dispatch 重新构建，发布作业取得的 `release-sdist` 与验收作业测试的 `sdist` 来自不同构建步骤。下一次候选应记录提交、版本与每个文件哈希，以同一份 wheel/sdist 完成验收和后续获批的分发。若使用新 tag，文档工作流和构建器里固定的 `v0.1.0` 也须覆盖新版本。[发布工作流](../../../.github/workflows/release.yml) · [维护流程](../../release.md) · [文档工作流](../../../.github/workflows/docs.yml#L3-L7) · [快照构建器](../../../tools/build_documentation_snapshots.py#L292-L298)

**性能。** 正式 Benchmark v2 的 854 条观测属于 `48ecb310`。同一公开 CT 的预载数组提取为 PyRadiomics 参考速度的 0.400×，读原始 NIfTI 到导出为 1.225×。后续已有 typed buffer 和显式线程并行工作，PR-8 相对 PR-7 在同一台 Windows 机器上比较原生 8 线程与原生 1 线程，两个阶段的加速分别为 1.4294× 和 1.5279×。下轮应使用修复后的同一候选与固定参考重新对照，同时保留单线程和显式多线程结果。只有新对照能回答当前版本与 PyRadiomics 的速度差。本轮执行了数值比较，未重跑完整性能网格。[原始 Benchmark](../../radiomics-benchmark-v2-results.md) · [独立并行测量](../../parallel-feature-optimization.md#L39-L69)

**研究证据。** 单例 CT 可以检验特征值，569 条 WDBC 记录可以检验带结局的表格建模。若下一阶段目标是证明本引擎在真实影像队列里的整条流程，应使用同一研究中能连接的影像、ROI、真实患者标识、结局和队列来源。先冻结患者分组和外部队列，再做填补、筛选、调参及阈值选择。以患者为单位报告病例流、缺失、区分度及区间、校准与失败样本。独立中心或时间队列尚未取得时，报告内部验证及数据依赖。[数据来源](../../../website/datasets.md) · [分组与结果契约](../../support-matrix.md)

## 建议实施顺序

以下按依赖安排，角色为建议分工，时间为估算。从修复到外部验证分别验收。

| 阶段 | 交付与负责角色 | 完成条件 |
|---|---|---|
| 第 1 周 · 正确性 | 影像接口维护者负责 ROI 与斜轴几何，学习核心维护者负责病理聚合。Python 与示例维护者负责患者划分和外部入口。五项可分开提交。 | 五组反例先红后绿，覆盖错误和合法输入。冻结 CT 参考值、单患者兼容流程、合法外部预测与原生分组测试通过。历史模型评估受影响时，迁移说明列出需要重新计算的指标。 |
| 第 1–2 周 · 用户入口，并行 | 文档维护者修中英文首程、GitHub 二级链接、搜索、教程清单、Mean 摘要和 `.rad` 共享说明。 | wheel 用户从空目录运行首例。三个搜索词能找到指定目标。README 到部署站的任务链接及锚点可达。文档审阅者可从结论追溯到当前测试或历史提交。 |
| 第 2 周 · 候选可复现 | 发布维护者在上述正确性修复后构建同一提交的两种 x86-64 wheel 和一个 sdist。CLI 单独标识。 | 两个 wheel 覆盖 Windows/Linux × Python 3.9–3.12 八个组合，待分发的同一份 sdist 在仓库外安装并跑套件，摘要与验收记录绑定。环境审批和注册表发布按维护者决定另行进行。 |
| 第 2–3 周 · 性能复测 | 数值与性能维护者用冻结参考、同硬件和既定计时协议先复测真实 CT 两条路径，再决定是否扩大到全网格。 | 同时报出单线程与显式多线程的重复次数、中位数、离散度、RSS、数值容差、提交及二进制哈希。依据瓶颈和原定门槛安排下一笔优化工作。 |
| 第 3 周起 · 真实队列 | 研究负责人可提前整理许可、病例字典及来源，待算法修复后冻结方案并运行。 | 同一批患者从影像/ROI 经本引擎提取到结局评价全程可追溯。内部折分患者交集为零。独立验证分开报告，模型及阈值在外部评价前锁定。时间取决于数据与结局是否齐备。 |

**本轮优先资源用于结果可信度。** 增加特征族、DICOM/RTSTRUCT、通用 WSI、深度模型或新平台发行，待核心结果和用户入口有上述验收证据后，按实际数据与使用需求重新排序。

## 本地复核

在匹配该提交的源码目录中，使用可加载原生 wheel 且具备 reference 和 pytest 依赖的解释器运行。脚本打印实际导入路径、合成案例的指标及导出类型，仅使用临时数据目录。五组案例也可以分别运行。

```bash
python docs/audits/2026-11-30/reproduce.py
python docs/audits/2026-11-30/reproduce.py --case pathology
```
