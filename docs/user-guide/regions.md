# 多标签、分层瘤周和 2D / 2.5D 测量

一幅影像可包含多个病灶标签。先明确各标签的意义、瘤周距离和测量维度，再比较不同区域的模型。基础安装即可计算下列区域和特征。

## 单病灶与相邻毫米环

```python
import ov_radiomics as rad

sample = rad.datasets.phantom()
result = rad.regions.extract(
    sample, labels=[1], rings_mm=[3, 6], mode="3d", bin_width=10
)
print(result.qc[["region", "voxels", "measure", "unit", "touches_edge"]])
print(result.features[["region", "original_firstorder_Mean"]])
table = result.wide()
print(table.shape)
result.save("demo-regions")
```

`labels=[1]` 提取标签 1 的病灶。上述配置得到三个区域，每个区域独立测量 107 项三维 Original 特征。宽表含 `ID`、`patient_id` 和 321 个带前缀的测量列。

| 区域名 | 范围 |
|---|---|
| `roi-1` | 原始掩膜中标签为 1 的所有体素 |
| `ring-1-0-3mm` | 到病灶最近前景体素中心的欧氏距离大于 0 mm、至多 3 mm |
| `ring-1-3-6mm` | 距离大于 3 mm、至多 6 mm |

距离根据仿射轴向量的物理长度换算，支持各向异性网格，要求已知空间单位及正交体素轴。瘤周环只允许取原掩膜的背景体素。可传入与影像网格一致的 `organ_mask`，将瘤周限制在器官掩膜的非零范围内。病灶本身保持原来定义。

指定 `labels=[1, 2]` 可分别处理两个病灶。每个病灶的环相互独立，两个病灶邻近时，其外环可能共享部分背景体素。每个环也会保留符合物理距离条件的内部孔洞。对不同区域建模时需要共用患者分折。

`on_empty="record"` 保留空区域的 QC 条目及其原因。若其他区域有观测，空区域对应的特征为缺失。若所有区域为空，只返回身份和区域记录，需核对输入；希望立即停止时使用 `on_empty="raise"`。`touches_edge=True` 表示所测区域接触图像边界，需要检查视野截断。

## 二维与跨层计算

```python
import ov_radiomics as rad

sample = rad.datasets.phantom()
single = rad.regions.extract(sample, mode="2d", slice_aggregation="largest")
slices = rad.regions.extract(sample, mode="2d", slice_aggregation="weighted")
pooled = rad.regions.extract(sample, mode="2.5d", aggregation="direction_mean")
print(single.qc.selected_slice)
print(slices.slices[["slice", "pixels", "original_shape2D_MeshSurface"]])
print(pooled.features.original_glcm_Contrast)
```

| 方式 | 实际测量 |
|---|---|
| `mode="2d"` 与二维输入 | 18 项一阶、75 项纹理以及 9 项二维形态，共 102 项 |
| `mode="2d"` 与三维输入 | 选择最大切面，或在每个非空切面独立分箱并测量，再按切面平均或像素数加权 |
| `mode="2.5d"` | 整个选定 ROI 使用共同分箱。一阶统计使用全部选择体素，纹理矩阵仅统计面内邻居并跨层合并，共 93 项 |
| `mode="3d"` | 使用三维邻域和三维网格形态，共 107 项 |

`slice_axis` 使用 NumPy 轴，0、1、2 依次对应 z、y、x。三维输入下瘤周距离按三维网格构建，然后再按指定方式测量。`largest` 并列时取索引最小的切面，每个区域独立选择。`mean` 对非空切片的有效标量等权平均；`weighted` 按每层前景像素数加权，各列排除未定义值并重新计算分母。三维掩膜的 QC 体积始终以 mm³ 记录，切面形态面积以 mm² 计。

二维形态包括网格面积、像素面积、周长、周长面积比、圆形度、最大直径、长轴、短轴、延伸率。轮廓采用半像素边界，保留孔洞。退化轮廓可能出现未定义值。

在 2.5D 模式中，GLCM 和 GLRLM 的 `direction_mean` 先按方向跨层合并矩阵、逐方向计算特征后平均；`merge_matrices` 先合并所有层和方向再计算。GLSZM、GLDM 与 NGTDM 只统计面内关系，再跨层累积分布。[IBSI 聚合术语](https://github.com/theibsi/ibsi-doc/blob/master/docs/04_Radiomics_reporting_guidelines_and_nomenclature.rst)

## 输出与批量处理

`regions.csv` 每行一个区域，`features.csv` 为带区域前缀的宽表，`quality.csv` 保留区域体积、边界和失败原因。`slices.csv` 在选取切片时记录逐层结果。`masks.npz` 保留掩膜，`protocol.json` 记录物理网格和提取参数。安装 nibabel 后用 `result.save("new-folder", nifti=True)` 另存独立的区域 NIfTI 文件。

对[影像清单](file-workflows.md)可运行 `rad.regions.batch("cohort.csv", rings_mm=[3, 6])`。迭代器逐例处理，未显式指定 `labels` 时采用清单每行的 ROI 标签。原有多标签格式和影像强度均应在研究记录中核对。

## 独立数值验证

六组各向异性合成数据采用固定箱宽 2，在每种方向聚合规则下对照 PyRadiomics 3.0.1。二维部分比较 102 项，2.5D 对三个轴分别比较 93 项，共 4,572 个数值。按 `atol=1e-10, rtol=1e-8` 验算全部通过。附带的[自动回归](../../tests/test_regions.py)还验证了层间绝无邻接、区域互斥、空环、器官边界和不一致坐标网格。
