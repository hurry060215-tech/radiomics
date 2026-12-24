# 生境分区、区域特征和 ITH

将 ROI 内部的局部影像测量聚成若干类，可展示各类所占比例、空间连通性和独立区域的纹理。生境编号代表由指定特征和模型划出的数学分组。若需要将同一编号用于不同病例，必须先在训练影像拟合共享模型，再应用于其余影像。组织学含义还需配对资料验证。

## 先检查一例

```python
import ov_radiomics as rad

sample = rad.datasets.phantom()
result = rad.habitat.analyze(
    sample,
    method="kmeans",
    n_clusters="auto",
    candidates=(2, 3, 4, 5),
    features=("intensity", "mean", "entropy", "contrast"),
    radii=(1, 2),
    bin_count=16,
    random_state=12,
)
print(result.scores)
print(result.summary)
print(result.heterogeneity())
result.plot().figure.savefig("habitats.pdf", bbox_inches="tight")
measurements = result.extract_features(bin_count=16)
print(measurements.wide().shape)
result.save("local-habitats")
```

上例计算两种窗口尺度，共享一列中心强度，共得到七列[局部测量](voxel.md)。`result.labels` 与原图同形，背景为 0，ROI 内正标签从 1 开始。拟合后按中心的特征列顺序进行字典序排序。单例模型的编号仅适用于本次分区。

`result.summary` 按生境给出体素数、比例、物理面积或体积、连通域数、最大连通域和原图强度均值。未出现的生境行仍会保留，计数及体积为零，均值为缺失。`extract_features` 在每个区域使用原始影像计算特征，三维输入默认每区 107 项。宽表列如 `habitat-1::original_firstorder_Mean`。也可以指定 [2D 或 2.5D 测量](regions.md)。

## 共享中心与验证队列

```python
import ov_radiomics as rad

training = []
for i in range(3):
    x = rad.datasets.phantom(seed=40 + i)
    training.append(rad.ImageSample(
        {"sample_id": f"image-{i}", "patient_id": f"case-{i}"}, x.image, x.mask
    ))

model = rad.habitat.fit_cohort(
    training, n_clusters=3, max_per_image=256, max_samples=700, random_state=12
)
model.save("shared-habitats.json")
new_scan = rad.datasets.phantom(seed=45)
validation = rad.habitat.apply(new_scan, "shared-habitats.json")
print(validation.summary[["habitat", "voxels", "fraction"]])
```

提供真实清单时，`rad.habitat.fit_cohort("cohort.csv", split="group", train_label="train")` 根据研究划分只读取训练行的扫描。患者或影像在开发和评价两侧重复时会报错。也可提供只含训练对象的 `ImageSample` 迭代器。每幅影像和全队列的取样上限通过 `max_per_image` 和 `max_samples` 约束。按种子和影像编号生成独立优先级，先做单影像抽样，再保留全局优先级最高的观察，避免将所有局部图同时加载。每例贡献的观察数受分区面积和上限共同影响。

`rad.habitat.batch("external.csv", model, cache="local-map-cache")` 逐例应用冻结的局部图设置、训练均值和标准差、中心及混合参数。模型文件使用带校验摘要的 JSON；不会存储训练体素矩阵。协议要求相同的 ROI 标签。用于交叉验证时，每个训练折要单独估计共享中心及聚类数，验证折仅执行 `apply`。跨序列或跨医院分析需事先核对空间标准、层厚、灰阶和病灶对应关系。

## 算法和聚类数

| 方法 | 每个观察代表什么 | 实现 |
|---|---|---|
| `kmeans` | 一个前景中心 | Rust 原生 KMeans，k-means++ 初始化，欧氏距离 |
| `gmm` | 一个前景中心 | 对角协方差高斯混合模型，按最大后验归类，保留均值、方差和先验权重 |
| `slic` | 一个空间连续的超体素 | 在 ROI 内依照物理间距生成 SLIC，再按每段的局部特征均值运行 Rust KMeans，每个超体素等权 |

基础安装支持 `kmeans`，使用 GMM、SLIC 或 NIfTI 导出时在 wheel 路径末尾添加 `[habitat]`。例如源码方式可用 `python -m pip install ".[habitat]"`。SLIC 的 `n_segments` 是目标超体素数量，`n_clusters` 是最终生境数量。`result.supervoxels` 可单独检查初始超体素。

生成超体素前，每幅图像在 ROI 内逐通道进行标准化，避免强度量纲主导局部纹理。超体素均值仍使用各通道的原始量纲，之后由模型的训练参数统一缩放。新模型在 `training.slic_scaling` 记录 `roi_zscore`。缺少这项记录的旧 SLIC 模型沿用原有未缩放通道，以便重放。使用 homogeneity 时如遇没有邻接对的窗口，分析会指出未定义测量。请核查半径、ROI 和特征选择。

`n_clusters="auto"` 比较训练观察中的指定候选数。优先选择轮廓系数最大的方案；并列时依次选择较高的 Calinski–Harabasz、较低的 Davies–Bouldin、较小的聚类数。超过 `score_size` 时，轮廓系数使用保留每类代表的可重复抽样，默认上限 2,048。另两个指标基于完整拟合矩阵。各候选的失败原因和入选标记记录在 `scores`。固定 k 时，若有效观察不足、出现空类或迭代不收敛，计算会明确中止。

## 异质性指标

本包采用以下连通性定义。对每个存在的正标签 i，统计连通域总数 nᵢ 和最大连通域体素数 Lᵢ，所有前景体素总数记为 N。

```text
ITH = 1 − Σᵢ (Lᵢ / nᵢ) / N
```

二维默认四连通，三维默认六连通。二维允许改用八连通，三维允许十八或二十六连通。每个标签各自连成完整的一片时该值为 0。分区碎片越多，得分往往越高。可直接调用 `rad.habitat.ith_score(labels, connectivity=6)` 对既有三维标签图计算。还会提供 Shannon 熵（以 2 为底）、按实际出现的生境数归一化的熵和 Simpson 多样性。接触方式、噪声和体素尺度都可能影响估计值。

拓扑定义参考 [Li 等，European Radiology](https://pubmed.ncbi.nlm.nih.gov/36001124/) 与 [公开连通域公式](https://lichao312214129.github.io/HABIT/reference/features/ith_score.html)。这里的输入是已确定的分区图，完整分析结果还取决于所选的局部特征和聚类算法。

## 导出及核查

`result.save("new-result", features=True, nifti=True)` 将模型、标签、各区域的独立掩膜、分区对照表、叠加图和区域测量写入新目录。默认开启 NumPy 掩膜导出；`nifti=True` 会改用保留原仿射的 NIfTI 区域文件。PNG 和 PDF 叠加图只显示真实切面中的分区。

[自动测试](../../tests/test_habitat_spatial.py) 将三个聚类指标逐项对照 scikit-learn，将三维连通域计数对照 SciPy，并核查模型重载、扰动留出影像、输入行乱序和缺失生境。研究中还应复查各中心标签比例及预处理差异，检查使用同一共享模型后是否出现整片区域空缺。
