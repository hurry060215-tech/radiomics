# 多序列影像、配准与分批提取

在基础 wheel 上安装可选的 `registration` 依赖即可处理 NRRD、MHA、MHD、N4、刚性、仿射和 B 样条配准。DICOM 输入还需要 `dicom` 依赖。从源码安装这两组功能可运行 `python -m pip install ".[registration,dicom]"`。

## 先排查单位和重复序列

```python
import ov_radiomics as rad

print(rad.io.read_nifti_geometry("P01/T1.nii.gz"))
manifests = {"T1": "T1.csv", "T2": "T2.csv", "ADC": "ADC.csv"}
headers = rad.multimodal.audit(manifests, headers_only=True)
print(headers.groupby(["sequence", "status"]).size())
checks = rad.multimodal.audit(manifests)
print(checks[["patient_id", "sequence", "status", "content_checked",
              "identical_image_to", "identical_roi_to", "shared_across_patients"]])
```

`headers_only=True` 仅检查 NIfTI 头，列出单位、尺寸和影像与掩膜的网格是否完全相同。它不会检查体素是否完整。`status=unknown_unit` 时从采集记录核实单位，不会自动填入毫米。`different_grids` 需要回看方向、原点和间距。未读取或未成功解码像素时，`content_checked` 为假，不能据此判断是否存在重复影像。

默认检查逐对读取输入，按原始形状及解码后的数值计算摘要，分别比较影像和指定标签的前景。`identical_image_to` 指向同一患者之前出现的相同序列，`identical_grid` 另列二者网格是否相同。不同图像使用同一 ROI 时，只出现 `identical_roi_to`。同一份影像落在不同编号下会标出 `shared_across_patients`，应在患者分组前复核。不同文件的压缩方式或头信息可以不同。该检查无法排除重采样、裁剪、强度变换或换号后出现的近似重复。

`missing_sequences` 列出每个已出现的患者缺少哪些序列。`read_error` 行保留错误，`empty_roi` 表明目标标签没有体素。调用 `rad.recipes.prepare` 前可用本检查筛查大批文件。正式测量沿用原有的网格、标签和单位规则。

## 检查影像与标签

```python
import ov_radiomics as rad

sample = rad.io.read_sample(
    "P01/T2.mha", "P01/tumor.nrrd", patient_id="P01", sample_id="P01-T2",
    lesion_id="L01", modality="MR", region="tumor", timepoint="pre",
)
print(sample.image.geometry)
rad.io.write_volume(sample.mask, "checked-mask.nii.gz")
```

NIfTI 由 Rust 读取。其他受支持格式采用 SimpleITK 读取物理坐标，在 LPS 和 RAS 之间转换，数组轴序是 z、y、x。MetaImage 与 NRRD 以毫米为约定，使用前核实源文件的单位。MHD 头文件和相应原始数据文件需要一起保存。只处理实数、单通道 2D 或 3D 图像，掩膜必须是非负整数标签。

## MRI 偏置场与跨序列配准

```python
corrected, bias = rad.pp.n4(sample.image, sample.mask, return_bias=True)
prepared = rad.pp.prepare(sample, spacing=[1, 1, 1], normalization="zscore")
```

N4 在正信号组织中估计平滑乘性偏置场。掩膜应覆盖参与估计的组织。先核对信号与偏置场，常量图像、空掩膜和不匹配网格应先处理。使用 `prepare(..., bias_correct=True)` 可依次完成 N4、重采样、强度截断和标准化。用于建模时请保留原始文件与实际处理参数。

```python
other = rad.io.read_sample(
    "P01/ADC.mhd", "P01/adc-mask.mhd", sample_id="P01-ADC",
    patient_id="P01", lesion_id="L01", modality="MR", region="tumor", timepoint="pre",
)
series = rad.multimodal.align({"T2": sample, "ADC": other}, reference="T2", method="rigid")
print(series.qc)
reg = series.registrations["ADC"]
reg.save("adc-to-t2")
reloaded = rad.pp.load_registration("adc-to-t2", sample.image, other.image, moving_mask=other.mask)
features = series.extract(bin_count=32)
```

使用 `rigid`、`affine` 或先刚性后 `bspline`。多序列默认使用互信息，同对比度图像可显式选 `metric="correlation"` 或 `"mean_squares"`。配准变换将固定网格物理点映射至移动图像采样位置。影像使用线性插值，标签使用最近邻。用 `reg.propagate(other.mask)` 将同一移动网格上的其他掩膜带到参考网格。若所有序列要使用参考图的同一份勾画，可显式指定 `use_reference_mask=True`。

检查配准前后重叠比例、图像互信息、相关性、前景 Dice 和 `overlay.png`。B 样条另给出非正雅可比行列式的体素比例。优化终止原因和图像指标不能保证病灶解剖对应，需要查阅同一患者的采集与取材记录。确认输入已在同一网格时才使用 `method="identity"`。

## 多时间点和多模型对比

```python
import pandas as pd
import ov_radiomics as rad

visits = pd.DataFrame({
    "sample_id": ["P1-pre", "P1-mid", "P1-post"], "patient_id": ["P1"] * 3,
    "lesion_id": ["L1"] * 3, "modality": ["CT"] * 3, "region": ["tumor"] * 3,
    "timepoint": ["pre", "mid", "post"], "volume_mm3": [90, 75, 60],
})
changes = rad.delta.analyze(visits, visits=["pre", "mid", "post"],
                            comparison="all", features=["volume_mm3"])
print(changes.wide())
```

`baseline` 对比第一期，`adjacent` 只比较相邻时点，`all` 比较所有时间对。先根据采集和病灶编号确认配对。遇到零分母默认停止，`zero_denominator="missing"` 保留差值并将比值和相对变化记为缺失。随访数据只能用于该次检查完成后的预测。

```python
data = rad.datasets.binary().dropna(subset=["outcome"])
result = rad.multimodal.compare(
    data, {"image": ["volume", "texture"], "clinical": ["age", "stage"]},
    categorical=["stage"], combinations_mode="all",
)
print(result.metrics.query("group == 'test'")[["view", "auc", "brier"]])
result.fusion.save("fusion.rad")
```

输入按样本组织并提供患者键。各视图采用同一份患者划分，逐视图和特征拼接模型使用原生 Logistic，概率融合以训练折外概率拟合。选择 `individual`、`joint` 或 `all` 控制组合数量。预先指定感兴趣的组合，避免按留出结果反复选模。

## 逐批提取和续算

```bash
ov-radiomics extract --cohort cohort.csv --profile original --bin-width 25 --chunk-size 16 --cache cache --output run-a
```

`rad.features.stream("cohort.csv", "run-b", profile="original", bin_width=25, chunk_size=16, cache="cache")` 提供同样的 Python 入口。每块只在内存中保留当前的宽特征矩阵，全队列仍保留编号、几何和诊断记录。每个成功样本按影像、标签、身份、参数、依赖版本、Python 源码及原生实现摘要缓存。修改输入后仅复算失效项，失败记录重新尝试。中断后选择新输出目录并复用缓存即可。CSV 与清单共同组成 `rad.read_feature_table` 可重载的表。缓存包含本地身份和测量数据，和原图一起留在项目内部。
