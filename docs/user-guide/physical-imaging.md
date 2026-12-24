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

## 将 OmicVerse 的 DicomSeries 交给影像组学

已有 [`ov.radiology.DicomSeries`](https://github.com/omicverse/omicverse/blob/d8e106a6c00b60861884aad0535a0972cff2bb37/omicverse/radiology/_dicom.py) 时，调用 `rad.io.from_dicom_series`，同时给出研究编号和一个明确的 ROI。独立包只读取序列的公开接口，日常使用不需要安装 OmicVerse。要运行下面的示例，环境中需有提供 `ov.radiology` 和 `ov.radiomics` 的 OmicVerse，以及带 `dicom` 可选依赖的本项目。

在仓库根目录生成一套合成斜轴 CT 和带孔洞的 RTSTRUCT，输出目录需尚未创建。

```bash
python tools/generate_dicom_fixture.py --output demo-ct --modality CT
```

```python
import omicverse as ov

rad = ov.radiomics
study = ov.radiology.read_dicom_study("demo-ct/images")
(series,) = study  # 示例只有一个序列
ids = dict(sample_id="S01-CT", patient_id="P01")
sample, qc = rad.io.from_dicom_series(
    series, **ids,
    series_dir="demo-ct/images", rtstruct="demo-ct/rtstruct.dcm", roi_number=1,
    return_qc=True,
)
print(qc["shape_xyz"], qc["spacing_mm"], qc["frame_check"], qc["roi_voxels"])
result = rad.Radiomics.from_images(sample, profile="original", bin_count=16)
print(len(result.features))  # 107
```

多序列检查应先查看 `study.table()` 和 `study.skipped`，核实模态、层数和序列 UID，再用 `series = study[uid]` 指定已确认的序列。桥接不会根据文件名或目录自动挑选病灶。不同 ROI 来源使用以下参数组合。

| ROI 来源 | 传给 `from_dicom_series` 的参数 | 核查范围 |
| --- | --- | --- |
| 带物理坐标的标签图 | `mask="tumor.nii.gz", roi_label=7` | 支持 `MaskVolume` 和可由 `rad.io.read_mask` 读取的路径，要求毫米网格一致。传入 `ImageSample` 时还核对两项研究编号。 |
| 已按切片标注的数组 | `mask=labels_zyx, mask_sop_uids=source_uids` | 每层提供原始 SOP Instance UID，集合必须与影像一一相符，按空间顺序重排。数组的行列方向需与原图一致。 |
| RTSTRUCT | `series_dir=folder, rtstruct=path, roi_number=1` | 可改用唯一的 `roi_name`。核对原始序列、参考坐标系、轮廓与切片引用。 |
| DICOM SEG | `series_dir=folder, seg=path, segment_number=1` | 支持同网格二值 SEG。分数 SEG 必须另给 `threshold`，例如 `0.5`。 |

选择非 1 标签时，桥接将它与标签 1 对调，其他标签保留。后续分析按默认标签 1 提取。空间对齐本身不能证明患者身份。可用 `mask_series_uid` 核对序列。指定 `mask_frame_uid` 后必须能从序列公开元数据或引用的原始 DICOM 核实。普通 NIfTI 配对通常显示 `frame_check="not_verified"`，需要结合院内配对表复核。请将研究编号与原始身份的对照、UID 及其摘要留在院内。

几何按 [DICOM 患者坐标规则](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)从 `pixel_to_patient` 推导，以切片法向投影排序。LPS 转 RAS 翻转物理坐标的前两轴，数组保持 z、y、x，仿射矩阵接收 x、y、z。序列的 `pixels` 已含线性缩放。桥接保留它的精度，带小数斜率的 float32 输出与直接用 float64 解码可能有舍入差异。

至少需要两张规则、等间距的单帧灰度切片。定位片、重复实例或位置、切片间距异常、机架倾斜及方向不一致会停止处理。等间距抽掉每隔一层的情况仅凭序列无法识别，应另核对完整性。RTSTRUCT 和 SEG 路径复用原有转换器，限受支持的未压缩经典 CT/MR，另核对 SOP 顺序、源图网格与强度。默认保留通过严格核对的标签网格。仅在确认是头文件舍入时才设置 `max_header_drift_mm`，例如 `0.001`。校正须小于最小体素间距的一半并保持每个标签不变。检查 `derived_affine_ras_mm`、`affine_ras_mm`、`header_drift_mm` 和 `mask_resampled` 可追溯实际网格。

完整交接自测可运行 `python tools/check_ov_dicom.py --output ov-dicom-check`。脚本调用真实 OmicVerse 接口，对两套合成 CT、MR 分别走 NIfTI 掩膜和 RTSTRUCT，比较体素、仿射、ROI 真值、特征顺序及 107 项 Original 数值。成功后将 4 组共 428 项对照写入新目录的 `receipt.json`。这个自测只验证软件交接。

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
