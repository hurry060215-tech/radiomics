# 从三维影像提取滤波特征

有一份 CT 或 MR 影像和相同网格上的 ROI 时，先选 `standard`。每个样本得到 **1,130 项特征**，其中原图 107 项，八个小波子带各 93 项，三个高斯拉普拉斯（LoG）尺度各 93 项。14 项三维形态只测量一次。样本编号和患者编号单独保存。

## 第一个例子

在已安装 Rust 构建环境的仓库根目录运行以下命令。已有候选 wheel 时，可将第一行的 `".[filters]"` 替换为本机的 `"路径/包文件名.whl[filters]"`。

```bash
python -m pip install ".[filters]"
python -m ov_radiomics.filters --help
```

先用仓库中的 IBSI 数字体模检查安装。下面的 Python 示例创建一个新的本地结果目录，写出特征表及输入协议。

```python
from pathlib import Path
import pandas as pd
from ov_radiomics import filters

source = Path("golden/ibsi_digital_v1")
out = Path("results/first-filtered")
out.mkdir(parents=True, exist_ok=False)
samples = pd.DataFrame([{
    "ID": "phantom",
    "patient_id": "phantom",
    "image": source / "image.nii.gz",
    "mask": source / "mask.nii.gz",
}])
result = filters.extract(samples, profile="standard", bin_count=16)
table = result.feature_table
assert len(table.definitions) == 1130
print(table.features[["ID", "original_shape_MeshVolume", "wavelet-LLH_glcm_Contrast"]])
table.save(out / "features.csv")
```

已有数组时，用 `rad.image.from_array` 创建影像，再用 `rad.mask.from_array` 创建标签，最后向 `filters.extract` 传入 `rad.ImageSample`。NumPy 轴顺序为 z、y、x，仿射矩阵的列顺序为 x、y、z。下面用同一体模演示，真实数据应先核对影像与掩膜的空间坐标。

```python
import ov_radiomics as rad

volume = rad.image.read_nifti(source / "image.nii.gz")
labels = rad.mask.read_nifti(source / "mask.nii.gz")
sample = rad.ImageSample(
    {"sample_id": "phantom", "patient_id": "phantom"},
    rad.image.from_array(volume.array, affine=volume.affine, spatial_unit="mm"),
    rad.mask.from_array(labels.array, geometry=labels.geometry),
)
single = rad.filters.extract(sample, profile="standard", bin_count=16)
pd.testing.assert_frame_equal(single.features, table.features)
```

## 批量处理自己的数据

准备 UTF-8 编码的 `cohort.csv`。文件路径相对于该表，可保留前导零。每一行对应一次影像记录，同一患者的多个病灶可共用 `patient_id`。可选的 `roi_label` 列优先于全局标签，默认标签为 1。附加的 `center`、`region`、`timepoint`、`modality` 和 `lesion_id` 进入元数据。临床表和结局在建模时按键连接。

```csv
sample_id,patient_id,image,mask,roi_label,center
001,P01,images/001.nii.gz,masks/001.nii.gz,1,A
002,P02,images/002.nii.gz,masks/002.nii.gz,2,A
```

选择固定灰阶宽度 `--bin-width` 或固定分箱数 `--bin-count` 其中一项。下例中的 25 是演示参数，需结合影像强度单位和研究方案设置。将输出写入新目录。

```bash
python -m ov_radiomics.filters --cohort cohort.csv --profile standard --bin-width 25 --output results/standard
python -m ov_radiomics.filters --cohort cohort.csv --profile all --bin-count 32 --output results/all
python -m ov_radiomics.filters --cohort cohort.csv --profile standard --wavelet db2 --levels 2 --sigmas 0.8 2.5 --bin-width 2.4 --output results/multiscale
```

大体积影像先用默认单任务运行。小波分解会在内存中生成多个全图系数数组，`--n-jobs` 会并行处理多名样本并增加峰值内存。仅运行特定滤波时，可将下表列出的单项名称直接作为 `--profile`。

| 配置 | 原图之外的图像通道 | 默认特征数 |
|---|---|---:|
| `original` | 无 | 107 |
| `wavelet` | 单层三维平稳小波，默认 `coif1` | 851 |
| `log` | LoG，默认 1、2、3 mm | 386 |
| `standard` | 小波和 LoG | 1,130 |
| `pointwise` | `square`、`squareroot`、`logarithm`、`exponential` | 479 |
| `transforms` | 四种逐体素变换加 `gradient` | 572 |
| `lbp` | `lbp2d` 一个通道，`lbp3d` 三个通道 | 479 |
| `all` | 上述全部 20 个衍生通道 | 1,967 |

每层小波保留七个高频细节子带，最后再保留一个低频子带。两层小波和两个 LoG 尺度共 17 个衍生通道，对应 1,688 项。波段名按 x、y、z 排列。奇数边长使用周期补齐，计算后裁回原网格。LoG 使用尺度归一化，各轴至少 4 个体素，且长度至少为 `ceil(sigma_mm / spacing_mm) + 1`。缺少任何指定尺度都会记录该样本失败。

### 预处理和网格

影像需要已知空间单位、三维正交网格和全图有限的标量强度。下例先调整体素间距，再裁剪强度。掩膜使用最近邻插值。可选的 `normalize` 支持 `method="zscore"` 和 `statistics="roi"`。命令行的 `--preparation` 接受相同操作列表的 JSON 字符串。计算顺序为准备影像、全图滤波、按 ROI 测量。对所有通道使用同一离散化规则，各通道分别分箱。

```python
prepared = filters.extract(
    "cohort.csv",
    bin_width=25,
    preparation=[
        {"operation": "resample_spacing", "spacing_mm": [1, 1, 1]},
        {"operation": "clip_range", "lower": -1000, "upper": 400},
    ],
)
```

默认执行原生网格检查。已核实微小差异来自头文件舍入时，可设置 `--max-header-drift-mm 0.001` 或 `max_header_drift_mm=0.001`。程序核对所有外角点的位移、尺寸和单位。最大位移必须在给定上限内且严格小于最小体素间距的一半，最近邻校正后每个标签必须与原数组相同。超过限制时需先复核原始数据或完成配准。

### 计算实现和结果核对

Rust 负责 NIfTI 解码、网格检查、四种逐体素变换、梯度幅值及每个通道的一阶与纹理计算。四种变换按全图最大绝对强度缩放，平方根与对数保留符号。全零影像的指数变换定义为 1，其余三项为 0。物理梯度采用毫米间距、中心差分和零通量边界，梯度图按照 SimpleITK 约定舍入为单精度。`original`、`pointwise` 和 `transforms` 只需要基础安装。

PyWavelets 生成小波，SimpleITK 生成 LoG。二维局部二值模式（LBP）用 scikit-image 逐轴位切片计算，半径为一个像素，均匀模式采用八个邻点，之后按三维 ROI 提取纹理。浮点输入的微小差异可能改变 LBP 编码。三维 LBP 采用 SciPy 和 trimesh，球半径为一个体素，细分一次，输出两级球谐响应和球面峰度。球面矩未定义会记录该样本失败。

成功后先检查 `diagnostics.csv`、`failures.csv` 和 `preview/`。预览显示输入影像和校核后的 ROI。部分失败时命令返回状态码 2，`features.csv` 仅收录完成全部通道的样本。原生未定义特征在表中保留缺失值和质量记录。Python 选择 `on_error="record"` 时，`result.features` 为失败 ID 保留空行，`result.feature_table` 仅含成功记录，全部失败时为 `None`。

训练时让 `rad.read_study` 同时读取 `features.csv` 和 `features.csv.manifest.json`，将后者设为 `feature_manifest`。模型可核对派生列使用的小波、尺度、分箱、方向聚合和预处理。单一有效 ROI 标签写入列协议，混合标签按样本记录。病例流、输入 SHA-256、软件版本和实际参数见 `provenance.json`。

## 独立参考验算

逐列对照需要相同的影像强度、ROI、毫米间距和滤波参数。对于 NIfTI，
本包按有效仿射矩阵的轴向量长度计算物理间距。SimpleITK 读取同一文件时
可能采用头文件 `pixdim` 中的浮点值。即使两者仅相差约 10⁻⁷ mm，
总能量、形态、LoG 及梯度仍可能超出严格数值容差。先记录并核对两个
读取器的空间定义，再在同一物理网格上比较算法。掩膜容差只控制图像与
勾画的配对，不能替代这一步。

三维 LBP 的零阶球谐响应按邻点计数计算，一阶响应按固定顶点顺序累加。
这样可以保留离散强度下的并列值，避免分位点附近的体素因浮点求和顺序
改变而进出鲁棒平均绝对偏差的计算范围。回归测试另用三组离散体模对照
PyRadiomics 生成的两幅球谐图像。

[参考生成器](../../tools/golden_filters_v1.py) 只调用 PyRadiomics 3.0.1 和图像依赖。[两套固定合成体模](../../golden/filters_v1/reference.json) 覆盖奇偶边长、各向异性、不同 ROI 标签、分箱和强度平移。[逐列测试](../../tests/test_filters.py) 检查名称与数值，采用 `abs(实测值 - 参考值) ≤ 1e-10 + 1e-8 × abs(参考值)`。同一体模中存在重叠通道，各行分别验收。下列最大误差来自 Windows x64、Python 3.12 下的实测。

| 体模与配置 | 通过列数 | 最大绝对误差 |
|---|---:|---:|
| 各向异性，`standard` | 1,130 / 1,130 | 1.46 × 10⁻¹¹ |
| 各向异性，`pointwise` | 479 / 479 | 2.91 × 10⁻¹¹ |
| 各向异性，`transforms` | 572 / 572 | 3.27 × 10⁻¹¹ |
| 各向异性，`all` | 1,967 / 1,967 | 3.27 × 10⁻¹¹ |
| 两层 db2，LoG 0.8 和 2.5 mm | 1,688 / 1,688 | 1.16 × 10⁻¹⁰ |

在带 `filters` 依赖和编译扩展的源码目录运行 `python -m pytest -q tests/test_filters.py`。无需安装 PyRadiomics 即可读取固定参考。另有使用 SimpleITK 梯度函数的逐体素对照，覆盖各向异性、单层、稀疏灰阶和连续强度。

## 本地性能诊断

在 Windows x64、Intel Core Ultra 9 285K、Python 3.12、Rust release 构建上，以同一批 12 份本地 CT 影像和 ROI 测量 `filters.extract`。每次用一个工作线程，固定分箱宽度 25，明确允许 0.001 mm 以内的头文件舍入校正。预热一份记录后重复三次，记录耗时中位数和整个进程的峰值工作集。计时覆盖读文件、复核摘要、校正、滤波和生成内存特征表，文件导出另计。

| 配置 | 初版 JSON 传输与 Python 变换 | Rust 直接解码和类型化数组 | 进程峰值工作集变化 |
|---|---:|---:|---:|
| `standard` | 6.943 秒 | 3.530 秒 | 292.1 → 273.5 MiB |
| `transforms` | 4.429 秒 | 0.847 秒 | 257.1 → 133.7 MiB |

两条路径在这 12 份记录上的数值缓冲区逐字节一致。本表衡量同一提取流程两种内部实现的差异。该批影像仅用于本地工程诊断，仓库提供合成体模用于公开复验。
