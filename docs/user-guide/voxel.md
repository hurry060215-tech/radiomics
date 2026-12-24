# 体素级局部特征与多尺度纹理

用局部图观察病灶内部的空间差异。下面的示例直接使用包内模拟 CT 和 ROI，在每个前景体素的周围测量两个半径。基础安装由 Rust 计算，结果保留原始体素索引和物理网格。

## 从三维图像生成局部图

```python
import ov_radiomics as rad

scan = rad.datasets.phantom()
maps = rad.voxel.maps(
    scan,
    features=["intensity", "mean", "entropy", "contrast"],
    radii=[1, 2],
    roi_label=1,
    bin_count=16,
)
print(maps.data.head())
print(maps.coordinates.shape)
entropy = maps.dense("entropy_r2")
maps.plot("entropy_r2").figure.savefig("local-entropy.pdf", bbox_inches="tight")
maps.save("demo-maps")
```

`maps.data` 的每一行对应一个 ROI 中心，行索引为原数组按 C 顺序展平的位置。三维坐标顺序为 z、y、x，二维为 y、x。多个半径共享原强度和灰阶列，窗口相关列带 `_r1`、`_r2` 后缀。只有一个半径时直接使用 `mean`、`entropy` 等列名。`dense` 将结果回填到原始影像网格，背景默认为 NaN。可传入 `fill=0` 指定其他背景值。

`demo-maps/maps.npz` 可以通过 `rad.voxel.VoxelMaps.load("demo-maps")` 恢复。目录还包含 `voxels.csv` 和 `protocol.json`。安装 nibabel 后可在保存时指定 `nifti=True`，每项测量单独写出一张 NIfTI 图，保留原始仿射和单位。

## 计算约定

- 半径 r 的单位为体素。三维窗口为边长 2r+1 的立方体，二维窗口为同边长正方形。三维输入可设 `plane="2d"`，在各个轴位切片内独立计算。
- 只使用窗口内同一 ROI 标签的体素。越界区域、背景、其他标签均排除。边界处的有效样本数可通过 `count` 检查。
- 灰阶分箱使用整个选定 ROI 的固定边界。可选固定箱宽 `bin_width` 或固定箱数 `bin_count`，省略两者时使用 16 箱。
- 对每个局部窗口，合并所有方向的距离一邻接对。二维采用八邻域，三维采用二十六邻域，每对只计一次。各方向的贡献由有效对数决定。没有邻接对时，`pair_count=0`，`homogeneity` 为 NaN。对比度和差异度保留原有的零值约定。建议同时导出邻接对数，检查小病灶或孤立区域。CPU 与 CUDA 的处理规则一致。
- 同一体素半径在不同层厚上对应不同物理范围。跨扫描共享模型前，应预先统一空间尺度和强度处理，并记录重采样方案。

| 变量 | 含义 |
|---|---|
| `intensity`、`gray` | 中心体素原始强度、正整数离散灰阶 |
| `count`、`mean`、`variance`、`std` | 有效体素数、均值、总体方差及总体标准差 |
| `minimum`、`maximum`、`range` | 最小值、最大值和极差 |
| `energy`、`rms` | 强度平方和及均方根 |
| `entropy`、`uniformity` | 灰阶概率的以 2 为底熵及概率平方和 |
| `pair_count` | 有效无向邻接对数 |
| `contrast`、`dissimilarity` | 邻接灰阶差平方的均值、绝对差的均值 |
| `homogeneity` | 每对 1/(1+灰阶差²) 的均值 |

## 分批处理与恢复

```python
from pathlib import Path
import ov_radiomics as rad

scan = rad.datasets.phantom()
first = rad.voxel.maps(scan, radii=[1, 2], cache=Path("voxel-cache"))
second = rad.voxel.maps(scan, radii=[1, 2], cache=Path("voxel-cache"))
assert second.cache_hit
```

批量时使用 `for result in rad.voxel.batch("cohort.csv", radii=(1, 2), cache="voxel-cache"):`，循环内立即处理或保存该例，释放局部图后再读下一例。每行清单的 `roi_label` 优先于统一标签。缓存键包含输入像素、掩膜、几何、身份、核心实现和测量配置。更换输入、分箱或半径会触发重算。每个完整缓存文件通过内容摘要核对，损坏时重新生成。缓存内可能含研究编号和局部图，应与研究数据一起在本机管理。

## CPU 和可选 GPU

`n_jobs` 控制 Rust 局部窗口的线程数。启用 CUDA 前，在当前环境安装与驱动匹配的 GPU 版 PyTorch，将 `device="cuda"` 传给 `maps`、`habitat.analyze` 或 `habitat.apply`。灰阶边界仍用 Rust 生成，窗口通过分块张量在 GPU 计算。请求 CUDA 时如无可用设备，会报告环境错误。超大单窗口可选用 CPU 实现。

验算包括三维、二维、按切片三种模式的逐窗口独立枚举，覆盖 ROI 孔洞、其他标签和图像边界。实际 CUDA 设备上，测试逐列对照全部 17 项，采用 `atol=1e-10, rtol=1e-10`。浮点运算次序会引入微小差异，临近聚类决策边界的样本应复核分区结果。[测试代码](../../tests/test_voxel.py) · [生境分区与 ITH](habitat.md)
