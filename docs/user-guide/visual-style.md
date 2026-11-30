# 研究图配色与导出

Radiomics 的图以白底、深墨文字、低对比网格为基础。主色为深青，第二色为赭色。多面板通过坐标范围、模型顺序和图例保持可比较性。这套 Python 实现参考了 thisplot 将调色板与主题分开管理的设计思路，配色、绘图代码与医学影像的数值映射由本项目维护。

## 先确定颜色代表什么

| 数据 | 图形规则 |
|---|---|
| 模型、队列和特征组 | 使用离散色。按研究方案声明顺序，在同一份报告中保持命名与颜色配对。ROC 还可配合实线、虚线和点划线。 |
| 计数、概率、密度 | 从浅到深的连续色阶表示量值。对比多个概率图时固定色标上下界 0–1；在图例写明单位。 |
| 相关系数或有正负号的效应 | 使用以中性浅色为中心的发散色阶。相关矩阵固定为 −1 至 1。对数效应量用 0 为中心，原始比值的无效应位置为 1。 |
| 原始影像与病理 | CT/MR 切面用灰阶显示强度，ROI 另用轮廓标记。RGB 病理底图保留来源颜色。局部概率图由有坐标的真实 tile 分数生成，图例说明色阶与覆盖范围。 |
| 二分类预测 | 混淆矩阵标明真实与预测方向。固定阈值结果同时显示分子、分母；多个模型在同一批样本上比较。 |

## 自定义图也可复用

公共入口是 `ov_radiomics.plot_style`。`COLORS` 提供 primary（#176B75）、secondary（#AF582D）、neutral（#536477）、ink（#203342）和 grid（#D8E1E5）等命名颜色。`CATEGORICAL` 提供八种类别色，`SEQUENTIAL` 与 `DIVERGING` 是 Matplotlib colormap。`style_axes` 只修改传入的坐标轴。

```python
import matplotlib.pyplot as plt
from ov_radiomics.plot_style import CATEGORICAL, style_axes

fig, ax = plt.subplots(figsize=(5, 3))
style_axes(ax)
ax.bar(["Train", "Holdout"], [188, 49], color=CATEGORICAL[:2])
ax.set_ylabel("Source records")
fig.tight_layout()
fig.savefig("records.svg", bbox_inches="tight")
```

已有指定的队列颜色时，保留研究自己的命名映射，并随结果归档。ROC 的 `palette` 参数可传模型名到颜色的字典。在复用坐标轴时，轴标签、图例、字体和字号也可在绘图后显式设置。

## 从固定留出预测生成中文报告图

在仓库根目录运行下列命令。`holdout-predictions.csv` 需要 `ID,view,probability,group`，`group` 为 `val`。原始标签表需要 `ID,label,group`，标签为 0 或 1。脚本逐模型校验预测记录是否完整、唯一，并按 ID 连接真实标签，样本行序可以不同。输出目录须为新目录，环境须可加载原生扩展并有中文字体，如 Microsoft YaHei、Noto Sans CJK SC 或思源黑体。

```bash
python examples/real/plot_local_validation.py --predictions /results/holdout-predictions.csv --labels /data/CT/label_multicenter.csv --output /results/validation-figures
```

每次导出同一张图的 PNG（240 dpi）、PDF 和 SVG。上半页并列展示 ROC 与四个固定概率区间的校准图，下半页按模型对齐 AUC、阈值 0.5 的阳性检出数与阴性识别数、Brier 分数。每一行的色标、点型和线型对应上方图形。校准面板的点面积反映分箱记录数，空分箱不绘点。图首标记同来源模拟外部验证，并列出留出集的阳性与阴性记录数。临床外部队列应按自身研究设计另作报告。[研究流程与文件约定](imaging-workflows.md)

下载[固定留出预测制图脚本](../../examples/real/plot_local_validation.py)，可复现图中分组、指标与配色。
