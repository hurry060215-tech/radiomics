# 多中心特征校正

在图像重建协议或扫描设备不同的中心之间，先诊断测量分布，再决定是否校正。此模块在 Rust 中估计 ComBat 位置与尺度参数，在 Python 中管理列名、样条基、训练状态和图形。

## 用开发集拟合

```python
import ov_radiomics as rad

data = rad.datasets.multicenter()
train = data.query("split == 'train'")
validation = data.query("split == 'val'")
features = data.filter(regex="^rad_").columns.tolist()

model = rad.harmonization.ComBat(
    batch="center", features=features, covariates=["age", "sex"],
    categorical=["sex"], method="parametric",
)
adjusted_train = model.fit_transform(train)
adjusted_validation = model.transform(validation)
print(model.diagnostics)
print(model.diagnose(validation).groupby("stage").eta_squared.mean())
model.plot(validation).savefig("batch-pca.pdf")
model.plot(validation, feature=features[0]).savefig("batch-distribution.pdf")
model.save("combat.json")
```

- `parametric` 对中心偏移与尺度进行正态、逆伽马经验贝叶斯收缩。迭代收敛标准为方差变化量相对于前值小于等于 10⁻¹⁰。
- `nonparametric` 用其他特征的经验分布作先验，逐列留一并在对数尺度计算权重，耗时随特征数近似平方增长。
- `location_scale` 只作位置尺度校正。可传 `reference="A"` 保留指定参考中心的原始数值，其他中心对齐至参考分布。
- `smooth=["age"]` 启用 ComBat-GAM 的非线性协变量项。自然三次回归样条的结点取自训练分位数，对非线性系数施加固定岭惩罚。用 `knots`、`penalty` 控制自由度和收缩，线性项与中心指示列不施加惩罚。该设计与其他 GAM 软件的平滑参数估计可能不同。

每个参与拟合的中心至少需要两行。设计矩阵秩不足时会报告混杂。全局常量原样保留，某中心独有的零方差列只移动均值，状态中保存列索引。仅有一个可用于经验先验的特征时保留该列的位置和尺度估计。原始输入必须是有限数值，训练集内处理缺失。明确提供 `features` 和可在预测时获得的协变量，结局、随访信息和患者标识不应参与估计。

## 冻结参数和未知中心

```python
development = train.query("center != 'C'")
calibration = train.query("center == 'C'")
external = validation.query("center == 'C'")
frozen = rad.harmonization.ComBat(batch="center", features=features).fit(development)
adapted = frozen.adapt(calibration)
corrected = adapted.transform(external)
print(adapted.diagnostics)
```

冻结模型拒绝未知中心和新协变量水平。新增中心需要独立、无结局的校准集，`adapt` 返回新模型，原训练参数保持冻结。记录校准人数、来源、配对方式和独立的评价对象；这属于新中心适配后评价。在嵌套交叉验证中，每折只对当前训练部分调用 `fit`，再对验证部分调用 `transform`。保存的 JSON 不含逐例特征，可执行 `rad.harmonization.ComBat.load("combat.json")` 重新加载。

`diagnose` 报告每列的中心间平方和占总平方和的比例，常量列结果为空。图形采用前后两个矩阵合并后的共同投影，PCA 为默认选项，安装 `embedding` 后可选 `method="umap"`。该投影用于描述，不参加预测拟合。校正后还应检查生物学效应保留程度和分中心验证。

## 参考验算

冻结用例按三个站点的固定模拟矩阵核对有无参考中心及三种算法。另在 8 个种子、6 种设置共 48 个模拟设计上与 neuroCombat 0.2.12 对照，最大绝对差约 6.76 × 10⁻⁶。参考实现的连续变量精度与迭代终止条件不同。验证范围与误差见[回归测试](../../tests/test_harmonization.py)。算法参考 [neuroCombat](https://github.com/Jfortin1/neuroCombat)。
