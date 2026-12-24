# 模型增益、稳定性和科研图表

`rad.pl` 直接读取已拟合的结果。它可以接收 `rad.study` 的二分类研究、`rad.ml` 的模型比较、配对的多视图模型或已经对齐的 `(y_true, scores)`。二分类曲线默认使用留出组。多分类需要指定 `target_class`，多个验证组需要指定 `group`。

## 用同一批患者核对新增变量带来的变化

```python
import ov_radiomics as rad

data = rad.datasets.binary().dropna(subset=["outcome"])
analysis = rad.multimodal.compare(
    data, {"imaging": ["volume", "texture"], "clinical": ["age", "stage"]},
    categorical=["stage"],
)
gain = analysis.increment("clinical", "imaging+clinical", cutoffs=[0.2, 0.5], seed=42)
print(gain[["metric", "estimate", "lower", "upper"]])
rad.pl.roc(analysis, bootstrap=200).figure.savefig("views.pdf", bbox_inches="tight")
```

比较表使用同一批独立观察对象。以事件组风险上调比例减去下调比例，加上非事件组下调比例减去上调比例得到 NRI。提供严格递增的 `cutoffs` 时，分界点计入较高风险组。省略切点时计算连续 NRI，完全相同的风险不计入上调或下调。IDI 是新旧模型判别斜率的差，判别斜率为事件组平均概率减非事件组平均概率。AUC 增益和 IDI 取新减旧，Brier 降低量取旧减新。

`rad.evaluation.compare_risk(data, "clinical", "joint", patient="patient_id", outcome="outcome")` 用于预先汇总的患者级预测表。按患者键排序，拒绝重复编号，要求每组至少两例。每次在事件、非事件组内分别有放回抽样，两个模型共享同一组抽样索引，默认 1,000 次。百分位区间反映固定模型在当前评价样本中的抽样不确定性。预先确定风险阈值与比较对象，同时检查校准和决策曲线。

## 组合建模图

```python
result = rad.study.analyze_study(None, demo=True)
with rad.pl.style(palette="radiomics", font_size=10, dpi=120):
    panel = rad.pl.panel([
        lambda ax: rad.pl.roc(result, bootstrap=200, ax=ax),
        lambda ax: rad.pl.pr(result, ax=ax),
        lambda ax: rad.pl.calibration(result, bins=8, ax=ax),
        lambda ax: rad.pl.dca(result, ylim=(-0.1, 0.5), ax=ax),
    ])
    panel.savefig("performance.pdf", bbox_inches="tight")
```

ROC 阴影是按结局分层抽样后在固定假阳性率上的逐点区间。校准图按分位数分箱，同分患者保留在同一箱，误差线为分箱观察率的 Wilson 区间。`rad.pl.set_style` 只更改当前上下文的新图设置，`with rad.pl.style(...)` 退出后恢复先前配置。

| 研究任务 | 入口 |
|---|---|
| 分中心 ROC | `rad.pl.site_roc(result)` |
| 指标热图、雷达图 | `rad.pl.heatmap(result)`、`rad.pl.radar(result)` |
| OR、HR、ICC 森林图 | `rad.pl.forest(result)`，也可直接传入 ICC 结果表 |
| 线性或树模型贡献 | `rad.pl.shap(result)` 或传入 `rad.explain.tree_shap` 的结果 |
| 列线图 | `rad.pl.nomogram(result)`，多页 Logistic 可指定 `page` |
| 相关矩阵、层次聚类 | `rad.pl.correlation(corr, cluster=True)`，需要 `plots` 依赖 |
| 个体分布 | `rad.pl.raincloud(scores, groups)`、`rad.pl.waterfall(scores)` |
| 局部结构探索 | `rad.pl.embedding(X, groups)`，UMAP 另装 `embedding` 并指定 `method="umap"` |
| KM、在险人数与风险排序 | `rad.pl.survival(fit)`、`rad.pl.risk_panel(fit, features)`，后者按患者编号连接数值表 |

## 重复筛选

```python
table = rad.evaluation.stability(
    data, ["volume", "texture", "age", "noise"], method="mrmr",
    top_k=2, repeats=5, cv=3,
)
rad.pl.stability(table).figure.savefig("frequency.svg", bbox_inches="tight")
rad.pl.stability(table, matrix=True).figure.savefig("folds.svg", bbox_inches="tight")
```

使用 `rad.evaluation.stability(method="lasso", ...)` 和 `rad.FeatureSelector(backend="rust", lasso=True).fit(...)` 时，二分类默认选择 L1 Logistic，多分类用逐类 L1 Logistic 的变量并集，回归使用平方损失 LASSO。结果的 `attrs["sparse_method"]` 和选择器的 `sparse_method_` 可核对实际求解器。复核旧二分类平方损失结果时显式指定 `sparse_method="squared_lasso"`。单独调用 `fit_path` 画系数路径仍按平方损失与折内均方误差选择及重拟合。

筛选频率来自开发集反复分折，每次只在训练部分重拟合预处理和筛选器。模型评价仍应在隔离的外层验证或独立队列上进行。

## 导出研究成果

```python
rad.report.export(
    result, "study-figures", formats=["html", "pdf"],
    figures={"Performance": panel, "Clinical effects": rad.pl.forest(result)},
    title="Binary prediction study", dpi=300,
)
```

默认写入汇总 CSV 表和所选图的 PNG、SVG、PDF 文件。安装 `report` 扩展后，可在 `formats` 中加入 `"xlsx"` 和 `"docx"`。Word 和 PDF 提供适合阅读的表格预览，完整数值见 CSV 和 Excel。接收拟合对象时，`individual=True` 会一并写出包含病例编号的明细表。直接传入字典时按指定文件内容导出。需要保存可重载模型时，另外调用研究对象的 `save` 方法。
