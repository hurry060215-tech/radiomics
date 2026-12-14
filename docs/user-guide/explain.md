# 树模型解释与个体响应

从一份已拟合的比较结果出发，解释实际参与预测的变量。先按研究目的指定评价组。计算过程中不会重新筛选特征或训练待解释模型。

## TreeSHAP

基础安装可训练原生随机森林。若要生成树路径解释，请在源码根目录安装 `python -m pip install ".[explain]"`，或在本地 wheel 文件名后附加 `[explain]`。以下代码使用独立模拟数据，默认解释二分类中的阳性概率。

```python
import ov_radiomics as rad

data = rad.datasets.binary()
result = rad.ml.compare(
    data,
    features=["age", "volume", "texture"],
    models=["LR", "RandomForest"],
    selection="mrmr",
    top_k=3,
    cv=3,
    seed=42,
)
held = data.loc[data.split == "val"].dropna(subset=["outcome"])
tree = rad.explain.tree_shap(result, held, model="RandomForest")
print(tree.importance)
tree.beeswarm().figure.savefig("beeswarm.pdf", bbox_inches="tight")
tree.waterfall(row=0).figure.savefig("waterfall.pdf", bbox_inches="tight")
tree.dependence("texture", interaction="age").figure.savefig(
    "dependence.pdf", bbox_inches="tight"
)
```

- **蜂群图**。每个点是一条观测。横轴表示对目标输出的有符号贡献，颜色表示该变量在当前数据中的相对值。按平均绝对贡献排序。
- **瀑布图**。从基线值开始，累加单条观测各项贡献得到该模型的输出。可以按行位置或字符串样本编号选择。缩短展示时其余变量的贡献合并为一项。
- **依赖图**。横轴为模型实际使用的编码和缩放后的值。纵轴为相应 SHAP 值。指定 `interaction` 可用另一个变量的数值着色，供观察变量间的关系。

`tree.features` 和 `tree.values` 的行列顺序一致。多病灶患者先按单条观测解释，再依照事先确定的患者聚合规则理解。多分类时必须指定 `target_class`，使用原始结局标签。

| 估计器 | 解释单位与来源 |
|---|---|
| 原生 RandomForest | 将树结构、阈值和节点训练样本数传入 SHAP。分类为类别概率，回归为预测值 |
| Python RandomForest、ExtraTrees、DecisionTree | 使用 SHAP 的树路径方法，单位与上述相同 |
| GradientBoosting | 分类解释各加法树的原始边际分值，回归解释连续预测 |
| XGBoost、LightGBM、CatBoost | 使用各自库的树贡献接口。二分类为对数优势，多分类为 softmax 之前的分值，回归为预测值 |

每次调用都会核对基线值加逐项贡献能否还原模型输出。可用 `tree.unit` 查询量纲。对数优势需要经 Logistic 函数转换为概率，多分类各类别分值要一起经 softmax 转换。未支持树路径分解的算法仍可使用下面的置换和响应曲线。

## 置换重要性、PDP 与 ICE

接着使用上面的模型和同一份有标签的留出记录。

```python
importance = rad.explain.permutation_importance(
    result, held, model="RandomForest", n_repeats=10, seed=42
)
print(importance[["feature", "mean_drop", "std_drop"]])

effect = rad.explain.partial_dependence(result, held, "texture", model="RandomForest")
print(effect.pdp.head())
print(effect.ice.shape)
effect.plot(show_ice=True).figure.savefig("texture-response.pdf", bbox_inches="tight")
```

置换重要性使用原始输入列，以完整患者为单位，在观测次数相同的患者之间打乱该列。多病灶按样本编号排序后保持块内顺序。没有同样本数匹配对象的患者保留原值；`permutable_rows` 记录可以参加置换的行数。每次重新使用已保存的填补、编码和预测参数。结果分别为 AUC 的下降、宏平均逐类 AUC 的下降或 RMSE 的上升。负值表示这次置换后评价反而改善。

PDP 和 ICE 使用保留的原始数值变量。默认网格覆盖指定人群非缺失值的第 5 至第 95 分位数，也可提供严格递增的 `grid`。程序在每个网格值上重新预测，并先对同一患者的观测取平均，再汇总患者。`effect.pdp` 提供患者平均预测及第 10、90 分位数，`effect.ice` 每行是一位患者。分位数描述人群差异。相关变量组合可能在实际队列中很少出现，解释这些图时应结合变量的联合分布。

[训练、比较与模型重载](ml.md)
