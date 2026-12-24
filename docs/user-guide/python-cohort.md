# Python 影像组学研究流程

安装一个与系统匹配的 `ov-radiomics` wheel 后即可运行以下模拟例子。模块名是 `ov_radiomics`。独立包提供自己的研究对象、模拟数据和报告，可以离线使用。OmicVerse 的可选适配层引用同一份实现。

## 第一个三维样本

```python
import ov_radiomics as rad

image = rad.datasets.phantom()
scan = rad.Radiomics.from_images(image)
print(len(scan.features))                         # 107
print(scan.data[["ID", "original_shape_MeshVolume"]])
print(scan.extraction.diagnostics)
scan.extraction.feature_table.save("phantom.csv")
again = rad.Radiomics.from_features("phantom.csv")
assert again.input_protocol == scan.input_protocol
```

`from_images` 默认使用 32 个灰度箱。实际研究根据预先确定的方案设置 `bin_width` 或 `bin_count`。使用 `profile="transforms"` 在基础包中得到 572 列。安装 `filters` 扩展后，`profile="standard"` 默认给出 1,130 列，`profile="all"` 默认给出 1,967 列。多层小波、LoG 尺度、物理间距和输入范围见[滤波指南](filters.md)。

## 自己的影像和临床表

准备一份 `images.csv`，每行含唯一的 `sample_id`、真实 `patient_id`、`image` 和 `mask`。路径相对于清单目录。多个病灶使用不同的样本编号，同一患者使用相同患者编号。再准备一份 `clinical.csv`，每位患者一行，含 `patient_id,age,stage,outcome,split`。在研究设计阶段按患者预先确定训练和留出队列。

```python
import ov_radiomics as rad

cohort = rad.Radiomics.from_images("images.csv", bin_width=25, n_jobs=2)
cohort = cohort.join("clinical.csv", on="patient_id", predictors=["age", "stage"])
print(cohort.data.shape, cohort.data.patient_id.nunique())
```

按影像编号连接时使用 `on="ID"`，右表列名不同时指定 `key="scan_id"`。按患者连接可把同一份临床资料映射到多个病灶。两侧编号集合必须一致，右表编号须唯一。额外的结局或分组列保留在数据中，只有 `predictors` 指定的新列进入候选特征。CSV 的前导零会保留。从原生特征表重新加载时须保留同名清单文件，以便核对单位、ROI 与提取协议。

## 在患者划分内训练和验证

下面使用单独的模拟表。为了演示有监督模型训练，先按预设的完整结局标准移除两条缺失结局记录。若需要自动保存排除原因，可直接运行下一节的研究报告。

```python
import ov_radiomics as rad

data = rad.datasets.binary().dropna(subset=["outcome"])
cohort = rad.Radiomics(data, features=["age", "volume", "texture", "noise", "stage"])
selector = rad.FeatureSelector(
    backend="rust", univariate=None, lasso=False, ranking="mrmr", top_k=4
)
fit = cohort.train(
    target="outcome", split="split", validation_label="val",
    categorical=["stage"], selector=selector, models=["LR", "RandomForest"],
    cv=3, inner_cv=2, random_state=42,
)
print(fit.cv_results)
print(rad.evaluate(fit, ci_method=None))
fit.save("training")
fit.models["LR"].export_inference("transfer.rad-inference")
```

`validation_label="val"` 将本研究的留出组映射到原生 `test`。更多独立队列保留各自名称。训练时逐折重拟合缺失填补、标准化、分类编码、相关性过滤和排序。多分类选择 `task="multiclass"`，回归选择 `task="regression"` 并搭配 `models=["Ridge", "RandomForest"]`。另见[三任务训练和外部验证](training.md)。

接收端执行 `rad.load_inference("transfer.rad-inference").required_features`，即可查看实际需要的原始列。只有选中哑变量的分类字段会随包保存其完整编码表。普通研究报告中的 `model.json` 只记录 Logistic 方程。

`ranking="mrmr"` 逐步选择能提供额外信息的特征，`ranking="rfe"` 反复拟合并剔除贡献小的变量。排序发生在训练折内部。配置 LASSO 时单独使用 `lasso=True` 且省略 `ranking` 和 `top_k`。独立的 `rad.rank_features(X, y, method="mrmr", top_k=4)` 仅供已完成预处理的训练矩阵使用。

## 从同一张表生成完整研究报告

```python
import ov_radiomics as rad

study = rad.Radiomics(
    rad.datasets.binary(), features=["age", "volume", "texture", "stage"]
)
result = study.compare(categorical=["stage"], center="center", method="rfe", top_k=3)
print(result.metrics[["stage", "model", "auc", "brier"]])
print(result.exclusions)
result.save("binary-study")

followup = rad.Radiomics(rad.datasets.survival(), features=["age", "score"])
survival = followup.survival(horizons=[12, 24, 36])
print(survival.model.effects)
survival.save("survival-study")
```

每个目录中都有 `index.html`。二分类与生存报告均要求每位患者一行。模型比较、校准、决策曲线、列线图和线性 SHAP 的定义见[二分类研究](study.md)。删失、风险集、时间依赖 ROC 和重载预测见[生存分析](survival.md)。使用 `rad.datasets` 的模拟队列仅用于学习和测试。

## 阅片稳定性与 LASSO

在开发集或独立的重复测量子集中，先把读者特征表的行索引设为实际测量对象编号。各表均须包含相同的编号和数值列。

```python
import pandas as pd
import ov_radiomics as rad

readers = [pd.read_csv(path, dtype={"ID": str}).set_index("ID")
           for path in ("reader1.csv", "reader2.csv")]
icc = rad.reliability.feature_icc(
    readers, kind="ICC(2,1)", confidence=0.95, threshold=0.75, criterion="ci_low"
)
stable = icc.loc[icc.selected, "feature"].tolist()
```

`ICC(2,1)` 衡量随机读者的绝对一致性，`ICC(3,1)` 衡量固定读者的一致性。完全重复的读者表只作重复输入对照，保留原估计并关闭稳定特征推荐。缺失或无法估计的区间会在表内标明。阈值和所用统计量应在分析前确定。

```python
import ov_radiomics as rad

data = rad.datasets.binary().dropna(subset=["outcome"])
train = data.loc[data.split == "train"]
x = train[["age", "volume", "texture", "noise"]]
selector = rad.FeatureSelector(backend="rust", univariate=None, cv=3)
selector.fit_path(x, train.outcome, patients=train.patient_id, alphas=[0.001, 0.01, 0.05])
print(selector.coefficients_)
print(selector.linear_score(x).head())
rad.plot_lasso_path(selector).figure.savefig("path.pdf", bbox_inches="tight")
rad.plot_lasso_cv(selector).figure.savefig("cv.pdf", bbox_inches="tight")
```

`fit_path` 使用平方损失，以患者为单位划分各折，按验证行计算均方误差，再对折求均值。并列时优先更大的惩罚强度。系数路径使用全部开发行重拟合，线性分值包含截距及超过指定系数阈值的标准化变量。二分类中该分值没有概率含义。完整预测流程的性能估计请使用上面的分折训练，避免先在全开发集筛选后再交叉验证。

## 通过 OmicVerse 访问

[适配层 #1096](https://github.com/omicverse/omicverse/pull/1096) 已合并。请在同一环境安装独立 wheel 和包含该入口的 OmicVerse。OmicVerse 2.5.0 用户可直接使用本页的 `import ov_radiomics as rad`。若 `"radiomics" in dir(ov)` 为真，可以用下列代码验证实际提取。

```python
import omicverse as ov

sample = ov.radiomics.datasets.phantom()
scan = ov.radiomics.Radiomics.from_images(sample)
print(len(scan.features))
```

需要在 AnnData 中查看数值特征时，安装 `anndata` 后可调用 `scan.to_anndata()`。观测行为样本，变量为显式数值特征，身份和临床信息随 `obs` 保存，测量协议位于 `uns["radiomics"]`。带分类预测变量时，请先选取数值特征再导出。
