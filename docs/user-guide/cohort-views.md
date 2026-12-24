# 研究对象、H5AD 与可重载的研究目录

用 `import ov_radiomics as rad` 即可开始。已安装 OV 适配层时，`ov.radiomics.Radiomics` 复用独立包中的类。两种方式都以样本和患者为主键，原始影像由输入清单引用，队列对象保存测量值。

## 读取、建模、保存、重载

```python
import ov_radiomics as rad

rdata = rad.read(
    rad.datasets.binary().dropna(subset=["outcome"]),
    features=["volume", "texture", "age"],
)
print(rdata.obs[["patient_id", "split"]].head())
print(rdata.var)
rdata.add_layer("raw", rdata.X)
study = rdata.compare(folds=3)
comparison = rad.tl.compare(rdata, models=["LR", "RandomForest"], cv=3)
print(study.metrics)
print(comparison.metrics)
rdata.save("binary-cohort")
restored = rad.read("binary-cohort")
print(restored.history)
print(restored.models.keys())
```

`rad.read` 接收显式指定预测列的 DataFrame 或 CSV、附有原生清单的特征表、已保存的研究目录以及 H5AD。普通表不会自动把其他数值列当成预测变量。图像队列也可用 `rad.Radiomics.from_images` 或 `rad.settings.Settings(seed=42, cv=3, bin_count=16).from_images(samples)`。Settings 只影响本次显式调用。

| 入口 | 作用 |
|---|---|
| `X`、`obs`、`var` | 预测变量矩阵、按样本编号索引的元数据、按特征名索引的测量定义 |
| `uns`、`history` | 角色、测量协议、模拟标记、主要步骤与参数 |
| `layers`、`obsm` | 与测量同形的数值层，以及与样本对齐的坐标 |
| `models` | 本次队列上已经拟合的分析，如 `study`、`compare`、`train` 与 `cox`。重复拟合保留编号后缀 |

读取视图不会改动原始特征。`add_layer` 和 `add_embedding` 接受用样本 ID 作索引的 DataFrame 或已按行对齐的二维数组。前者检查键并自动重排。添加层不会自动替换 `X`，也不会把降维坐标用作预测变量。先确定预测列和临床连接，再添加特征层。

## 固定分析设计

`cv` 和 `folds` 都只表示折数，同时指定时必须一致。使用 `workflow="study"` 明确选择含临床统计的二分类分析。指定模型、任务或调参等高级参数表示请求估计器对比，可直接用 `workflow="ml"` 或 `rad.tl.compare`。原来用单独的 `cv` 触发多模型入口的代码，应显式选择 `workflow="ml"`。同一队列中的患者始终按既有训练和验证角色分开。

```python
fit = restored.models["study"]
new_rows = restored.data.query("split == 'val'").drop(columns=["outcome", "split"])
print(fit.predict(new_rows).head())
rad.pl.roc(fit).figure.savefig("study-roc.pdf", bbox_inches="tight")
rad.pl.confusion_matrix(fit, model="Logistic").figure.savefig("matrix.pdf")
```

为每次保存选择新目录。`cohort.json` 记录组件 SHA-256，`rad.read(path, expected_sha256=...)` 接受独立保留的清单摘要。加载第三方 Joblib 模型要求明确指定 `trusted=True`，只对来源可信且已独立核对的目录使用。完整目录包含患者、分组和预测，跨院交换请使用审核过的推理包。

## AnnData 双向转换

```python
scan = rad.Radiomics.from_images(rad.datasets.phantom())
view = scan.to_anndata()
view.write_h5ad("phantom.h5ad")
copy = rad.read("phantom.h5ad")
assert copy.input_protocol == scan.input_protocol
subset = rad.Radiomics.from_anndata(view[:, :10].copy())
print(subset.X.shape, subset.var[["family", "unit"]])
```

`anndata` 是可选依赖。每行是影像样本，每列是一个已命名的数值测量。输入须为内存中的稠密数值矩阵。分类临床字段放在 `obs`。读取时核对样本、变量名及测量协议，切片后按实际列取回元数据。`uns["radiomics"]` 保留明确角色和历史，`uns["_ov_provenance"]` 可供 OV 报告读取。H5AD 仅保存模型名称和操作信息，要复用可预测的模型请使用队列目录。原来的 `rad.interop.from_anndata` 仍用于病理图块。

## 打开已经完成的课题

```python
run = rad.recipes.run(1, "study-01")
opened = rad.recipes.load("study-01")
print(opened.predictions.head())
print(opened.models)
rad.pl.pr(opened).figure.savefig("pr.pdf")
rad.pl.calibration(opened).figure.savefig("calibration.pdf")
rad.pl.dca(opened).figure.savefig("dca.pdf")
opened.save("study-01-copy")
```

新保存的课题目录有 `research.json` 和完整的预测表。打开时验证组件摘要，可传入外部保管的 `expected_sha256`。`opened.figures` 指向归档 PNG 文件，原 PDF 和 SVG 也保留在目录中。重新绘图使用保存的预测，不会重新训练。多分类使用 `rad.pl.roc(opened, target_class="0")` 并指定实际类别，连续型结局使用 `rad.pl.residuals(opened)`。生存结果可用 `rad.pl.survival(opened, feature_set="image", split="val")`。旧课题目录仍可用 `rad.recipes.predict` 预测，完整重载需要新版保存的清单。
