# 安装

发行包名为 **`ov-radiomics`**，导入名为 **`ov_radiomics`**。当前候选为 0.1.1。候选制品独立于 PyPI 和 crates.io 正式发布。

使用 OmicVerse 时，先看[两个入口的版本与环境检查](guide/ecosystem.md)。独立包可以单独运行。要区分共享同一版本号的不同构建，请核对 `SOURCE_REVISION`、`SHA256SUMS` 和 `rad.backend_info()`。

## 检查当前环境

```bash
ov-radiomics doctor
ov-radiomics doctor --require-ov --json
ov-radiomics doctor --demo ct-check
```

默认检查不会安装依赖或读取个人资料。它对模拟体模计算 107 列并检查课题目录，另列可选模块的发现状态。`--gpu` 才会调用 PyTorch 检查 CUDA。`--demo` 在新目录完成模拟二分类研究和模型重放。退出码 1 表示独立分析不可用，2 表示所要求的 OV 入口不可用，3 表示演练失败。可选依赖的模块检测不等于算法已运行。

## 选择安装方式

| 情况 | 安装方式 | 是否需要 Rust |
|---|---|---|
| 已下载对应平台的 wheel | `python -m pip install /path/to/ov_radiomics-....whl` | 否 |
| 从 GitHub 源码安装 | 下文源码步骤 | 是，1.85 或更新版本，并有链接器 |
| 只运行独立 CLI | 下载 `native-cli-ubuntu-latest` 或 `native-cli-windows-latest` 产物 | 否，也不需要 Python |

预编译产物在[成功的 Actions 工作流](https://github.com/hurry060215-tech/radiomics/actions/workflows/tests.yml)底部的 Artifacts；下载需要登录 GitHub。wheel 的平台标签必须匹配自己的平台。Windows 的 `.exe` 不能直接在 Linux 使用；Linux CLI 解压后先运行 `chmod +x radiomics`。每份候选需查看对应的安装验证。当前矩阵包括 Windows x86-64、Linux x86-64 与 ARM64，以及 macOS Intel 与 Apple Silicon，分别在标准 CPython 3.9 至 3.14 验收。Python 3.9 仅作旧环境兼容。

## 下载已验收的候选包

在[候选工作流](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml)中选择成功的 `artifacts` 运行，登录 GitHub 后下载 `accepted-distributions`。解压后先查看 `SOURCE_REVISION`，再将所用文件的 SHA-256 与 `SHA256SUMS` 对照。各平台 wheel 和同提交 sdist 在 `dist/`，独立程序在 `cli/windows-x86_64/` 或 `cli/linux-x86_64/`。安装当前平台的一个 wheel 即可。

基础安装可直接运行 `ov-radiomics study --demo --output demo-study` 与 `ov-radiomics survival --demo --output demo-survival`。使用小波、LoG 或 LBP 时，在 wheel 路径后添加 `[filters]`，例如 `python -m pip install "路径/实际文件名.whl[filters]"`。源码对应命令是 `python -m pip install ".[filters]"`。另有 `[dicom]` 用于 DICOM 与 RTSTRUCT，`[desktop]` 用于向导的 Excel 导入。

Windows 内网用户可下载按 Python 小版本命名的离线向导包。3.11 保留 `radiomics-wizard-windows-x86_64`，其余版本增加 `-py3.9` 等后缀。解压后运行 `python examples/wizard/bootstrap.py --verify-only` 验证清单，再打开 `Radiomics.cmd`。详见[离线向导](reference/user-guide/local-wizard.md)。

## 按研究选择扩展

先运行 `ov-radiomics recipe` 查看[16 套课题](recipes/index.md)。它们的默认演练可用基础 wheel 完成。`ov-radiomics validate --help` 列出外院预测和评价命令。

| 用途 | 在 wheel 文件名之后添加 |
|---|---|
| 稠密队列 H5AD、公开脑肿瘤 MRI | 分别选择 `[anndata]`、`[public-mri]` |
| NRRD、MHA/MHD、N4、刚性或形变配准 | `[registration]` |
| DICOM、RTSTRUCT 与 SEG | `[dicom]` |
| GMM、SLIC、生境 NIfTI 导出 | `[habitat]` |
| 生存森林和梯度提升 | `[survival-ml]` |
| 额外学习器、提升树、SMOTE、Optuna | 按需选择 `[ml,boost,smote,optimize]` |
| TreeSHAP、UMAP、Word 和 Excel 结果 | 按需选择 `[explain,embedding,report]` |

各扩展依赖对 Python 版本的支持范围可能不同。在运行环境中用 `rad.ml.models("binary")` 查看学习器状态。CUDA 体素图依赖本机可用的 PyTorch CUDA 构建，详见[体素图指南](reference/user-guide/voxel.md)。

## 从源码安装

准备 Python3.9或更新版本、Rust1.85或更新版本。Windows 需要 Visual Studio Build Tools 的 C++ 构建工具和 Windows SDK；Linux 需要系统 C/C++ 链接工具。先检查 `rustc --version` 和 `cargo --version`。

```bash
git clone https://github.com/hurry060215-tech/radiomics.git
cd radiomics
python -m venv .venv
```

Windows PowerShell 激活：

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux shell 激活：

```bash
source .venv/bin/activate
```

然后安装当前检出的源码和 Notebook 环境：

```bash
python -m pip install .
python -m pip install jupyterlab ipykernel
python -c "import ov_radiomics as rad; print(rad.__version__); print(rad.backend_info())"
```

确认 `metrics_backend` 为 `rust`。基础依赖为 NumPy、pandas、matplotlib。原生 NIfTI、特征、建模和普通病理流程不需要 sklearn、SciPy、statsmodels、PyRadiomics、SimpleITK、ov、WSIData、Torch或GPU。

### 独立数值参考环境

常规提取和二分类不需要 PyRadiomics。复核历史 Python 参考时，建议新建标准 CPython 3.10 环境。先安装其构建依赖，再使用当前环境构建锁定的参考版本。Windows 还需要适用的 C/C++ 编译工具。

```bash
python -m pip install "numpy<2" "setuptools<81" wheel SimpleITK PyWavelets pykwalify
python -m pip install --no-build-isolation "pyradiomics==3.0.1"
python -m pip install ".[reference,image,filters]"
```

同一 CPython 3.10 环境中还要使用 AnnData、SMOTE、生存森林和 TreeSHAP 时，请在源码根目录运行下面的安装命令。文件 `docs/reference-310.txt` 固定了这套组合验证所需的 scikit-learn 1.7.2 和 scikit-survival 0.25.0，避免可选模块之间的冲突。这些限制只用于联合参考环境。

```bash
python -m pip install -c docs/reference-310.txt ".[anndata,public-mri,smote,survival-ml,explain]"
```

## 冻结源码 tag 的构建前置

当前维护分支已提交 PEP 517 元数据所需的 binding README，可按上面的裸源码步骤
安装。不可变的 `v0.1.0` Git tag／GitHub 源码归档早于这项修复；构建该 tag 时，
先从其根目录运行自带的准备工具，再安装：

```bash
python tools/package_native.py --output artifacts/tag-source-assets
python -m pip install .
```

准备命令只生成该源码版本的本地打包 assets，不修改 tag 或冻结参考。
已准备好的安装 sdist 自带所需 assets；GitHub 的源码 zip／tar 归档不能当成该 sdist。
这里保留历史 tag 的真实前置条件，不改写其文档快照或声称裸 tag 已修复。

## 独立 CLI

Python wheel 不会自动安装名为 `radiomics` 的命令。下载独立 CLI 产物，或从源码构建：

```bash
cargo build --release -p ov-radiomics-cli --locked
```

Linux 程序位于 `target/release/radiomics`，Windows 位于 `target/release/radiomics.exe`。后续 `radiomics` 命令指这个独立程序，需要使用完整路径或加入自己的 PATH。

## 第一遍运行

仅安装 wheel 时，在任意目录运行{ref}`六个体素的数组提取示例 <wheel-example>`，核对均值为 2.0。

使用文件示例和 Notebook 时，先按上文下载完整仓库，再从仓库根目录运行。

```bash
python examples/native/01_extract.py --output artifacts/first-extraction
jupyter lab
```

打开 `website/tutorials/01_extract.ipynb` 按顺序运行。基础演示产生三个合成样本，每个ROI有24体素、体积576 mm³。下一步选择[公开真实CT](tutorials/07_public_ct.ipynb)或[自己的文件工作流](reference/user-guide/file-workflows.md)。

结果目录默认不能覆盖，第二遍请换目录。扩展不可用时，先检查 Jupyter 内核是不是安装 wheel 的同一个 Python，不能切换到参考后端掩盖原生安装失败。

```{toctree}
:hidden:
:maxdepth: 1

快速开始 <quickstart>
```
