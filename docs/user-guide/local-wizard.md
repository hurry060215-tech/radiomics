# 本地中文研究向导

从完整仓库或解压后的 sdist 运行 `python examples/wizard/app.py`。源码方式可在项目根目录安装 `python -m pip install ".[desktop,dicom,filters]"`，Python 需支持 Tk。Windows 双击根目录的 `Radiomics.cmd`，启动器优先使用同目录的 `.venv`。[安装与首次运行](../../website/installation.md)

## 离线安装 Windows 套件

从[候选构建](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml)下载与本机 CPython 次版本相符的桌面套件。先运行 `python --version`，再核对制品名称和 `kit.json` 的 `python` 字段。3.11 套件沿用 `radiomics-wizard-windows-x86_64`，其他版本看名称中的 Python 标记。

1. 使用 Windows x64 标准 CPython 3.9 至 3.14，安装时选择 Tk 和 pip。自由线程构建、32 位和 ARM64 Python 暂未覆盖。
2. 核对下载来源和制品摘要，完整解压到可写的新目录。不要复制其他电脑创建的 `.wizard-env`。
3. 双击 `Radiomics.cmd`。启动器验证主 wheel、依赖清单和所有依赖 wheel 的 SHA-256，首次从本地文件创建专属运行环境。安装过程关闭包索引、网络解析和传递依赖搜索，后续启动复用已验证环境。
4. 在“我的研究”运行一个模拟研究。也可在解压目录下先做下列检查。验证命令只读取文件，不创建环境。

```powershell
python examples/wizard/bootstrap.py --verify-only
python examples/wizard/bootstrap.py --demo-output results/offline-demo
```

若校验失败或解释器版本不匹配，请重新解压与本机匹配的完整套件。单个文件的校验不能代替对下载来源的确认。

### 维护者构建

`tools/build_wizard_kit.py` 只组装 `desktop`、`dicom`、`filters` 和基础依赖，包含 NIfTI、Excel、DICOM、滤波所需的二进制 wheel。无需安装 PyRadiomics 参考实现。

```powershell
python tools/build_wizard_kit.py --wheel <Windows候选wheel> --python 3.11 --output desktop-kit
python tools/build_wizard_kit.py --wheel <Windows候选wheel> --python 3.11 --wheelhouse verified-wheels --output offline-kit
```

第一条在联网的构建机按仓库的 `examples/wizard/wheelhouse-lock.json` 下载依赖，第二条只接受本地目录中同名同摘要的文件。`--python` 默认匹配运行构建脚本的解释器。依赖维护者可用 Python 3.11 及以上版本、`packaging` 和 `uv` 运行 `python tools/lock_wizard_wheels.py --output review.json`，逐版本审阅文件名和摘要后再更新锁文件。每个版本要用断开包索引的全新环境通过实例复验。

## 运行示例

在「我的研究」直接运行模拟数据，也可以先点「新建项目」。一个项目目录包含 `radiomics-project.json` 及多个独立任务。重启后用「打开项目」恢复历史记录。单次分析目录可在「研究成果」中单独打开。

| 示例 | 生成的结果 |
|---|---|
| 影像与临床联合建模 | 64 对模拟影像与 ROI、107 项 Original 特征、影像和临床模型及折外概率融合报告 |
| 多中心二分类 | 312 条模拟记录的病例流、基线表、模型比较、校准、临床效用及解释 |
| 随访与生存分析 | 240 条模拟记录的 KM 曲线、Cox 风险比、C 指数及时间依赖 ROC |

点「查看本次结果」打开结果目录中的索引。任务运行时可点「取消任务」。关闭窗口时也可确认取消，程序会先结束当前分析进程、保存日志并记录「已取消」。中止后的文件可能不完整，后续步骤不会继续。请在新目录重试。影像示例也可在终端运行。

```sh
python examples/wizard/app.py --demo-output results/first-demo
```

## 使用自己的资料

- **数据管理**。在「表格与随访」读取 CSV 或 Excel，核对编号并按需连接临床和随访表。一对一匹配失败会生成未匹配清单。DICOM 入口支持[经典 CT/MR 和单序列 RTSTRUCT](dicom-rtstruct.md)。
- **影像分析**。选择配对文件夹或清单，检查 ROI、物理间距与灰度分箱，再选择[特征方案](filters.md)。支持瘤内、瘤周和严格配对的[多期变化](imaging-workflows.md)。仅在确认头文件舍入的情况下设置正容差。
- **统计与建模**。加载 UTF-8 CSV 并确认患者、结局和分组列，选择变量后运行[二分类](study.md)或[生存分析](survival.md)。ICC 页面可用两份读者表或相同影像上的两份勾画。
- **模型验证**。导出支持的 `.rad` 模型为推理包，另行保管预测锁 SHA-256。取得结局后使用原预测、独立保存的摘要和标签表运行[外院评价](training.md)。
- **研究成果**。选择一次任务查看各步记录数、排除原因、命令参数、日志及 Python 复现代码。可把转换清单送到提取页，或把已核对的表格送到建模页。项目中的每次运行保存为项目下的新目录。

## 复现分析

`results.html` 链接图表、结果表、模型及运行记录。`workflow.json` 保留命令参数、相对位置与外部文件槽位。`run.log` 保存命令输出。`receipt.json` 记录各步骤退出码和病例流。请先检查来源和命令，只执行可信研究产生的复现代码。

在仓库或桌面套件根目录，用原 Python 环境指定新的结果目录。若工作流含外部输入 `{input:1}`、`{input:2}` 等，按编号顺序重复传入 `--input`。从其他目录调用时可用 `--repo` 指定源码或桌面套件根目录。

```sh
python results/first-demo/replay.py results/repeated-demo
python results/my-study/replay.py results/new-study --input data/patients.csv
```

`{project}` 指原任务的上级目录，`{output}` 指新的结果目录。重放只替换记录为路径的位置一次，路径或标签本身包含的花括号保持原值。

真实资料的结果目录可以包含个体预测、训练模型及本机路径，适合由研究组在本地管理。
