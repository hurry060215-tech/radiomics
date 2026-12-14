# 本地中文研究向导

从完整仓库或解压后的 sdist 运行 `python examples/wizard/app.py`。源码方式可在项目根目录安装 `python -m pip install ".[desktop,dicom,filters]"`，Python 需支持 Tk。Windows 双击根目录的 `Radiomics.cmd`，启动器优先使用同目录的 `.venv`。[安装与首次运行](../../website/installation.md)

Windows x64 用户也可以从[候选构建](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml)下载 `radiomics-wizard-windows-x86_64`，解压后双击 `Radiomics.cmd`。电脑需要 Python 3.9–3.12 和 Tk。启动器验证随包 wheel 的 SHA-256，把依赖安装到套件的专属环境。首次安装需联网，后续分析在本机运行。

## 运行示例

在「我的研究」直接运行模拟数据，也可以先点「新建项目」。一个项目目录包含 `radiomics-project.json` 及多个独立任务。重启后用「打开项目」恢复历史记录。单次分析目录可在「研究成果」中单独打开。

| 示例 | 生成的结果 |
|---|---|
| 影像与临床联合建模 | 64 对模拟影像与 ROI、107 项 Original 特征、影像和临床模型及折外概率融合报告 |
| 多中心二分类 | 312 条模拟记录的病例流、基线表、模型比较、校准、临床效用及解释 |
| 随访与生存分析 | 240 条模拟记录的 KM 曲线、Cox 风险比、C 指数及时间依赖 ROC |

点「查看本次结果」打开结果目录中的索引。影像示例也可在终端运行：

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

`results.html` 链接图表、结果表、模型及运行记录，`workflow.json` 保存实际命令与位置参数，`run.log` 保存命令输出，`receipt.json` 记录各步骤退出码和病例流。用原 Python 环境重放到新的输出目录：

```sh
python results/first-demo/replay.py results/repeated-demo
```

真实资料的结果目录可以包含个体预测、训练模型及本机路径，适合由研究组在本地管理。
