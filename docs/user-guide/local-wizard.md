# 本地中文研究向导

在已安装本项目的 Python 环境中，从完整源码或解压的安装源码包运行：

```sh
python examples/wizard/app.py
```

Windows 也可以双击源码根目录的 `Radiomics.cmd`。启动器优先使用同目录的 `.venv`。桌面界面使用 Python 的 Tk。可以用 `python -m tkinter` 检查当前解释器能否打开窗口。[安装与首次运行](../../website/installation.md)

Windows x64 用户也可以从[候选构建](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml)下载 `radiomics-wizard-windows-x86_64`，解压后双击 `Radiomics.cmd`。电脑需要 Python 3.9–3.12 和 Tk。启动器验证随包 wheel 的 SHA-256，并将依赖安装到解压目录下的专属环境。首次安装需联网，后续分析在本机运行。

## 第一次运行

在「运行示例」选择保存位置。向导使用合成影像和 ROI，提取 107 项三维 Original 特征，然后运行影像、临床及联合模型。完成后点「查看本次结果」打开本地报告。也可以在终端执行相同演示：

```sh
python examples/wizard/app.py --demo-output results/first-demo
```

## 使用自己的资料

- **分析自己的队列**：准备配对的 NIfTI 影像、ROI 及含 ID、分组、结局和临床变量的资料表。在界面核对文件配对和标签覆盖范围，再开始计算。[输入契约](input-contracts.md)
- **分析自己的队列 → 瘤内与瘤周**：选择 cohort 文件和环的内外半径，使用毫米单位。查看配对区域特征表、失败记录和触及视野边缘的标记。[区域分析](imaging-workflows.md)
- **验证外院模型**：先对无标签资料运行预测，将预测锁 SHA-256 独立保存。取得结局后使用原预测、独立保存的摘要和标签表运行评价。[跨医院操作](training.md)

每次分析使用新的结果目录。顶层 `results.html` 链接图表、结果表、模型及运行记录；`workflow.json` 保存实际命令与位置参数，`run.log` 保存命令输出，`receipt.json` 记录各步骤退出码。用原 Python 环境重放到另一个新目录：

```sh
python results/first-demo/replay.py results/repeated-demo
```

真实资料的结果目录可以包含个体预测、训练模型及本机路径，适合由研究组在本地管理。
