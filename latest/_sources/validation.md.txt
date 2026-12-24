# 验证与适用范围

## 正确性与性能

采用按模块选择后端的策略，一致性优先，速度、峰值内存和数值误差单独核对。
原生 Mean 使用 Neumaier 补偿求和。高动态范围反例中，原生结果为 0.5，冻结
PyRadiomics 结果为 0.0。参见[标量精度审计](reference/scalar-accuracy-audit.md)。

最终冻结网格共有 60 个配置和 854 次观测，10 个速度目标全部达标。在固定的
公开 PAT1 CT 和 Windows x86-64 主机上，原生单线程的预载数组及 NIfTI 至导出
速度分别为 PyRadiomics 3.0.1 的 **1.991× / 1.563×**。
[最终报告](reference/radiomics-benchmark-e058439d.md) ·
[历史结果 0.400× / 1.225×](reference/radiomics-benchmark-v2-results.md)。

发布硬门槛覆盖适用的正确性、数值稳定性、患者泄漏控制、保存加载和独立部署。性能目标单独报告；正确但较慢的实现必须披露并优化。

Radiomics、Machine Learning & Statistics、Pathology 使用三个独立套件，不能汇总成一个加速比。

## 双轨验证

Python 兼容轨道固定公开 PyRadiomics 3.0.1。IBSI 轨道使用独立参考值和明确配置。当前 digital phantom 范围包含 55 项一阶/纹理特征，其中 54 项声明符合 IBSI；原始峰度保留已知定义差异。该结论不能推广到所有 2D、CT 重采样或预处理配置。

## 研究流程实测

[16 套研究课题](recipes/index.md)使用固定模拟输入。文档构建为每本 Notebook 启动独立内核，校验运行版本、输出文件、图像及逐例预测。要自行复核，请在已安装本仓库 wheel、`nbformat`、`nbclient`、`ipykernel` 的环境运行 `python tools/run_recipes.py --output recipe-check`。根目录下的 `receipt.json` 记录各课题状态与输出摘要。

以下为开发阶段的独立数值核对与本地工程复测。原始影像不随仓库分发。不同列使用不同定义和尺度，最大绝对误差应结合测试条件阅读。

| 项目 | 输入与参考 | 观察结果 |
|---|---|---|
| 2D 与 2.5D | 237 条本地 CT 记录，PyRadiomics 3.0.1，固定箱宽 25，选取最大轴位切片或在体积中限制为平面内方向 | 2D 通过 24,174/24,174，2.5D 通过 22,041/22,041。绝对容差 1e-10，相对容差 1e-8 |
| 局部体素图 | 三条 CT 的二维与三维邻域，半径 1 和 2，Rust CPU 对照 RTX 5060 Ti 上的 PyTorch CUDA | 83,776 个数值，最大绝对差 9.10e-12 |
| 生境 | 188 条记录拟合共享分区，另 49 条留出 | 237/237 例前景与原掩膜一致。15、180、42 例分别出现一个、两个和三个生境 |
| 生存指标 | 60 组模拟随访与 scikit-survival 0.25.0 的历史对照 | 原结果使用右连续删失权重。本版事件先于同一时点删失，采用事件发生前的权重。并列随访的独立对照先按该顺序展开时点，详见[生存分析](reference/user-guide/survival.md) |
| ComBat | 8 个种子、3 种方法及有无参考中心，对照 neuroCombat | 48 种配置的最大绝对差为 6.76e-6 |

CT 测量以影像仿射确定公共网格。掩膜头舍入修正上限为 0.001 mm，核对标签未改变。此次测试的统计单位是影像记录，患者独立性和医院独立性未经核实。生境测试只验证前景覆盖。此处数据无法证明患者预后性能、临床有效性或病理意义。

## 研究边界

在[基础教程](tutorials/index.md)中，01–06使用合成数据；07为一例真实公开CT且没有训练结局；08为真实UCI既有细胞核测量及B/M标签，source记录组不证明患者独立，固定留出不构成外部临床验证。所有模型分数均需按各自数据与划分解释。病理实例计数限定patch层级，重叠patch不直接累加全切片细胞数；患者概率不广播为局部tile预测。

## 原始报告

{download}`Benchmark v2 规范 <../docs/benchmark-v2.md>`

{download}`独立验收报告 <../docs/acceptance-v2-report.md>`

{download}`功能范围说明 <../docs/scope.md>`
