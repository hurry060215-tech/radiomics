# 最终冻结性能复测 · e058439d

2026 年 12 月 1 日，将准备数组边界、NIfTI 批量读取和 GLRLM 方向游程计数优化合并后，从干净提交 `e058439d4f5ff8fe5bbdd37c544af14d39273f81` 构建原生 wheel 与 CLI，使用新的隔离 Python 环境独立复跑原 Benchmark v2。数据、计划及维度补充、双后端执行顺序与容差沿用冻结定义。

**60 个配置全部完成，854 条观测全部通过运行与适用数值核对。** 35 个 L1 族级、6 个 L2 完整数组、7 个 L3 文件工作流和 12 个 L4 批量配置各运行七对参考/原生观测，共 840 条；另测七次缓存填充和七次命中。60 个配置的峰值 RSS 工程线和 6 个 L2 耗时工程线均通过，单进程最高观测峰值 152.25 MiB。

## 真实 CT 与正式目标

正式网格中，**设定 1.5× 速度目标的 10 个配置全部达到目标。** PAT1 两行均使用单个公开 CT、相同 ROI 与固定 66 列；L2 从准备好的数组起算，L3 包含源 NIfTI 读取、裁剪、特征及完整导出。表中 RSS 为每个工作进程峰值的中位数。

| 入口 | 参考耗时 | 最终原生耗时 | 最终参考 / 原生 | 参考 / 原生 RSS | 前一完整轮 db1d48b2 的速度比 |
|---|---:|---:|---:|---:|---:|
| L2 | 156.470 ms | 78.570 ms | 1.991× | 143.86 / 87.16 MiB | 1.478× |
| L3 | 222.819 ms | 142.568 ms | 1.563× | 147.24 / 121.27 MiB | 1.290× |

两轮均使用 Windows Intel Core Ultra 9 285K（24 个逻辑 CPU）、Python 3.9.21、PyRadiomics 3.0.1、NumPy 1.23.0、pandas 1.3.5 和 SimpleITK 2.4.1，各轮都有自己的参考计时。PAT1 的单例数值兼容和同机速度不能证明其他适应证、临床队列或机器上的效果。[上一轮完整记录](radiomics-benchmark-db1d48b2.md) · [原历史快照](radiomics-benchmark-v2-results.md)

## 可下载与复查的证据

- [60 个配置与适用阈值](../benchmarks/results/radiomics-native-e058439d/cases.csv)含逐配置双后端中位耗时、四分位距、经验 p95、ROI 吞吐和峰值内存。
- [854 条逐观测记录](../benchmarks/results/radiomics-native-e058439d/observations.jsonl.gz)含配对编号、执行顺序、后端、耗时、峰值 RSS、数值核对状态、输入与输出摘要，以及适用的缓存计数。
- [构建与校验清单](../benchmarks/results/radiomics-native-e058439d/receipt.json)绑定源码、构建、固定协议、公开文件以及机器私有原报告和日志的 SHA256。重新按逐次耗时计算的中位数和速度比已与官方报告逐一核对。

完整重跑采用仓库[正式基准运行器与既定协议](benchmark-radiomics-runner.md)，另建输入缓存、环境和输出目录。外部原始文件及许可证见 [PAT1 数据来源](../golden/public_ct_v1/LICENSE_NOTICE.md)；逐观测公开文件仅承载软件性能与数值核对摘要。
