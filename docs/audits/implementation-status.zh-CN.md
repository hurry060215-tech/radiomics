# 原始审核计划的实施核对

基线为 [2026-11-30 审核与计划](2026-11-30/review-and-roadmap.zh-CN.md)。下表给出五个阶段的验收证据和复核入口。对某个发布批次，应以其提交和独立构建记录为准。

| 原计划 | 已落地的检查或交付 | 复核方式 |
|---|---|---|
| 五项正确性修复 | 标签冲突与背景标签、NIfTI 斜轴、患者分折、病理患者评分和外部预测身份均有回归。旧预测与旧模型受影响的条件已写入迁移说明。 | [影像回归](../../tests/test_native_extraction.py)、[患者级评分回归](../../tests/test_native_learning_api.py)、[旧研究迁移](../user-guide/training.md) |
| 普通用户入口 | 中英文首例、从仓库外运行的脚本、患者和 NIfTI 搜索、10 篇教程数据边界、模型共享字段均有说明。公开图集随仓库提供已获授权的图版。 | [线上安装](https://hurry060215-tech.github.io/radiomics/latest/installation.html)、[实际公共图集](https://hurry060215-tech.github.io/radiomics/latest/research-atlas.zh-CN.html)、[安全与模型内容](../../SECURITY.md) |
| 候选可复现 | 从常规验收取 Linux、Windows 各一份 abi3 wheel，验证它们的原始摘要，再让相同文件各跑四种 Python。用归档自带的源码和测试验收 sdist。两平台的 CLI 单独核对数字体模。 | [已验收的算法候选](https://github.com/hurry060215-tech/radiomics/actions/runs/46677065562)；复核其他批次时打开[候选工作流](https://github.com/hurry060215-tech/radiomics/actions/workflows/release.yml)，选择目标提交和成功的 artifacts 运行。在下载包中核对 SOURCE_REVISION 和五份文件的 SHA256SUMS。[下载说明](../release.md) |
| 性能 | 以单线程作为相同资源的主对照，八线程单列。用冻结参考校验输出数值，分别记录预载数组和原始 NIfTI 两条入口的时间与进程峰值内存。 | [最终正式复测](../radiomics-benchmark-e058439d.md)、[第一轮正式复测](../radiomics-benchmark-db1d48b2.md)、[预载数组定点复测](../array-construction-performance.md)、[基准协议](../benchmark-radiomics-runner.md)、[原始正式结果](../radiomics-benchmark-v2-results.md)。不同提交的性能结果须保留各自的源码和二进制摘要。 |
| 真实队列 | 已在有本地访问权限的队列中执行影像到真实结局的单中心回顾性时间留出。按原始病例键连接，区分缺失与实录结局；预设时间界点，保留结局成熟隔离期，先锁定模型和无标签预测，再评价。 | 本地交付包括匿名汇总病例流、时间方案、拟合和预测摘要、区分度区间、固定阈值混淆矩阵、校准及独立重算。机构资料与个体预测留在受控位置；跨中心验证仍需另一个具备可关联影像和结局的独立来源。 |

在同一冻结协议上，第一轮正式测试的两项 PAT1 单线程速度线未达标。优化灰度游程矩阵遍历后，第二轮 60 个配置、854 次观测全部完成。PAT1 的数组提取为 1.991×，原始 NIfTI 到导出为 1.563×，均超过原定的 1.5×；全部适用数值比较及既定内存门槛通过，测速范围为本次已声明机器与工作量。

候选验收与注册表上传是两个操作。本轮仅准备并验证候选制品，版本保留 0.1.0。
