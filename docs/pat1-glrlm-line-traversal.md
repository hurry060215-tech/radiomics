# PAT1 定点实验：GLRLM 按边界面扫描

2026-12-01，在 Windows x86-64 单机上，修改灰度游程矩阵（GLRLM）的扫描后，PAT1 单线程文件流程从 **173.760 ms 降至 145.012 ms**，相对同轮 PyRadiomics 3.0.1 的 225.367 ms 达到 **1.554×**。两版原生程序产生相同的 66 项有序 float64 输出，真实 CT 冻结子块的全部 **28 个原始计数矩阵**通过独立数值对照。[56 个进程的观测与构建身份](../benchmarks/results/pat1-glrlm-101dfdf/measurements.json)

## 测量的源码

| 角色 | 源码提交 | release wheel SHA-256 |
|---|---|---|
| 基线 | `db1d48b2f51d78ff3a4dd42d28674f94443e5348` | `4b6ac92393afc42e7b6c806a7a1bc3539dec1f1ab25e65106548bd5af5fc4daa` |
| 实验候选 | `101dfdfd3adbd3bccbc01bec0a97060420b304d6` | `0475e5771d2f5f592b7e39fda7e1668ab8a2639c3706f8e8a92f60c18f5eba75` |

56 项定点观测绑定到实验提交 `101dfdf`。其 Git tree 为 `96328750260f3a6de9307614067809b1c6cd84a7`，Rust 核心实现 SHA-256 为 `58dc660ee4887f8fa3cc33b0c83a7c247bb9529cc3ed867f3c40c26b95799d76`。主线集成提交 `e058439d4f5ff8fe5bbdd37c544af14d39273f81` 包含相同的 `crates/radiomics-core/src/features.rs`（Git blob `38adab01313c0e46699c86077a01b583593df89d`）。基线与主线集成提交各自保留了独立的 60 配置、854 次完整网格观测。下文 56 次定点数字均来自实验 wheel。[基线完整网格](radiomics-benchmark-db1d48b2.md) · [集成提交完整网格](radiomics-benchmark-e058439d.md)

## 怎样确定要优化 GLRLM

使用基线 wheel，对已经准备好的 PAT1 样本逐一启用或移除特征族。样本尺寸为 100 × 99 × 26，包含 125,256 个 ROI 体素。每个新进程先构建一次样本，在计时区外完成每种模式的一次预热，随后每种模式实测一次公开 `ImageSample.extract(..., threads=1).features`。七个新进程轮换模式顺序，奇偶轮次交替倒序。每种子集得到的特征值与该进程完整结果的相应字段逐位核对。

| 特征族设置 | 七个进程的中位耗时 |
|---|---:|
| 全部 | 104.384 ms |
| 全部去掉 GLRLM | 53.801 ms |
| 仅 GLRLM | 56.553 ms |
| 全部去掉 GLCM | 95.378 ms |
| 全部去掉 GLSZM | 81.023 ms |
| 全部去掉 GLDM 和 NGTDM | 92.384 ms |

逐进程配对后，移除 GLRLM 的时间差中位数为 50.544 ms，占完整提取中位时间的 48.4%。预先设定的继续条件为至少 3 ms 且至少 3%。各次调用都承担共同的准备与汇总代价，因此这些差值只描述本次移除特征族的边际影响。[诊断工作者](../benchmarks/results/pat1-glrlm-101dfdf/ablate.py)

## 矩阵与结果如何核查

旧实现为每个方向遍历全图来判断一条线的起点，随后在逐体素推进时重新求坐标。新实现仅访问该方向的入射边界面，将共边与角点分配到第一个入射面。每条线只计算一次可走步数，再按固定线性步长读值。ROI 空洞会截断游程，同一直线上被空洞隔开的两个前景体素依然计入方向有效性。

- 独立单元测试从每个前景体素判断同灰度游程是否起始，核对所有方向的位移、行轴、列轴及原始计数。它覆盖真正的二维、三维、单例轴、单体素前景、空洞和非连续灰度。[原始矩阵回归](../crates/radiomics-core/src/features.rs)
- 对真实 PAT1 使用冻结协议指定的固定子块。完整及裁剪图像/掩膜缓冲区与离散灰度摘要匹配。13 个 GLCM、13 个 GLRLM、1 个 GLSZM 和 1 个 GLDM 的原始计数与 PyRadiomics 冻结参考一致，另核对了 8 行 NGTDM。原始计数验证的空间范围是该固定子块。定点耗时使用上文的完整 ROI 工作负载。[验收程序](../tests/public_ct_native_runner.py) · [冻结参考](../golden/public_ct_v1/README.md)
- 候选 wheel 的 Python 套件通过 383 项；核心及 CLI 的 Rust 测试通过 168 项，其中核心库单元测试 104 项。定点运行器也对每个计时结果执行原有参考容差检查。基线、候选单线程和候选八线程的有序 66 项均得到 SHA-256 `7257d6428b77714cf3986f445cc336560d9bffda4f34c329ce53f7dc71715ae1`。

## 同轮性能比较

使用 Intel Core Ultra 9 285K、Windows build 22631、Rust 1.100.0、Python 3.9.21 和 maturin 1.16.0。每个阶段对四个引擎配置各运行七个新进程，每进程预热一次、计时一次，轮换引擎顺序。L2 包括从预载数组构建对象和提取；L3 从 NIfTI 文件入口计时。RSS 为进程生命周期峰值的中位数。下表耗时为中位数，括号内为中位绝对偏差（MAD）。完整的最小值、最大值和逐项峰值 RSS 见观测文件。

| 阶段 | PyRadiomics 参考 ms | 原生基线 1 线程 ms | 原生候选 1 线程 ms | 原生候选 8 线程 ms | 参考 / 候选 1 线程 | 峰值 RSS MiB：参考 / 基线 1 / 候选 1 / 候选 8 |
|---|---:|---:|---:|---:|---:|---|
| L2 | 163.817 (0.858) | 106.516 (0.181) | 78.626 (0.832) | 40.550 (0.602) | **2.083×** | 138.957 / 82.945 / 83.047 / 83.777 |
| L3 | 225.367 (1.038) | 173.760 (0.510) | 145.012 (0.465) | 106.980 (0.662) | **1.554×** | 142.973 / 117.504 / 117.512 / 118.012 |

合入条件为单线程 L3 相对基线至少缩短 5%，L2 与内存无实质退化，并通过数值门槛。实测单线程 L3 缩短 16.54%，L2 缩短 26.18%。候选单线程的 RSS 中位数相对原生基线增加约 0.008 MiB（L3）及 0.102 MiB（L2）。跨机器、其他数据和完整吞吐网格需按各自提交验证。

## 复现

1. 使用仓库的固定输入与参考环境，按[公开 CT 协议](../golden/public_ct_v1/README.md)准备外部 PAT1 目录，遵守数据许可。基线与候选各用独立、干净工作树，以 `python tools/build_native_snapshot.py --output <外部构建目录>` 构建并保存 wheel、CLI 与构建清单。若只有主线历史，可在基线工作树中用 `git restore --source=e058439d4f5ff8fe5bbdd37c544af14d39273f81 --staged --worktree -- crates/radiomics-core/src/features.rs` 恢复实验文件。用 `git write-tree` 核对上文的实验 tree，再作本地提交构建。重新生成的提交标识与二进制摘要应单独记录。
2. 在装有基线 wheel 的解释器中，每次启动一个新进程运行 `benchmarks/results/pat1-glrlm-101dfdf/ablate.py --fixtures <已准备的PAT1目录> --repetition <1至7> --output <新的JSON路径>`。各族实际顺序和每次原始毫秒数均已归档。
3. 在候选工作树运行 `cargo test -p ov-radiomics-core glrlm_raw_counts_match_voxel_run_starts --locked`，再运行 `cargo build --release --locked -p ov-radiomics-core --example public_ct_probe`。使用相同目标和 release 配置构建 wheel、CLI 和 probe。先用 probe 程序保存真实矩阵 JSON，再在已安装候选 wheel 的原生验收环境运行比较：

   ```sh
   <public_ct_probe可执行文件> <PAT1源文件目录>/image.nii.gz <PAT1源文件目录>/mask.nii.gz golden/public_ct_v1/protocol.json <新的外部probe.json> <构建清单中的core_implementation_sha256>
   python tests/public_ct_native_runner.py --data-dir <PAT1源文件目录> --cli <候选CLI> --build-manifest <候选build-manifest.json> --probe <外部probe.json> --output <新的外部验收目录>
   ```

4. 用原有定点运行器复跑两个阶段。选定的外部输入目录应含 `values.npy`、`mask.npy`、原始 NIfTI 和绑定的参考文件，两个解释器分别满足固定参考环境与原生运行环境：

   ```sh
   python tools/benchmark_pat1_candidate.py --fixtures <PAT1准备目录> --baseline-wheel <基线wheel> --candidate-wheel <候选wheel> --reference-python <参考解释器> --native-python <原生解释器> --output <新的外部定点目录> --acknowledge-license
   ```
