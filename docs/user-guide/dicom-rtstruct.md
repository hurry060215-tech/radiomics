# 从 CT/MR DICOM 与 RTSTRUCT 或 SEG 生成研究输入

如果已有 OmicVerse 读取的 `DicomSeries`，可以用[序列交接示例](physical-imaging.md)直接传入 NIfTI 掩膜、RTSTRUCT 或 SEG，查看切片和坐标核查记录。

通过可选 Python 适配器把一个常规单帧 CT 或 MR 序列及明确选中的一个 ROI 转为同网格的 NIfTI 文件。该入口用于研究数据准备。先核对序列、勾画和导出叠加图，再将结果送入影像特征提取。

在源码根目录运行 `python -m pip install ".[dicom]"`，或用 `python -m pip install "./已下载的完整文件名.whl[dicom]"` 安装匹配平台的 wheel。可选依赖为 pydicom 和 nibabel。下列命令可从任意目录调用。

```sh
python -m ov_radiomics.dicom --series-dir images --rtstruct contours.dcm --roi-number 1 --sample-id S001 --patient-id P001 --output converted
```

可用 `--roi-name "GTV"` 代替编号；名称必须精确且唯一。序列目录可递归包含多个子目录，若 RTSTRUCT 声明并匹配多个序列，需提供 `--series-uid`。请使用研究自身的样本与患者编码。同一患者的多个病灶可有不同样本编码。使用新的输出目录。Python 入口为 `from ov_radiomics.dicom import convert_rtstruct`，参数与命令行对应。

| 输出 | 核对事项 |
|---|---|
| `image.nii.gz` | 逐片应用原始像素的线性 slope/intercept，保留真实强度，使用 float64。MONOCHROME1 只在预览时反转灰阶，NIfTI 保留来源数值。 |
| `mask.nii.gz` | uint8 标签 1 对应选中 ROI。仅在有轮廓的切面栅格化，未画切面保持空白。 |
| `cohort.csv` | 含明确的样本、患者、模态、ROI 标签，以及相对于清单的图像与 mask 路径。可直接交给 `examples/real/nifti_extract.py --cohort converted/cohort.csv` 并明确提供离散化参数和输出路径。 |
| `overlay.png`、`qc.json` | 预览 ROI 面积最大的源索引切面。QC 保存矩阵尺寸、毫米间距、RAS affine、轮廓数、体素数、切面偏差以及输入摘要。叠加图由该输入影像生成，应与影像同样受控保存。 |

## 导入同网格 DICOM SEG

```sh
ov-radiomics dicom --series-dir images --seg segmentation.dcm --segment-number 2 --sample-id S001 --patient-id P001 --output converted-segment
```

也可调用 `rad.dicom.convert_seg("images", "segmentation.dcm", "converted-segment", segment_number=2, sample_id="S001", patient_id="P001")`。选择一个原始序列上的未压缩 Segmentation Storage 对象。二值分割使用 1 位像素。分数分割须显式指定 `--threshold`（取值大于 0 且不超过 1），用像素值除以 MaximumFractionalValue 后按大于等于阈值判定。原始段号与阈值保留在 QC 中，输出目标掩膜统一标为 1。

要求每帧提供段号、平面几何以及对应的单一源 SOP 引用，按引用放回切片，未编码的空切面填零。检查患者、研究、空间参考系、行列数、像素间距、方向和逐帧位置。重复切片、缺引用、不同分辨率和压缩传输均会报错。测试使用乱序斜轴、多个分割段、二值与分数像素以及错误引用。[DICOM 分割图像定义](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.8.20.2.html)

## 方向、引用与轮廓

- 支持经典 CT Image Storage / MR Image Storage、未压缩标量单色整数像素和至少两张来自同一规则格网的单帧实例。逐片检查方向、大小、像素间距、UID 与线性缩放。按影像位置沿切面法向的投影排序，与文件名、实例编号及 SliceThickness 解耦。图像位置的最大格网残差取 0.01 mm 与层距的十分之一中的较小值。
- 源 DICOM 使用 LPS。DICOM 列索引沿 IOP 第一向量，使用 PixelSpacing 的第二项；行索引沿第二向量，使用 PixelSpacing 的第一项。转换后 NIfTI 索引为列、行、层，并将 LPS 的前两轴符号变换为 RAS；图像与 mask 共享同一个毫米 affine。[DICOM 图像平面定义](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)
- 只接受同一研究中有明确 frame、series 及图像 SOP 清单的结构集。检查被引用的 **SOP Class 和 SOP Instance**。平面坐标与所指 SOP 相冲突时直接报错。轮廓未给独立 SOP 引用时，只可落在其已声明图像清单的唯一切面，容许的最大偏差为 0.05 mm 与层距四分之一的较小值。[结构集引用](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.8.5.html)
- 在像素中心采样，边界穿过中心时计入。距整数索引不超过 0.000001 像素的点按整数处理。多个独立 `CLOSED_PLANAR` 区域取并集，产生重叠时拒绝含糊拓扑；`CLOSEDPLANAR_XOR` 逐多边形异或，可表示孔洞且与绕行方向无关。拒绝同一 ROI 混合类型、开放或自交轮廓、越界轮廓、独立源像素网格、轮廓厚层与偏移。轮廓亚体素时，所选整体 ROI 至少须覆盖一个像素中心。[DICOM ROI 轮廓定义](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.8.6.html)
- 增强多帧、压缩传输语法、非均匀层距、倾斜造成的层间平移、跨 frame 配准、LUT / 独立物理量映射以及剂量计算超出本入口支持范围。来自不同文件的 UID 字符串一致，也不能替代 SOP Class、几何和勾画来源校验。

## 自行复核

固定种子的生成器建立无临床数据的斜向 CT/MR 图像和带孔洞的 ROI，记录独立的解析掩膜与 LPS affine。使用 `--modality MR` 可生成另一个模态；更换 `--seed` 会改变合成像素和 ROI 尺寸。

```sh
python tools/generate_dicom_fixture.py --output fixture --modality CT --seed 17
python -m ov_radiomics.dicom --series-dir fixture/images --rtstruct fixture/rtstruct.dcm --roi-name SYNTHETIC_TARGET --sample-id S01 --patient-id P01 --output converted
python -m pytest -q tests/test_dicom_rtstruct.py
```

独立对照另外需要 SimpleITK 和 scikit-image。GDCM 从源序列重新读取数值、空间坐标与维度，再用 scikit-image 的独立多边形算法重建每一层 ROI。传入存放所选图像实例的目录，比较全体体素、最远世界角点和完整 mask。

```sh
python tools/verify_dicom_conversion.py --series-dir fixture/images --rtstruct fixture/rtstruct.dcm --converted converted --output verification.json
```

公开测试还覆盖 SOP 类别与实例指向相冲突、真孔洞、轮廓绕向、同层独立外轮廓、逐片不同强度缩放和非法格网等情况。私有验收另测了两份 CT 和两份 MR 序列（146、133、200、112 层），四份所选 ROI 的 mask 逐体素一致、Dice 均为 1，完整体积强度最大绝对差为 0，最大世界角点偏差小于 0.000027 mm。另外两份 MR 的 RTSTRUCT 将被引用图像的 SOP Class 写成 CT，转换器拒绝输入并未创建结果目录。以上结果适用于这些文件与选定的 ROI。
