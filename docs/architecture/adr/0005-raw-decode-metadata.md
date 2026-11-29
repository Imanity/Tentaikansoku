# 0005. RAW 解码与元数据：rawpy（LibRaw）+ exifread

- 状态：已采纳
- 日期：2026-11-29

## 背景

Spike S1（[algorithms.md §15](../../design/algorithms.md#15-待验证项spikes)）：需要确定 RAW 解码库与 EXIF 读取库，并验证颜色、方向、速度。

实测样张：Sony ILCE-7M5（α7 V）+ FE 14mm F1.8 GM，ARW 约 41MB（7008×4672 有效像素，14 bit），同名机内 JPG。测试机 16 逻辑核。其他品牌暂无样张。

## 决策

1. **RAW 解码：rawpy 0.28（内置 LibRaw 0.22.2）**。
   - 全分辨率：`postprocess(gamma=(1,1), no_auto_bright=True, output_bps=16, use_camera_wb=True, output_color=sRGB, demosaic=AHD, user_flip=0)`，约 1.06 s / 帧。
   - **必须按 `sizes.crop_*` 裁切**：ILCE-7M5 的输出是 7168×5120，右侧与下侧带无效区。这两块区域的均值约 90 和 9，低于黑电平 512。
   - **方向由我们处理**：解码时 `user_flip=0`，先裁切（裁切坐标是传感器方向），再按 `sizes.flip` 旋转。
   - 快速路径：`half_size=True` 跳过去马赛克（2×2 合并），0.52 s / 帧，用于代理图。
   - 分析路径：直接对 `raw_image_visible` 做 CFA 2×2 合并得到亮度（不受白平衡与色彩矩阵影响）。
   - 颜色：LibRaw 有该机型的 `rgb_xyz_matrix`。线性 sRGB 结果经 gamma 显示后与机内 JPG 色调一致，方向正确。
2. **缩略图**：`extract_thumb()` 取内嵌 JPEG。该机型内嵌的是全尺寸 2.7MB JPEG，约 1 ms 取出；用 OpenCV `IMREAD_REDUCED_COLOR_8` 解码只需约 27 ms。
3. **EXIF：exifread 3.5（BSD-3）**。
   - 在 ARW 与 JPG 上，以下关键字段都能取到：厂商、机型、镜头、焦距、35mm 等效焦距、光圈、快门、ISO、`DateTimeOriginal`、`SubSecTimeOriginal`、`OffsetTimeOriginal`、方向。单文件耗时 1–4 ms。
   - 统一封装在 `core.io.metadata.read_metadata()` 后面，换库或加入 exiftool 兜底不影响上层。
4. **星点检测：sep 1.4**（SExtractor 算法的 C 实现）。全分辨率 3300 万像素约 1.9 s，2×2 合并后约 0.3 s。
5. **许可证**：rawpy 为 MIT，LibRaw 为 LGPL-2.1 / CDDL-1.0 双许可，exifread 为 BSD-3，sep 为 LGPL-3.0+。都是以 Python 扩展的形式动态链接，符合 D5 默认方案（「闭源也可行」）。

### 兼容矩阵

| 品牌 / 格式 | 机型 | 解码 | 颜色 | 方向 | EXIF | 内嵌缩略图 |
|---|---|---|---|---|---|---|
| Sony ARW | ILCE-7M5 | ✅ | ✅ | ✅ | ✅ | ✅ 全尺寸 JPEG |
| JPEG | ILCE-7M5 机内 | ✅ | — | ✅ | ✅ | — |
| Canon CR3 / CR2 | — | 待样张 | | | | |
| Nikon NEF / Z | — | 待样张 | | | | |
| Fujifilm RAF | — | 待样张 | | | | |
| Panasonic RW2 / Olympus ORF / DNG | — | 待样张 | | | | |

> 补到样张后在此表登记；集成测试通过 `TKS_SAMPLE_DATA` 跑同一套检查。

## 备选方案

- **exiftool**：字段最全，但需要外部 Perl 程序与安装，每次调用都要起进程（批量模式可缓解）。保留为兜底方案。
- **pyexiv2**：GPL，与 D5 默认方案冲突。
- **Pillow**：只支持 JPEG / TIFF 的 EXIF，读不了大部分 RAW。
- **rawpy 自带信息**：没有快门、ISO、镜头等完整 EXIF。

## 后果

- **正面**：解码与缩略图都很快，内嵌全尺寸 JPEG 让「秒出缩略图」不成问题。
- **负面**：LibRaw 的机型支持依赖 rawpy 发版节奏，新机型可能滞后。发现不支持时要给出明确报错，并提示转换为 DNG。
- **负面**：裁切与旋转由我们自己处理，必须有测试覆盖（合成 CFA + 各 flip 值）。
- **跟进**：补充其他品牌样张，完善兼容矩阵；exiftool 兜底等到出现读不到的格式再加。
