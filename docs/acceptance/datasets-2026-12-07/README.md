# 双数据集轻量验证结果（2026-12-07）

本目录随main提交：两组各17方案的完整数值、两份报告、必要JPEG对照与控件截图。按用户要求，完整原尺寸图片不上传。

- [dark_250报告](../dark_250-2026-12-07.md)：250张，7008×4672，全流程1889.24s。
- [dark_200报告](../dark_200-2026-12-07.md)：200张，6000×4000，全流程1188.35s。

数量图每格是同位置256×256原像素裁切，左到右1/5/10/50/全量；缩星图为512px原像素裁切。JPEG有损编码，仅用于视觉对照；数值指标基于线性float32产物，原尺寸TIFF/PNG仍保留在本地验证目录。

Hα只有指标、来源信息和不含巡天像素的控件截图；合成/差分图因来源要求的发布前联系未确认而不公开。此范围与原始RAW、缓存、模型、巡天FITS及本机路径均不进入Git。

项目无新增处理算法；Windows CUDA与Mac Metal实现不变。

## 外部观测来源与致谢

数值验证使用D. P. Finkbeiner (2003), ApJS 146, 407的v1.1复合图，由WHAM、VTSS和SHASSA组成；数据由[NASA LAMBDA](https://lambda.gsfc.nasa.gov/product/foreground/fg_halpha_info.html)托管。

- 致谢由NSF支持的Southern H-Alpha Sky Survey Atlas（SHASSA）；参考Gaustad、McCullough、Rosing与Van Buren (2001), PASP 113, 1326。图像版权属于Las Cumbres Observatory, Inc.，商业使用须另获明确许可，详见[SHASSA指南](https://amundsen.swarthmore.edu/ack.html)。
- 感谢NSF对WHAM与Hα巡天的主要资助、Wisconsin大学研究生院与物理/空间天文实验室的设施建设支持，以及Kitt Peak / Cerro Tololo团队的远程运行支持；参考Haffner et al. (2003), ApJS 149, 405。见[WHAM来源与致谢](https://www.astro.wisc.edu/research/research-areas/galactic-astronomy/wham/)。
- 致谢由NSF支持的Virginia Tech Spectral-Line Survey（VTSS）。见[VTSS发布与致谢说明](https://www1.phys.vt.edu/~halpha/ack.html)。本次未公开其衍生合成/差分像素。
