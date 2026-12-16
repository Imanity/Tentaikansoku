# 术语表

| 中文 | English / 代码名 | 说明 |
|---|---|---|
| 星野 / 广域星野 | wide-field astrophotography | 用广角至中焦镜头拍摄的大范围星空 |
| 星空风光 | nightscape / astro-landscape | 星空与地面景物同框的摄影题材 |
| 地景 | foreground / ground | 画面中的地面景物（山、树、建筑） |
| 天地分离 | sky segmentation | 区分天空与地景，产出天空蒙版 |
| 蒙版 / 软蒙版 | mask / soft mask | `float32` 图，1 = 天空，0 = 地景，中间值为过渡 |
| 蒙版笔刷 | mask stroke | 用户在帧视图上画的「加天空 / 加地景 / 橡皮」笔迹（项目输入 `project.mask_strokes`）。是硬约束：画到处一定是所选类别；笔刷附近由图割重新判定、边缘自动贴合 |
| 羽化宽度 | feather width | 天空与地景之间软过渡的宽度（天地分离的导向滤波半径） |
| 预设 | preset | 绑定到管线模板的一组跨步骤参数覆盖；生效参数 = 算子默认值 ← 预设 ← 用户覆盖项。按 EXIF 等效焦距自动推荐 |
| 一键处理 | one-click processing | 从当前进度自动处理到导出；已完成的步骤命中缓存，遇到需要审核的步骤按暂停策略停下 |
| 审核检查点 / 暂停策略 | review checkpoint / pause policy | 可审核步骤的结果可能不可靠时请求人工审核；智能：只在请求审核时暂停，总是：每个可审核步骤都暂停，从不：不暂停 |
| 平移微对齐 | translation micro-alignment | 地景堆栈前估计每帧整体平移（三脚架微动、快门震动）并对齐 |
| 渐进预览 | progressive preview | 堆栈过程中按已完成的帧发布代理分辨率的均值，随帧数增加变清晰 |
| 地平线 | horizon / skyline | 天空与地景的分界线 |
| 帧 | frame | 序列中的单张照片 |
| 序列 | sequence | 同一机位连续拍摄的一组帧 |
| 面板 | panel | 全景中的一个机位；可包含多帧 |
| 天空全景 | sky panorama | 把全部合格观测统一到天球坐标，保留实际拍摄天区的并集；不代表已拍到完整全天球 |
| 孔径测光 | aperture photometry | 对恒星周围有限区域积分并扣除局部背景，估计星点通量；受饱和、邻星与孔径截断影响 |
| 共同候选测光 | forced photometry | 将共同星表投影到每帧，在预定位置测量，不要求星点重新进入各帧检测目录 |
| 整颗星留出 | whole-star holdout | 一颗恒星的所有帧观测统一进入训练或验证，避免同星泄漏导致光度评估过于乐观 |
| 孔径一致性 | aperture-growth consistency | 检查同星小 / 大孔径通量比的变化是否超过测量噪声与容许的额外散布；相容不等于恢复了完整PSF或通过了增益验证 |
| 相关背景噪声 | correlated background noise | 邻近像素的背景波动不独立，孔径积分误差需考虑像素间及嵌套孔径间的协方差 |
| 时间轴取景 | timeline view | 固定天空底图后，按显示时刻重投影恒星方向，可独立选择地景和输出尺寸；不重现云和天光的原始时序 |
| 局部来源 | local source | 每个天球位置实际选用的原片；默认单源，多帧堆栈与接缝混合分别记录语义 |
| 基准帧 | reference frame | 对齐的目标坐标系所在帧 |
| 星点对齐 | star alignment / registration | 估计各帧相对基准帧的几何变换并重采样 |
| 变换模型 | transform model | `similarity` / `homography` / `rotation3d` 等，序列化为 `TransformSpec` |
| 三维旋转模型 | `rotation3d` | 固定机位下天球绕极轴旋转，方向向量间为 SO(3) 旋转 |
| 残差网格 | residual grid | 全局模型之后用于修正大气折射等局部偏差的平滑位移场 |
| 留出验证 | held-out validation | 保留一部分匹配星点不参与网格拟合，用它们检查修正是否改善；不能替代独立场景的真值评测 |
| 空间分块留出 | spatially blocked validation | 按共同天球宏块划分训练 / 验证区域，所有帧配对一致，避免同一天区通过别的配对进入训练；用于检验二维背景场的空间泛化 |
| 加性背景场 | additive background field | 在像素上加入缓慢变化的RGB修正，不缩放星点；全景中只拟合共同天区差分，负向约束与最终导出裁剪需分别检查 |
| 固定模式噪声 | fixed-pattern noise | 传感器位置固定的偏差或噪声分量；星空对齐后可能沿运动方向累积成纹理，孤立坏点修复只能处理其中一部分 |
| 有界预取 | bounded prefetch | GPU 计算当前块时提前读取一个后续块，以有限额外内存重叠读取与计算；预算不足时关闭 |
| 极轴 / 天极 | celestial pole | 天球周日旋转的轴 / 轴与天球交点 |
| 大气折射 | atmospheric refraction | 低高度角处星光被大气弯折，使星点位置上移 |
| 堆栈 / 叠加 | stacking / integration | 合并多帧以提高信噪比 |
| 归一化 | normalization | 合并前统一各帧背景与尺度 |
| 拒绝 / 裁剪 | rejection / clipping | 合并时剔除异常像素值（飞机、卫星、热像素） |
| Kappa-Sigma 裁剪 | `kappa_sigma` | 迭代剔除偏离中值超过 κσ 的像素值 |
| Winsorized Sigma 裁剪 | `winsorized_sigma` | 将异常值替换为边界值后再估计 σ，更稳健 |
| 覆盖次数图 | coverage map | 每个像素实际参与合并的帧数 |
| 信噪比 | SNR | Signal-to-noise ratio |
| 半高全宽 | FWHM | 星点轮廓的半峰全宽，衡量锐度 / 视宁度 |
| 离心率 | eccentricity | 星点椭圆程度，衡量拖线 |
| 校准帧 | calibration frames | 暗场 dark、平场 flat、偏置 bias |
| 主校准帧 | master dark / flat / bias | 多张校准帧合并后的结果（`calibrate` 步骤生成，`MasterFrames`）；在 RAW 去马赛克前减暗场、除平场 |
| 归一化平场 | normalized flat | 主平场减偏置后，每个 2×2 Bayer 相位分别除以画面中央的均值，得到逐像素增益 |
| 热像素 | hot pixel | 传感器上异常亮的像素；位置固定，长曝光、高温时增多 |
| 暖像素 | warm pixel | 只比周围略亮的热像素：单帧里埋在噪声中，多帧合并后显出 |
| 坏点表 | hot pixel map | `decode` 检测出的热像素 / 暗点坐标（传感器方向），全分辨率解码时在去马赛克前修复 |
| 暗角 | vignetting | 画面四周变暗 |
| 镜头校正 / lensfun | lens correction | 按 EXIF 在 lensfun 数据库中查镜头：暗角增益图在解码时相乘，畸变换算为对齐的 `k1` / `k2` 初值（ADR-0009） |
| 暗角增益图 | vignetting gain map | 低分辨率的逐像素校正倍数（中心为 1，四角大于 1），解码时放大到全分辨率相乘 |
| 去马赛克 | demosaicing | 由 Bayer / X-Trans CFA 原始数据重建 RGB |
| CFA | color filter array | 传感器上的彩色滤镜阵列 |
| 线性数据 | linear data | 像素值与光强成正比、未经 gamma / 拉伸的数据 |
| 拉伸 | stretch | 把线性数据映射为适合显示的非线性亮度 |
| 显示拉伸 | display stretch / STF | 仅用于显示、不改变数据的自动拉伸 |
| 代理图 | proxy | 用于快速预览与交互的降分辨率图（M1：长边 2048，线性 uint16） |
| 显示图 | view image | 代理图经自动拉伸后的 JPEG，供查看器显示 |
| 帧 ID | frame id | 源文件采样内容哈希的前 16 位十六进制，与路径无关 |
| 可疑帧 / 异常标记 | quality flag | `few_stars` / `blurry` / `trailed` / `bright_background`，只提示，是否剔除由用户决定 |
| 推荐基准帧 | recommended reference | 质量分析自动给出的基准帧；用户指定的基准帧优先 |
| 联合优化 | joint refinement | 对齐时全序列共享焦距与畸变、每帧一个旋转，一起最小化重投影误差（ADR-0007） |
| 静止源 | static source | 不随天球转动的检测源（地景亮斑），对齐时剔除 |
| 时间活动度 | temporal activity | 未对齐序列中逐像素高通分量的帧间标准差；星点经过的天空高、静止地景低，是天地分离的主线索 |
| 剪影判据 | silhouette cue | 看不到星时的天地分离线索：地景剪影比其正上方的天空突然变暗 |
| 覆盖次数补偿 | coverage fill | 合成时天空堆栈参与帧数不足处，按比例用基准帧补齐 |
| 地平线检查图 | horizon inspector | 沿地平线三处 100% 裁切的拼图，检查合成的亮边、重影与空洞 |
| 九宫格检查图 | corner inspector | 四角、四边中点与中心的 100% 裁切拼图，用来检查全画面星点形状 |
| 梯度 / 光污染去除 | gradient removal | 去除天空背景的低频亮度变化 |
| 缩星 | star reduction | 减小星点尺寸与亮度，突出银河结构 |
| 流星精修 | meteor refinement | 在已提取的流星图层上逐颗调整显隐和亮度，独立于识别审核；隐藏后可恢复，应用时复用原片提取缓存 |
| 局部草稿预览 | draft detail preview | 在原图像素尺度上仅渲染小范围草稿，与已保存成片使用同一显示拉伸比较；不保存正式设置或更新导出 |
| 背景模型 | background model | 天空中低频的背景（光污染、天光、残余暗角），由网格样本拟合的低阶多项式或 RBF；去除背景梯度时从天空中减去 |
| 取样格 | background sample | 背景模型的网格样本；高于模型的格（银河、星团）被剔除，紧挨地平线的格保留 |
| 排除区域 | gradient exclusion | 用户在取样格预览上涂抹、不参与背景取样的区域（星云、银河核心；项目输入 `project.gradient_exclusions`） |
| 白顶帽 | white top-hat | 图像减去其开运算，只留下比结构元小的亮结构（星点）；缩星用它做星点蒙版 |
| 质量加权 | quality weighting | 天空堆栈时按各帧背景噪声（及星点锐度）给权重，薄云、天光变亮的帧贡献小 |
| 去星图 | starless | 去掉星点后的图像 |
| 流星贴回 | meteor paste-back | 将各帧中的流星合成到最终图像上 |
| 瞬态目标 | transient | 只在个别帧出现的目标：流星、飞机、卫星 |
| 流星候选 | meteor candidate | 流星识别找到的一条线状瞬态目标（线段几何、类别、置信度、裁剪图）；不论类别都从天空堆栈中剔除 |
| 跨帧轨迹 | track | 相邻帧中沿同一直线首尾相接、匀速前进的线段，判为飞机或卫星（流星只出现在一帧） |
| 拒绝掩膜 | rejection mask | 天空堆栈时不参与合并的区域：沿流星候选线段的窄带 |
| 流星审核 | meteor review | 对候选的人工接受 / 否决（项目输入 `project.meteor_review`），只影响贴回与导出 |
| 流星图层 | meteor layer | 只含贴回流星的 RGBA 16-bit TIFF，背景透明，供后期软件单独调整 |
| 局部噪声 σ | local noise | 逐块估计的残差噪声水平；流星检测的阈值以它为单位，光害区不会因噪声大而误检 |
| 星轨 | star trails | 不对齐、取最大值叠加得到的星点轨迹 |
| 跟踪 / 赤道仪 | tracking / equatorial mount | 随天球转动以抵消周日运动的拍摄方式 |
| 地景帧 | ground frame | 指定用来合成地景的帧（项目输入 `project.ground_frames`，帧视图中按 G）：蓝调时刻的低 ISO 地景，或跟踪拍摄前后未跟踪拍的那几张 |
| 地景运动（跟踪） | tracked ground motion | 跟踪拍摄时地景随相机转动在各帧中的平移；天空堆栈按它移动蒙版，移动的地景不进入天空 |
| 场景识别 | scenario detection | 由星点运动、地景运动与画面跳变判断固定机位 / 跟踪 / 全景并推荐模板（`scenario` 步骤，PRE-09） |
| 全景拼接 | panorama stitching | 多面板合成为大视场图像 |
| 投影 | projection | 球面（等距柱状）、柱面、直线、立体（小行星）、墨卡托等 |
| 接缝 | seam | 相邻面板重叠区内的拼接分界 |
| 单源图割接缝 | single-source graph-cut seam | 在重叠区以图割移动来源交界，每个位置仍只用单张原片；有质量 / 覆盖 / 亮星约束，与多帧融合分开，不能消除源片内部渐变 |
| 多频段融合 | multi-band blending | 在拉普拉斯金字塔各层分别融合，隐藏接缝 |
| 边界色彩保护 | boundary color protection | 参考邻近天空 / 地景颜色，在软边界中估计合成图的天空分量，精修背景校正权重以减轻亮边并保护暗地景；不替代天地分割或硬笔刷约束 |
| 光束法平差 | bundle adjustment | 联合优化所有相机参数以最小化重投影误差 |
| 算子 | Operator | 管线中的处理单元（见 ADR-0003） |
| 产物 | Artifact | 算子的有类型输出，按内容寻址缓存 |
| 用户输入 / 项目输入 | user input / project input | 人工操作的结构化记录（源文件、剔除、指定基准帧、笔刷、审核等）。在模板中以 `project.<名称>` 引用，内容哈希参与缓存键 |
| 场景模板 | PipelineTemplate | fixed / tracking（已实现）/ panorama / startrail |
| 天极模型 / 按时间预测对齐 | pole model / time-predicted alignment | 固定机位下各帧的旋转绕同一天极、转角与拍摄时间差成正比；由已对齐的帧拟合，预测远处帧的旋转再引导星点配对（整夜序列，algorithms.md §6.6） |
| 时间窗口 | time window | 天空 / 地景堆栈只用基准帧前后一段时间内的帧（默认 60 分钟），流星识别与贴回仍用全部帧 |
| 贴回位置 | paste placement | 星空对齐：流星贴到基准时刻的星空位置（辐射点汇聚）；地景对齐：流星留在原片中的位置（整夜的流星都在画面内） |
| 画面外 | off view | 流星所在天区已转出基准帧画面，按星空对齐贴不上 |
| 可选输入 | optional input | 算子声明、模板可以不接的输入（`Operator.optional_inputs`）；没接时不进入缓存键（ADR-0010） |
| 预设 | preset | 模板 + 跨步骤参数覆盖 |
| 自定义预设 | user preset | 用户把当前生效参数存成的预设（ID 前缀 `user_`），可导出 / 导入 JSON；选用时参数快照进 project.json |
| FITS | Flexible Image Transport System | 天文图像格式；按线性数据导入，单通道 + `BAYERPAT` 时去马赛克 |
| 审核检查点 | review checkpoint | 低置信度时请求用户确认的暂停点（`needs_review`） |
| DZI | Deep Zoom Image | 大图金字塔瓦片格式，供 OpenSeadragon 使用 |

## 全景共享背景（PANO-06）

| 术语 | 英文 | 含义 |
|---|---|---|
| 共享相机背景场 | shared camera-coordinate background | 共同天区差分约束、所有来源共用的低自由度加性RGB场，另含逐帧常量；不等同于物理暗角或真实天光模型 |
| Bernstein控制点界 | Bernstein convex-hull bounds | 多项式在矩形内的值落于其控制点凸包内，用于限制连续域修正幅度，防止采样点之间外推越界 |
| 统一输出余量 | global output headroom | 天地合成后全图仅一次应用中性黑位与共同曝光缩放，保护暗部和高光，透明区域保持无效 |
| 同条件常量参照 | matched constant baseline | 与空间模型使用相同采样、训练 / 留出、幅度和输出保护的逐帧常量，用于判断额外空间自由度是否有贡献 |
| 线性色差残差 | linear chromatic residual | 对有符号RGB差计算R-G、B-G误差，避免仅用平均亮度掩盖颜色退化；不等于绝对星色或天光真值 |
| 配对宏块支持 | pair-region support | 对每个来源对的内部天球留出格分别计数；同一格中不同来源对的证据分别验证，不能把配对总数误当成独立天空格数 |
| 宏块均衡采样 | macrocell-balanced sampling | 在固定配对点数预算内按天球宏块轮转并优先支持留出格；同时检查双相机空间间距，未入选格仍保留不足记录 |
| 重叠边缘支持 | overlap-boundary support | 每个来源对中分别检查两相机四侧与天空蒙版边界；至少6点且跨2宏块，无法验证单源外缘，不等同独立天空面积 |
| 候选天区不足 | candidate-region limitation | 通过有效天空与RGB筛选后，边缘没有留出点、少于6候选或只有1个留出宏块；不能仅靠增加已选点数获得跨格验证 |

## 外部观测融合（POST-11）

| 术语 | 英文 | 含义 |
|---|---|---|
| 氢阿尔法 / Hα | hydrogen alpha | 约656.3nm的氢发射谱线；外部巡天层是另一套观测，不等同于本次照片实际记录的信号 |
| 天球解算 | plate solving | 将图像中的恒星与星表匹配，确定照片到绝对天球坐标的映射 |
| 世界坐标系统 | WCS | FITS 中描述像素到天球经纬度的参考位置、尺度和投影的约定 |
| 瑞利 | Rayleigh, R | 弥漫线发射的面亮度单位；1 R = 10⁶/(4π) photons·s⁻¹·cm⁻²·sr⁻¹ |
| 等经纬投影 | CAR | 按经纬度规则采样的全天投影；经度接缝环绕，纬度边界不环绕 |
