# 单 DCP 转移变换

## 摘要

单 DCP 转移变换用一份相机配置文件，把真实物理传感器（`RealSensor`）的线性 RAW 转移到有公开定义的色彩空间（标定为理想比色参考虚拟传感器），交给按该空间定义的后端处理，例如公开的对数编码与色域、按光谱建模的胶片与相纸。变换只有正向一步，配置文件中的全部内容都会进入结果，因此配置文件必须满足两个条件：从相机读数到标准空间的映射只做色度校正，不含观感处理；映射的终点空间有确切定义。DNG 规范把相机配置文件分为色度映射与观感两部分，Adobe Standard 配置文件按这一划分组织：逐传感器的校正位于 ForwardMatrix 与 HueSatMap，跨机型共用的观感位于 LookTable。只取前者，即得到一条终点确定、不含观感的单程映射。

## 1 引言

一类后端的输入不是某台相机的 RAW，而是确定色彩空间中的确定量：给定白点与原色下的线性三刺激值，18% 灰落在约定的数值上。公开的对数编码及其色域 [3]、按光谱建模的胶片与相纸、按标准定义的显示变换都属于这一类。相机画面进入这类后端，需要先把相机读数映射到一个已知的色度空间，再经公开的标准变换转到后端空间。前一步由相机配置文件完成。

与《双 DCP 对消变换》不同，这里没有第二份配置文件与之配对。配置文件制作者对颜色所作的任何审美处理——推高某一色区的饱和度、改变肤色的色相——都会被当作场景颜色送入后端，再与后端自身的处理叠加。因此单程映射对配置文件有两项要求：

1. **只做校正**：映射的目的是使相机读数对应场景的色度，而非使画面悦目；
2. **终点确切**：映射的输出位于白点、原色、编码都有严格定义的空间。

## 2 DCP 的处理模型

DCP（DNG Camera Profile）的语义由 DNG 规范 [1] 规定。规范将配置文件的内容分为两类，分别由不同的标签承载，在处理管线的不同位置施加。

### 2.1 色度映射：ForwardMatrix 与 HueSatMap

规范第 6 章「Mapping Camera Color Space to CIE XYZ Space」定义了从相机色彩空间坐标到 CIE XYZ（D50 白点）的处理模型 [1, Ch. 6, p. 100]。在该模型中：

- ForwardMatrix 把白平衡后的相机色彩映射到 XYZ(D50) [1, Ch. 4, p. 52]，并且按定义须把单位向量映射到 D50 白点 [1, Ch. 6, p. 103]；
- 相机色彩转换到 XYZ(D50) 之后，施加 HueSatMap：XYZ(D50) 先转为以 ProPhoto 原色表示的线性 RGB（即 RIMM 空间 [4]），再转为 HSV，按色相、饱和度查表得到色相偏移、饱和度系数与明度系数，修正后转回线性 ProPhoto RGB，最后转回 XYZ(D50) [1, Ch. 6, p. 103]；
- 两个标定光源的参数按相关色温倒数线性插值，插值方法由规范规定 [1, Ch. 6, p. 100]。

HueSatMap 位于第 6 章之内，其输入与输出都是 XYZ(D50)。按规范的处理模型，ForwardMatrix 与 HueSatMap 共同构成「相机色彩 → XYZ(D50)」这一映射，二者的结果是色度量。

### 2.2 观感：LookTable 与 ProfileToneCurve

LookTable（ProfileLookTableData）与 ProfileToneCurve 在规范中的定义是默认的观感表与默认的色调曲线，用作用户调整的起点（"a starting point for user adjustment"）[1, Ch. 4, pp. 51, 57]。LookTable 与 HueSatMap 格式相同、作用于同一色彩空间，但须在曝光补偿之后、色调曲线之前施加 [1, Ch. 4, p. 57]，不属于第 6 章的色度映射。

### 2.3 连接空间

第 6 章映射的终点是 XYZ(D50)；HueSatMap 的工作空间是线性 ProPhoto RGB [4]，白点 D50。二者都有严格定义。从这里到其他白点，规范推荐线性 Bradford 色适应 [1, Ch. 6, p. 102; 5]。下文把线性 ProPhoto RGB(D50) 称为连接空间，记作 $\mathcal{S}$。

## 3 Adobe Standard 的组成

Adobe Standard 是 Adobe 为其支持的各款相机制作的 DCP，随 Adobe Camera Raw 与 Adobe DNG Converter 分发。对 Camera Raw 随附的 1273 份 Adobe Standard（统计方法见附录 A）按标签统计，结果如表 1。

**表 1** Adobe Standard 各标签的分布

| 项目 | 数量 |
|---|---|
| 含 ForwardMatrix | 1267 |
| 标定光源为标准光源 A 与 D65 | 1267 |
| 含 HueSatMap | 956（其中 927 份网格为 90 × 30 × 1） |
| HueSatMap 数据的不同种数 | 531 |
| 含 LookTable | 1268（其中 1267 份网格为 36 × 8 × 16） |
| LookTable 数据的不同种数 | 11（最常见的一种出现于 723 份） |
| 含 ProfileToneCurve | 23 |

两类表的分布显著不同。HueSatMap 共 531 种，数据相同者多为同一系列、同一传感器的机身，另有一种通用表出现于十余款不同厂商的设备；整体上逐传感器而异。LookTable 共 11 种，其中一种为七百余款机型共用，与传感器无关。

逐传感器而异的量反映传感器之间的差别，跨机型共用的量反映制作者对所有相机施加的同一处理。表 1 表明，Adobe Standard 把跨机型共用的观感放在 LookTable，把逐传感器的校正放在 ForwardMatrix 与 HueSatMap，与 2.1、2.2 所述规范的划分一致。绝大多数文件使用同一对标定光源与同一种 HueSatMap 网格，表明它们出自同一套制作流程。

因此，取 Adobe Standard 的 ForwardMatrix 与 HueSatMap、舍去 LookTable 与 ProfileToneCurve，得到的是一条只含校正、终点为 $\mathcal{S}$ 的映射，满足第 1 节的两项要求。

## 4 变换

### 4.1 记号

| 记号 | 含义 |
|---|---|
| $c$ | 相机线性 RAW 三通道值（已减黑电平、按白电平归一化，未白平衡） |
| $W$ | 白点，XYZ，$Y=1$；$T(W)$ 为其相关色温 |
| $CM_{1,2},\ FM_{1,2},\ H_{1,2}$ | ColorMatrix、ForwardMatrix、HueSatMap，下标为两个标定光源 |
| $M_{pp}$ | XYZ(D50) → 线性 ProPhoto RGB |
| $A_{D50\to w}$ | XYZ 中从 D50 到后端白点 $w$ 的线性 Bradford 色适应 |
| $M_B$ | XYZ($w$) → 后端原色 |
| $E_B$ | 后端编码函数 |

插值权重 $\alpha(W)=\operatorname{clip}\big((1/T(W)-1/T_1)/(1/T_2-1/T_1),0,1\big)$，$X(W)=(1-\alpha)X_1+\alpha X_2$；相机中性值 $n(W)=CM(W)\,W$，按 G 通道归一化 [1, Ch. 6]。

### 4.2 定义

$$x=H_W\!\Big(M_{pp}\,FM(W)\,\operatorname{diag}\!\big(n(W)\big)^{-1}c\Big)\in\mathcal{S}$$

$$y=E_B\!\Big(k\cdot M_B\,A_{D50\to w}\,M_{pp}^{-1}\,x\Big)$$

第一式是 2.1 的色度映射；第二式全部由公开定义组成。$k$ 为曝光系数（第 6 节）。LookTable 与 ProfileToneCurve 不参与。

HueSatMap 与 ForwardMatrix 须一起使用。二者是联合拟合的结果：矩阵承担线性部分，并为表留出余量。只用矩阵时，矩阵的这份折中失去配对，残差落在矩阵无法表达的色相与饱和度上，大小与方向取决于传感器。

## 5 示例

以一份 Adobe Standard 为例，后端取 ALEXA Wide Gamut 3 与 LogC3（EI 800）[3]，后端白点 D65。场景白点取 D65，$T(W)=6506\,\mathrm{K}$，高于第二标定光源，故 $\alpha=1$，只用第二组参数。$k=1$。

该配置文件在此白点下：

$$n=(0.4330,\ 1,\ 0.6533),\qquad FM=\begin{pmatrix}0.4016&0.4015&0.1612\\0.2150&0.7362&0.0489\\0.0955&0.0026&0.7270\end{pmatrix}$$

公开定义部分 [3, 5]：

$$A_{D50\to D65}=\begin{pmatrix}0.9556&-0.0231&0.0633\\-0.0283&1.0099&0.0210\\0.0123&-0.0205&1.3304\end{pmatrix}$$

$M_B$ 为 XYZ(D65) → AWG3 矩阵，$E_B$ 为 LogC3 EI 800 曲线 [3]。

**表 2** 两个像素的逐步数值

| 步骤 | 中性灰 | 红色 |
|---|---|---|
| 相机 RAW $c$ | (0.0779, 0.1800, 0.1176) | (0.3000, 0.1000, 0.0600) |
| 白平衡 $c/n$ | (0.1800, 0.1800, 0.1800) | (0.6928, 0.1000, 0.0918) |
| ForwardMatrix → XYZ(D50) | (0.1736, 0.1800, 0.1485) | (0.3332, 0.2271, 0.1332) |
| → 线性 ProPhoto | (0.1800, 0.1800, 0.1800) | (0.3836, 0.1637, 0.1614) |
| HSV（色相°, 饱和度, 明度） | (—, 0.000, 0.180) | (0.63, 0.579, 0.384) |
| HueSatMap 查得（色相偏移°, 饱和度系数, 明度系数） | 无作用 | (+1.94, 1.368, 1.207) |
| 修正后线性 ProPhoto | (0.1800, 0.1800, 0.1800) | (0.4630, 0.1117, 0.0960) |
| → XYZ(D50) | (0.1736, 0.1800, 0.1485) | (0.3874, 0.2129, 0.0792) |
| Bradford → XYZ(D65) | (0.1711, 0.1800, 0.1961) | (0.3703, 0.2057, 0.1058) |
| → AWG3 线性 | (0.1800, 0.1800, 0.1800) | (0.5421, 0.0709, 0.0945) |
| LogC3 编码 $y$ | (0.391, 0.391, 0.391) | (0.506, 0.299, 0.327) |

中性灰在每一步都保持中性：白平衡把它变成等值三通道，ForwardMatrix 把它映射到 D50 白点方向，HueSatMap 对零饱和度不起作用，色适应把 D50 白点映射到 D65 白点，最终在 AWG3 中三通道相等，LogC3 编码为 0.391，即该编码下 18% 灰的码值 [3]。

红色像素经 ForwardMatrix 后位于连接空间的红色区，HueSatMap 在这一格把色相增加约 2°、饱和度乘以 1.37、明度乘以 1.21。这一修正是这块传感器在该色区的校正量，修正后的值才是 2.1 所定义的 XYZ(D50) 色度；此后的步骤均为公开的线性变换与编码。

## 6 曝光基准

后端规定了 18% 灰的码值，相机 RAW 没有对应的约定。DNG 以 BaselineExposure（配置文件中另有 BaselineExposureOffset）描述 RAW 相对于参考渲染曝光零点的偏移 [1, Ch. 4]。

参考渲染由 DNG SDK 给出 [2]：在不含额外黑点截断的纯线性比例换算下，ACR3 默认色调曲线输出显示中灰 0.18 时输入为 0.0941414；加上源端的总基准曝光 $B_s$（正值表示传感为保留高光而欠曝 $B_s$ 档，负值表示传感器原始读数高出参考零点 $|B_s|$ 档），源 RAW 中 18% 灰所在的线性读数为 $0.0941414\cdot 2^{-B_s}$。令其在后端连接空间落在 18% 灰 $0.18$：

$$k=2^{\,E+B_s}\cdot\frac{0.18}{0.0941414}$$

$E$ 为曝光补偿。与全系双 DCP 及机内风格引擎一致，公式对正负 $B_s$ 连续成立，不引入未对图像做同等减黑的 `ACR_BLACK` 偏移。

## 7 白点

$W$ 只用于这一份配置文件，决定插值权重与白平衡，取拍摄时的白平衡（由 RAW 的中性值经 $CM$ 求得），或由用户指定。白平衡后场景白点位于 D50，再经 $A_{D50\to w}$ 映射到后端白点。

## 8 误差来源

- **校正中的取舍。** 第 3 节的结构把观感与校正分开，但不排除校正本身含有判断：色域边缘与高饱和区的拟合需要取舍，这部分取舍与传感器的物理差别一同写在 HueSatMap 中，无法从文件中单独分离。其幅度小于观感层。
- **三刺激近似误差。** 3 × 3 矩阵加 HueSatMap 只能近似传感器响应与人眼色匹配函数之间的关系。传感器偏离卢瑟条件 [6] 越远，误差越大，在高饱和物体与窄带光源下最明显。
- **仅含矩阵的配置文件。** 约 300 份 Adobe Standard 不含 HueSatMap，其映射只有 ForwardMatrix，精度受限于矩阵。
- **饱和度截断。** HueSatMap 修正后的饱和度被截至 1 [1, Ch. 6, p. 103]，连接空间色域边缘处的极高饱和色失去区分。

## 9 适用范围

| | 双 DCP 对消变换 | 单 DCP 转移变换 |
|---|---|---|
| 后端 | 另一台相机的机内管线 | 公开定义的空间或物理模型 |
| 配置文件 | 源、目标各一份，同一制作者 | 一份 |
| 对配置文件的要求 | 两端一致，可含观感 | 只含校正，终点确切 |
| 制作者处理的去向 | 正逆抵消 | 进入结果 |

后端为另一台相机的机内管线时，其输入是该相机的 RAW 而非 XYZ，应使用双 DCP 对消变换。

## 10 检验

- **与参考实现一致。** 在同一组 RAW 上比较 4.2 第一式与 DNG SDK [2] 输出的 XYZ(D50)，差异应在浮点精度量级。
- **观感层分离。** 同一 RAW 分别经「ForwardMatrix + HueSatMap」与「ForwardMatrix + HueSatMap + LookTable」，二者之差在不同机型上应近似相同。
- **矩阵与表的配对。** 在色卡上比较「ForwardMatrix + HueSatMap」与「仅 ForwardMatrix」两条路径的 XYZ(D50) 色差，前者应更小。

## 11 实现

| 位置 | 内容 |
|---|---|
| `anycam/core/dcp.py` | DCP 读取、双光源插值、色度映射的矩阵部分（`to_scene_params`）、Adobe Standard 的查找 |
| `anycam/core/gpu.py` | HueSatMap 正向施加（`apply_hsm_t`） |
| `anycam/engines/arri.py` | 第 5 节示例所用后端：连接空间 → XYZ → Bradford D50→D65 → AWG3 → LogC3；曝光系数（`exposure`） |

## 附录 A 统计方法

统计对象为 Adobe Camera Raw 安装目录 `CameraProfiles\Adobe Standard` 下的全部 `.dcp` 文件中，ProfileName（标签 50936）以「Adobe Standard」开头者，共 1273 份；同目录下 ProfileName 为「Camera Default」的文件不计入。各项按标签是否存在计数：ForwardMatrix1（50964）、CalibrationIlluminant1/2（50778/50779，值 17 与 21 分别为标准光源 A 与 D65）、ProfileHueSatMapDims/Data1（50937/50938）、ProfileLookTableDims/Data（50981/50982）、ProfileToneCurve（50940）。表数据的「不同种数」按 32 位浮点数据逐字节比较计数。

## 参考文献

[1] Adobe Inc. *Digital Negative (DNG) Specification*, Version 1.7.1.0. September 2023.

[2] Adobe Inc. *DNG SDK*, `dng_render.cpp`. Version 1.7.

[3] ARRI. *ALEXA Log C Curve – Usage in VFX*.

[4] ISO 22028-2:2013. *Photography and graphic technology — Extended colour encodings for digital image storage, manipulation and interchange — Part 2: Reference output medium metric RGB colour image encoding (ROMM RGB)*.

[5] K. M. Lam. *Metamerism and Colour Constancy*. Ph.D. thesis, University of Bradford, 1985.

[6] R. Luther. Aus dem Gebiet der Farbreizmetrik. *Zeitschrift für technische Physik* 8: 540–558, 1927.
