# AnyCam

> Porting camera colour pipelines and spectral film models to any RAW via same-calibrator Dual-DCP cancellation (`RealSensor` → `VirtualSensor`) and calibration-only Single-DCP colorimetric transfer (`ForwardMatrix + HueSatMap` only, `LookTable`-free).

AnyCam 是一种通过**虚拟传感器（VirtualSensor）**把相机或胶片管线「移植」到任何拍摄设备上的方法：拿到一条目标机内管线后，用同源双 DCP 对消把你手里相机（`RealSensor`）拍下的 RAW 换算为目标机传感器（`VirtualSensor`）在同一束光下应得的 RAW，再交由目标管线原汁原味地完成显影；对按公开色彩空间或光谱物理建模的后端，则用单 DCP 只取校正送入校准好的虚拟场景空间。

## 核心模型：RealSensor → DualDcpBridge → VirtualSensor

```
RealSensor RAW ─ 解马赛克 ─ [降噪／可选散景] ─ DualDcpBridge ─ VirtualSensor RAW ─ 目标管线 ─ 成片
```

- **物理传感器（`RealSensor`）**：实际拍下 RAW 的源相机。
- **虚拟传感器（`VirtualSensor`）**：`DualDcpBridge` 把 `RealSensor` 的线性 RAW 经 ProPhoto D50 连接空间对消为目标相机（`VirtualSensor`）的未白平衡 RAW（如虚拟 M9 CCD、虚拟 X2D 100C 等），再交由其自身的 AWB、色彩矩阵与影调管线处理；单 DCP 路径（ARRI / FotuFilm）则直接进入严格标定的 ProPhoto D50 虚拟参考场景。

## 已经接入的虚拟传感器与后端

- **富士 X100VI（`fuji`）**：全部 20 种胶片模拟，连同 48 µm 尺度不变颗粒。
- **徕卡 M9（`m9`）**：虚拟 M9 CCD 色彩与黑白、自动白平衡（含预设与 63 档色温），以及软肩限幅／HDR 动态范围扩展（`--enhance`）。
- **徕卡 M10-R（`m10r`）**：虚拟 M10-R 传感器、3×3 对比度／饱和度与黑白，以及 M10-R 自动白平衡（`--wb auto`、预设、63 档色温）。
- **徕卡 M (Typ 240)（`m240p`）**：虚拟 M240 传感器、标准／鲜艳／自然（柔和）胶片模式与黑白、机身自动白平衡与预设／63 档色温，以及软肩／Display P3 宽色域增强（`--enhance`）。
- **哈苏 X2D 100C HNCS（`x2d`）**：虚拟 X2D 100C 传感器，走 Phocus HNCS 2D 色彩映射（含暗部去饱和）、SDR/HDR 独立胶片曲线与预设渐变，支持 SDR 与 HLG HDR 输出。
- **OPPO Find X9 Ultra 大师模式（`oppo`）**：23 mm 主摄矩阵与编码曲线、场景自适应 6 槽 LMT（含 X8U / X7U）、四维风格调节、HDRTransform（Ultra HDR 增益图与 HLG 直出）。
- **FotuFilm 光谱胶片（`film`）**：44 种胶片档案（彩色负片、电影卷、反转片、黑白、拍立得）、暗房印片／底片扫描／数字参考链路、迫冲／过期／滤镜／互易律／BLEACH 等暗房控制，及 GPU 物理光晕（三高斯基底散射 + 高光补偿）与泊松团簇胶片颗粒。
- **ARRI LogC3（`arri`）**：单 DCP 转移至 ARRI LogC3 EI 800（AWG3），接 ARRI Look Library 与 SDR / PQ HDR 输出。
- **徕卡 L-Log（`llog`）**：单 DCP 转移至 ITU-R BT.2020 / Leica L-Log，接 L-Log `.cube` 3D LUT（BT.1886 Rec.709 输出）。
- **尼康 Z8 云创（`nikonz8`）**：虚拟尼康 Z8 传感器，支持 31 款内置及创意优化校准，以及弹性色彩 `.NP3` 文件导入（色调曲线、高光/阴影、黑白色阶、色彩混合与色彩分级）。

## 三个原则

1. **同一位翻译，正译一次、反译一次**：`RealSensor` 与 `VirtualSensor` 均使用 Adobe Standard 配置文件在 ProPhoto D50 对接，Adobe 自身审美处理在正逆两步相消，只留真实传感器差异。
2. **光是光，白平衡是白平衡**：对接白点永远取 `RealSensor` 记录的现场光源；`--wb` 只决定 `VirtualSensor` 自身的白平衡增益与性格。
3. **没有第二台相机时，只取校正**：ARRI LogC3 与 FotuFilm 只取 Adobe Standard 的校正部分（ForwardMatrix + HueSatMap），不引入 LookTable 观感层。

## 文档

- `docs/双DCP对消变换.md`：`RealSensor → VirtualSensor` 对消原理与成立条件。
- `docs/单DCP转移变换.md`：单程校正与连接空间定义。
- `docs/散景.md`：可选的线性光景深散景预处理（`--bokeh`）。

仓库不附带任何厂商原始文件或 Adobe 配置文件数据；所需的 Adobe Standard `.dcp` 在你本机运行时读取。

## 使用

最省事的方法：**让 AI 助手阅读 `FORAGENT.md`，帮你配置环境并定位配置文件。**

快速示例：

```bash
python run_anycam.py m10r  --raw 你的照片.dng --dcp "你的相机 Adobe Standard.dcp" --wb auto --out out_m10r.jpg
python run_anycam.py x2d   --raw 你的照片.dng --dcp "你的相机 Adobe Standard.dcp" --look standard --out out_x2d.jpg
python run_anycam.py film  --raw 你的照片.dng --dcp "你的相机 Adobe Standard.dcp" --film portra400 --out out_film.jpg
```

查看全部选项见 `python run_anycam.py <子命令> --help`。

## 许可

本项目自本版本起以 [GPLNC-1.0](LICENSE)（PerryLink edition，2026-12-21 修订版，`LicenseRef-PerryLink-GPLNC-1.0`）授权，第三方归属与说明见 [NOTICE](NOTICE)。

`GPLNC-1.0` 是基于 GPLv3 修改的定制源码可获取（source-available）协议，不属于 OSI/FSF 认可的标准开源协议，也不是 GNU GPL。该协议明确不向 Anthropic, PBC 及其他被排除方授予任何许可；依据第 13(c) 条，被许可人不得将本项目提交、存储或交由 Claude、Claude Code 或其他 Anthropic 产品与服务处理（即便关闭训练或数据保留）。此前依据 `GPL-3.0-or-later` 已合法获得的旧版本授权不受影响。
