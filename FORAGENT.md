# FORAGENT：为用户配置并跑起 AnyCam

本文件写给协助用户的 AI。目标：在用户的机器上装好环境，找到所需的 Adobe 配置文件，用用户自己的 RAW 跑出第一张图。按顺序执行，每一步都有可核对的结果；某一步不通过时先解决它，不要跳过。

## 0 先问清三件事

1. **操作系统**：Windows、macOS 还是 Linux。
2. **有没有 NVIDIA 显卡**：有则装 CUDA 版 PyTorch；没有则用 CPU（`--device cpu`），能跑，但明显更慢。
3. **要处理的 RAW 是哪台相机拍的**：需要这台相机的 Adobe Standard 配置文件（第 3 步）。

## 1 Python 环境

需要 Python ≥ 3.10。建议独立环境：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
```

先装 PyTorch，再装其余依赖。PyTorch 的安装命令随 CUDA 版本不同，按 https://pytorch.org/get-started/locally/ 选取；例如 CUDA 12.4：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

无 NVIDIA 显卡或 macOS：`pip install torch`。

然后在仓库根目录：

```bash
pip install -e .
```

**核对**：

```bash
python -c "import torch, rawpy, tifffile, PIL; print(torch.__version__, torch.cuda.is_available())"
```

有 NVIDIA 显卡时第二项应为 `True`；为 `False` 说明装成了 CPU 版 PyTorch，重装对应 CUDA 版本。

## 2 Adobe 配置文件（必需）

AnyCam 不附带任何 Adobe 文件。每个引擎都需要两份 Adobe Standard 配置文件（`.dcp`）：

- **源相机**的：拍这张 RAW 的相机，用 `--dcp` 指定；
- **目标相机**的：引擎模拟的那台相机，运行时自动查找。

| 子命令 | 虚拟传感器 / 自动查找的目标相机配置文件 |
|---|---|
| `fuji` | `Fujifilm X100VI Adobe Standard.dcp` |
| `m9` | `M9 Digital Camera Adobe Standard.dcp` |
| `m10r` | `LEICA M10-R Adobe Standard.dcp` |
| `m240p` | `LEICA M (Typ 240) Adobe Standard.dcp` |
| `x2d` | `Hasselblad 100-20-Coated6 Adobe Standard.dcp` |
| `oppo` | `OPPO Find X9 Ultra wide camera 23mm f1.5 Adobe Standard.dcp` |
| `film` | 不需要（只用 `RealSensor` 源配置文件进入 ProPhoto D50） |
| `arri` | 不需要（只用 `RealSensor` 源配置文件进入 ProPhoto D50） |
| `llog` | 不需要（只用 `RealSensor` 源配置文件进入 ProPhoto D50） |

获取方式：安装免费的 **Adobe DNG Converter**（https://helpx.adobe.com/camera-raw/using/adobe-dng-converter.html），或 Lightroom / Camera Raw。X100VI 的配置文件需要 2024 年以后的版本。安装后配置文件位于：

- Windows：`C:\ProgramData\Adobe\CameraRaw\CameraProfiles\Adobe Standard\`
- macOS：`/Library/Application Support/Adobe/CameraRaw/CameraProfiles/Adobe Standard/`

AnyCam 依次在三处找目标相机的配置文件：环境变量 `ANYCAM_ADOBE_DIR` 指向的目录、`--dcp` 所在的目录、上面的默认安装目录。

**Linux**：DNG Converter 没有 Linux 版。请用户从一台装了 DNG Converter 的 Windows / Mac 上，把上表五个目标机型配置文件（以及所需的源相机配置文件）拷到同一个目录，再设 `ANYCAM_ADOBE_DIR` 指向它。

**核对**（Windows 示例，其他系统换成对应目录）：

```bash
ls "C:/ProgramData/Adobe/CameraRaw/CameraProfiles/Adobe Standard" | grep -iE "X100VI|M9 Digital|M10-R|Typ 240|100-20-Coated6|Find X9 Ultra"
```

应列出所需目标机型的配置文件。缺哪个，就无法使用对应的子命令；报错信息会指出缺的文件名。

## 3 找到源相机的配置文件

配置文件按相机型号命名：`<厂商> <型号> Adobe Standard.dcp`。手机按镜头分别有文件，例如 `OPPO Find X9 Ultra wide camera 23mm f1.5 Adobe Standard.dcp`。按 RAW 的相机型号在上面的目录里搜索：

```bash
ls "C:/ProgramData/Adobe/CameraRaw/CameraProfiles/Adobe Standard" | grep -i "<型号关键词>"
```

型号取自 RAW 的 EXIF（Make / Model），手机还要对上镜头焦距。若目录里没有该相机：

- 先升级 DNG Converter，新机型随版本加入；
- 手机可在装有 Lightroom 移动版的设备上找到其缓存的配置文件；
- 仍然没有，就不能用这台相机作源——AnyCam 不以其他来源的配置文件替代（原理见 `docs/双DCP对消变换.md` 第 5 节）。

## 4 跑第一张图

先用 `--half-size` 快速出图，确认链路通了：

```bash
python run_anycam.py m240p --raw <RAW 路径> --dcp "<源相机 .dcp 路径>" --wb auto --half-size --out test.jpg
```

**核对**：终端打印一行 `[anycam m240p] 宽x高 | wb=auto ... | device=cuda (...)`，随后一行 `timing: ... -> test.jpg`，文件存在且画面正常。`device=` 后应是显卡名；若是 `cpu` 而用户有显卡，回到第 1 步。

各引擎的最简命令：

```bash
python run_anycam.py fuji  --raw X.dng --dcp S.dcp --film classic_neg --out out.jpg
python run_anycam.py m9    --raw X.dng --dcp S.dcp --wb auto --out out.jpg
python run_anycam.py m10r  --raw X.dng --dcp S.dcp --wb auto --out out.jpg
python run_anycam.py m240p --raw X.dng --dcp S.dcp --mode vivid --wb auto --out out.jpg
python run_anycam.py x2d   --raw X.dng --dcp S.dcp --look standard --out out.jpg
python run_anycam.py film  --raw X.dng --dcp S.dcp --film portra400 --out out.jpg
python run_anycam.py oppo  --raw X.dng --dcp S.dcp --out out.jpg
```

查看每个引擎的全部挡位：`python run_anycam.py <子命令> --help`；富士的胶片名：`python run_anycam.py fuji --list-films`；FotuFilm 胶片库：`python run_anycam.py film --list-films`。

通用选项：`--out`（`.jpg` / `.png` 8 位，`.tif` 16 位）、`--out-space {srgb,p3,adobe}`、`--ev`、`--denoise {off,low,medium,high}`、`--half-size`、`--device {auto,cuda,cpu}`。

## 5 ARRI 引擎（可选）

`arri` 子命令需要 ARRI 官方的 LUT，不随仓库分发。请用户从 arri.com 下载 **ARRI LogC3 LUT Package** 与 **ARRI Look Library**（LogC3），放进同一个目录，结构为：

```
<目录>/LUTs/          至少含 ARRI_LogC3-to-Gamma24_Rec709_D65-Classic_33.cube
                      与 ARRI_LogC3-to-St2084_2K_P3-D65_DW203_v2_65.cube
<目录>/LookLibrary/   Look Library 的 .cube 文件
```

然后设环境变量 `ANYCAM_ARRI_DIR=<目录>`（或每次加 `--arri-dir <目录>`）。核对：`python run_anycam.py arri --list-looks` 能列出风格编号。

## 6 Leica L-Log 引擎（可选）

`llog` 子命令需要外部 L-Log-to-Rec.709 `.CUBE` / `.cube` 文件，不随仓库分发。将文件放进一个目录后设 `ANYCAM_LLOG_DIR=<目录>`（或传 `--llog-dir <目录>`），用 `--look <名>`（或直接 `--lut <文件路径>`）指定 LUT；核对：`python run_anycam.py llog --list-looks`。

## 7 常见问题

| 现象 | 原因与处理 |
|---|---|
| `'... Adobe Standard.dcp' not found` | 目标相机的配置文件缺失，见第 2 步；或设 `ANYCAM_ADOBE_DIR` |
| `CUDA out of memory` | 显存不足：加 `--half-size`，或 `--device cpu` |
| `device=cpu` 但有显卡 | 装成了 CPU 版 PyTorch，按第 1 步重装 |
| 颜色整体偏、明显不对 | `--dcp` 不是拍这张 RAW 的相机（手机要对上镜头）；只能用该相机的 Adobe Standard |
| 富士 RAF 解码慢 | X-Trans 解码按单线程运行，以保证结果可重复，属正常 |
| rawpy 安装失败 | 当前 Python 版本没有 rawpy 的预编译包：换一个 rawpy 提供预编译包的 Python 版本重建环境 |

## 8 完成的标准

用户自己的一张 RAW，用他想要的引擎，不加 `--half-size` 出了全尺寸图，`device=` 符合预期。把出图命令整理成一行留给用户，方便以后直接复用。
