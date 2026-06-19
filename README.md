# Watermask

本地视频/图片去水印工具。下载项目后先安装依赖，再启动本地网页界面使用。

## 快速开始

```cmd
INSTALL.bat
START.bat
```

`INSTALL.bat` 会自动创建 `.build_venv`，并通过 `requirements.txt` 安装核心依赖：OpenCV、NumPy、Pillow、imageio-ffmpeg。FFmpeg 不需要放进仓库，程序会从 `imageio-ffmpeg` 自动找到可用的 FFmpeg。

如果想一次性安装核心环境、LaMA 和 ProPainter 预训练模型：

```cmd
INSTALL_FULL.bat
```

启动后浏览器打开：

```text
http://127.0.0.1:8765
```

## 局域网 / router 模式

```cmd
start_router.bat
```

这会绑定到 `0.0.0.0`，同一局域网内其他设备可以通过控制台打印的 IP 访问。只建议在可信网络使用。

## 可选模型

核心安装完成后，默认可用 `智能填充`。如果要用更强模型，再按需安装：

```cmd
bat\install_lama_refine.bat
bat\download_lama_model.bat
bat\install_propainter.bat
```

如果有 NVIDIA 显卡，建议安装 CUDA 版 PyTorch：

```cmd
bat\install_pytorch_cuda.bat
```

模型说明：

- `智能填充`：内置 OpenCV 修复，无需额外模型。
- `LaMA / iopaint`：图片/局部精修，需要 `iopaint`、PyTorch、LaMA 权重。
- `ProPainter 视频修复`：视频时序修复，会自动克隆官方 ProPainter 仓库并下载预训练权重。
- `SD Inpaint`：预留接口，暂未接入。

## 项目结构

```text
watermask\
  INSTALL.bat                 一键安装核心环境
  INSTALL_FULL.bat            一键安装核心环境和可选预训练模型
  START.bat                   本机启动
  start_router.bat            局域网/router 启动
  requirements.txt            核心依赖
  requirements-lama.txt       LaMA 可选依赖
  requirements-propainter.txt ProPainter 可选依赖
  watermark_ui.py             主程序
  bat\                        安装、下载、GPU、构建脚本
  models\                     模型接口和本地模型目录占位
  tools\                      可选工具目录，不提交大文件
```

## GitHub 上传说明

仓库只提交代码和脚本，不提交虚拟环境、模型权重、ProPainter 官方仓库、FFmpeg 二进制。

`.gitignore` 已排除：

- `.build_venv/`
- `.watermark_ui_tmp/`
- `tools/*`
- `models/propainter/ProPainter/`
- `models/**/*.pth`
- `dist/`、`build/`

## 使用流程

1. 拖入视频/图片，或点击 `选择视频` / `选择图片`。
2. 用 `涂抹` 或 `框选区域` 标记水印位置。
3. 选择模型和模式。
4. 如水印只在部分时间出现，添加 `时间段`。
5. 点击 `启动`。
6. 输出默认保存到桌面 `cleanwater` 文件夹。

## 构建 exe

```cmd
bat\build_watermark_exe.bat
```

构建脚本会安装 `requirements-build.txt` 中的 PyInstaller。
