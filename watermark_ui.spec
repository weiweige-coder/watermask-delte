# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path
import shutil


block_cipher = None

def find_ffmpeg():
    def safe_exists(path):
        try:
            return path.exists()
        except OSError:
            return False

    candidates = []
    found = shutil.which("ffmpeg")
    if found:
        candidates.append(Path(found))

    candidates.extend([
        Path("tools") / "ffmpeg.exe",
        Path("ffmpeg.exe"),
        Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages" / "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe" / "ffmpeg-8.1.1-full_build" / "bin" / "ffmpeg.exe",
        Path("C:/ffmpeg/bin/ffmpeg.exe"),
        Path("C:/Tools/JY/JianyingPro/10.7.0.14095/ffmpeg.exe"),
    ])

    return next((path for path in candidates if safe_exists(path)), None)


ffmpeg = find_ffmpeg()
binaries = []
if ffmpeg:
    print(f"Including ffmpeg: {ffmpeg}")
    binaries.append((str(ffmpeg), "."))


a = Analysis(
    ["watermark_ui.py"],
    pathex=[str(Path.cwd())],
    binaries=binaries,
    datas=[],
    hiddenimports=["cv2", "numpy", "imageio_ffmpeg", "models.model_interface"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="WatermarkCleaner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
