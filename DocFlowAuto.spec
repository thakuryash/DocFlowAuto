# -*- mode: python ; coding: utf-8 -*-
"""Windows bundle. Build this on Windows; a Linux machine cannot produce the exe.

    pyinstaller DocFlowAuto.spec
"""

from PyInstaller.utils.hooks import collect_data_files

datas = collect_data_files("cv2")

a = Analysis(
    ["launch.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=["pymupdf", "PIL", "imagehash"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PySide6.QtWebEngine", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DocFlowAuto",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="DocFlowAuto",
)
