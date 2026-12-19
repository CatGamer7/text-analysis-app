# -*- mode: python ; coding: utf-8 -*-
# PyInstaller specification for packaging the Text Analysis Backend with ONNX runtime

import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, collect_data_files, collect_dynamic_libs

block_cipher = None

# SPECPATH is provided by PyInstaller
BASE_DIR = Path(SPECPATH).parent.resolve()

hidden_imports = [
    "uvicorn",
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "fastapi",
    "pydantic",
    "pydantic_settings",
    "multipart",
    "python_multipart",
    "onnxruntime",
    "tokenizers",
    "numpy",
]
hidden_imports += collect_submodules("app")
hidden_imports += collect_submodules("onnxruntime")
hidden_imports += collect_submodules("tokenizers")

datas = [
    (str(BASE_DIR / "docs"), "docs"),
]
for name in ("rubert_tiny_sentiment", "wikineural_ner", "rubert_tiny2_emotion", "rubert_tiny2_sentiment"):
    source = BASE_DIR / "models" / name
    for filename in ("config.json", "tokenizer.json", "source.txt"):
        if (source / filename).exists():
            datas.append((str(source / filename), f"models/{name}"))
    datas.append((str(source / "onnx" / "model_quantized.onnx"), f"models/{name}/onnx"))
datas += collect_data_files("onnxruntime")
datas += collect_data_files("tokenizers")

binaries = []
binaries += collect_dynamic_libs("onnxruntime")

a = Analysis(
    [str(BASE_DIR / "run.py")],
    pathex=[str(BASE_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "scipy", "notebook", "ipython", "torch"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="text-analysis-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="text-analysis-backend",
)
