# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for NeuroSketch AI

Builds a standalone Windows executable with bundled models and dependencies.
Usage: pyinstaller build_exe.spec
"""

block_cipher = None

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('models', 'models'),
        ('utils', 'utils'),
        ('core', 'core'),
        ('app', 'app'),
        ('scripts', 'scripts'),
    ],
    hiddenimports=[
        'tensorflow',
        'keras',
        'sklearn',
        'sklearn.ensemble',
        'sklearn.svm',
        'cv2',
        'PIL',
        'numpy',
        'scipy',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludedimports=[],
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
    name='NeuroSketch_AI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # No console window
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,  # Optional: add icon file path
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='NeuroSketch_AI',
)
