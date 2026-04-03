# -*- mode: python ; coding: utf-8 -*-
block_cipher = None

hidden_imports = [
    'tkinter',
    'matplotlib.backends.backend_tkagg',
    'matplotlib.backends.backend_agg',
    'numpy',
    'six',
    'cycler',
    'pytz',
    'dateutil',
]

a = Analysis(
    ['optimal_bet_simulator.py'],   # путь к твоему скрипту
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=hidden_imports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[],
    cipher=block_cipher
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=False,  # включаем все DLL и библиотеки внутрь
    name='OptimalBetSimulator',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    console=False,           # без консоли
    icon='icon.ico'          # можно убрать, если иконки нет
)
