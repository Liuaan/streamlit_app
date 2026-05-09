a = Analysis(
    ['app_standalone.py'],
    pathex=['.'],
    binaries=[],
    datas=[
        ('models/yolo11n-obb.onnx', 'models'),
    ],
    hidden_imports=[
        'onnxruntime',
        'cv2',
        'numpy',
        'PIL',
        'tkinter',
    ],
)

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    name='机械图纸OBB检测',
    upx=True,
    console=True,
)